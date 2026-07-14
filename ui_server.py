#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ui_server.py — MedGuard Web UI Server
──────────────────────────────────────────────────────────────────────────────
FastAPI server that wraps the ADK multi-agent runner and exposes a real-time
WebSocket interface consumed by ui/index.html.

Routes
──────
  GET  /                    → Serve ui/index.html
  GET  /api/status          → Health check JSON
  GET  /api/session/new     → Create ADK session, return session_id
  WS   /ws/{session_id}     → Real-time bidirectional agent chat
  GET  /api/demo/stream     → SSE stream of the offline scripted demo

Usage
─────
  python ui_server.py                  # default: http://localhost:8000
  python ui_server.py --port 8080      # custom port
  python ui_server.py --no-open        # skip auto-open browser

Environment
───────────
Same as main.py — set GOOGLE_API_KEY in .env before running interactive mode.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ── Force UTF-8 stdout/stderr on Windows ─────────────────────────────────────
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Load .env FIRST ───────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    _env_file = Path(".env")
    if _env_file.exists():
        for _line in _env_file.read_text().splitlines():
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                k, _, v = _line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())

# ── AQ-token note ─────────────────────────────────────────────────────────────
# AQ. prefix keys work natively as x-goog-api-key — no special handling needed.
_raw_key = os.environ.get("GOOGLE_API_KEY", "")

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger("medguard.ui")

# ── Constants ─────────────────────────────────────────────────────────────────
_APP_NAME = "medguard"
_UI_DIR   = Path(__file__).parent / "ui"

# ── Global ADK state (shared across sessions) ─────────────────────────────────
_runner          = None
_session_service = None
_adk_ready       = False
_adk_error: Optional[str] = None


# ── Lifespan: boot ADK runner once at startup ─────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _runner, _session_service, _adk_ready, _adk_error

    api_key = os.getenv("GOOGLE_API_KEY", "") or _raw_key
    if not api_key or api_key == "your_google_api_key_here":
        _adk_error = (
            "GOOGLE_API_KEY is not set. "
            "Set it in .env and restart. "
            "You can still use the offline Demo mode."
        )
        logger.warning(_adk_error)
    else:
        try:
            from google.adk.runners import Runner
            from google.adk.sessions import InMemorySessionService
            from agents.orchestrator_agent import orchestrator_agent

            _session_service = InMemorySessionService()
            _runner = Runner(
                agent=orchestrator_agent,
                app_name=_APP_NAME,
                session_service=_session_service,
            )
            _adk_ready = True
            logger.info("ADK runner initialized successfully.")
        except Exception as exc:
            _adk_error = f"Failed to initialize ADK runner: {exc}"
            logger.error(_adk_error, exc_info=True)

    yield  # server is running

    logger.info("MedGuard UI server shutting down.")


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="MedGuard Agent UI",
    description="Real-time AI agent interface for MedGuard medication management",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── UI route ──────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_ui():
    """Serve the main chat UI."""
    html_path = _UI_DIR / "index.html"
    if not html_path.exists():
        return JSONResponse(
            {"error": "ui/index.html not found."},
            status_code=404,
        )
    return FileResponse(str(html_path), media_type="text/html")


# ── API routes ────────────────────────────────────────────────────────────────

@app.get("/api/status")
async def api_status():
    """Health check — returns ADK status and environment info."""
    api_key_set = (
        bool(os.getenv("GOOGLE_API_KEY", "").strip())
        and os.getenv("GOOGLE_API_KEY") != "your_google_api_key_here"
    )
    return {
        "status": "ok",
        "adk_ready": _adk_ready,
        "adk_error": _adk_error,
        "api_key_configured": api_key_set,
        "model": os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        "patient_id": "pt-001",
        "patient_name": "Asha",
        "server_time_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/session/new")
async def api_new_session():
    """Create a new ADK session and return its ID."""
    if not _adk_ready:
        return JSONResponse(
            {"error": _adk_error or "ADK not ready"},
            status_code=503,
        )

    session_id = f"session-{uuid.uuid4().hex[:12]}"
    user_id    = "user-pt-001"

    try:
        await _session_service.create_session(
            app_name=_APP_NAME,
            user_id=user_id,
            session_id=session_id,
        )
        return {"session_id": session_id, "user_id": user_id}
    except Exception as exc:
        logger.error("create_session failed: %s", exc, exc_info=True)
        return JSONResponse({"error": str(exc)}, status_code=500)


# ── WebSocket chat endpoint ───────────────────────────────────────────────────

async def _stream_agent(
    websocket: WebSocket,
    user_id: str,
    session_id: str,
    text: str,
) -> None:
    """
    Run the ADK agent and forward all events over the WebSocket.

    Event types sent to client:
      {"type": "thinking",    "content": "..."}
      {"type": "tool_call",   "content": "...", "tool": "name"}
      {"type": "tool_result", "content": "...", "tool": "name"}
      {"type": "response",    "content": "<final answer text>"}
      {"type": "error",       "content": "<error message>"}
      {"type": "done"}
    """
    from google.genai import types as genai_types

    content = genai_types.Content(
        role="user",
        parts=[genai_types.Part(text=text)],
    )

    async def _send(data: dict):
        try:
            await websocket.send_text(json.dumps(data, ensure_ascii=False))
        except Exception:
            pass

    await _send({"type": "thinking", "content": "Analyzing your request..."})

    try:
        async for event in _runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=content,
        ):
            # ── Intermediate tool calls ───────────────────────────────────────
            if hasattr(event, "content") and event.content:
                for part in (event.content.parts or []):
                    # Function call (agent calling a sub-agent or tool)
                    if hasattr(part, "function_call") and part.function_call:
                        fc = part.function_call
                        tool_name = getattr(fc, "name", "tool")
                        args_raw  = getattr(fc, "args", {}) or {}
                        arg_str = ", ".join(
                            f"{k}={repr(v)[:50]}"
                            for k, v in (
                                args_raw.items()
                                if isinstance(args_raw, dict)
                                else []
                            )
                        )
                        await _send({
                            "type": "tool_call",
                            "content": f"Calling **{tool_name}**({arg_str})",
                            "tool": tool_name,
                        })

                    # Function response (tool returned a result)
                    if hasattr(part, "function_response") and part.function_response:
                        fr = part.function_response
                        tool_name = getattr(fr, "name", "tool")
                        resp_raw  = getattr(fr, "response", {}) or {}
                        preview   = json.dumps(resp_raw)[:150] if resp_raw else "(empty)"
                        await _send({
                            "type": "tool_result",
                            "content": f"**{tool_name}** returned: `{preview}`",
                            "tool": tool_name,
                        })

            # ── Final response ────────────────────────────────────────────────
            if event.is_final_response():
                response_text = ""
                if event.content and event.content.parts:
                    response_text = "\n".join(
                        p.text
                        for p in event.content.parts
                        if hasattr(p, "text") and p.text
                    ).strip()

                await _send({
                    "type": "response",
                    "content": response_text or "(No response from agent)",
                })

    except Exception as exc:
        logger.error("Agent stream error: %s", exc, exc_info=True)
        await _send({
            "type": "error",
            "content": (
                f"Agent error: {exc}\n\n"
                "Please check your GOOGLE_API_KEY and network connection."
            ),
        })

    await _send({"type": "done"})


@app.websocket("/ws/{session_id}")
async def websocket_chat(websocket: WebSocket, session_id: str):
    """
    WebSocket endpoint for real-time agent chat.

    Client sends:  {"message": "user text here"}
    Server sends:  sequence of typed event frames, ending with {"type": "done"}
    """
    await websocket.accept()

    if not _adk_ready:
        await websocket.send_text(json.dumps({
            "type": "error",
            "content": (
                _adk_error
                or "ADK runner is not initialized. "
                   "Check your GOOGLE_API_KEY in .env and restart the server."
            ),
        }))
        await websocket.close()
        return

    user_id = "user-pt-001"

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data    = json.loads(raw)
                message = data.get("message", "").strip()
            except json.JSONDecodeError:
                message = raw.strip()

            if not message:
                continue

            await _stream_agent(websocket, user_id, session_id, message)

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: session=%s", session_id)
    except Exception as exc:
        logger.error("WebSocket error: %s", exc, exc_info=True)
        try:
            await websocket.send_text(json.dumps({
                "type": "error",
                "content": f"Server error: {exc}",
            }))
        except Exception:
            pass


# ── Offline demo SSE stream ───────────────────────────────────────────────────

@app.get("/api/demo/stream")
async def api_demo_stream():
    """
    Stream the scripted offline demo as Server-Sent Events.
    No GOOGLE_API_KEY needed — runs `python main.py --demo` internally.
    """

    async def _generate():
        import queue as _queue
        import threading

        q: _queue.Queue = _queue.Queue()
        done_sentinel = object()

        class _QueueWriter(io.TextIOBase):
            def write(self, s):
                if s:
                    q.put(s)
                return len(s)
            def flush(self):
                pass

        def _run_demo():
            old_stdout = sys.stdout
            sys.stdout = _QueueWriter()  # type: ignore[assignment]
            try:
                from main import _run_scripted_demo
                _run_scripted_demo(patient_id="pt-001")
            except Exception as exc:
                sys.stdout = old_stdout
                q.put(f"\nDemo error: {exc}\n")
            finally:
                sys.stdout = old_stdout
                q.put(done_sentinel)

        thread = threading.Thread(target=_run_demo, daemon=True)
        thread.start()

        buffer = ""
        while True:
            try:
                item = q.get(timeout=0.05)
            except _queue.Empty:
                await asyncio.sleep(0.03)
                continue

            if item is done_sentinel:
                if buffer:
                    yield f"data: {json.dumps({'text': buffer})}\n\n"
                yield f"data: {json.dumps({'done': True})}\n\n"
                break

            buffer += item
            # Flush on newlines
            if "\n" in buffer:
                lines = buffer.split("\n")
                for line in lines[:-1]:
                    yield f"data: {json.dumps({'text': line + chr(10)})}\n\n"
                    await asyncio.sleep(0.015)
                buffer = lines[-1]

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="ui_server",
        description="MedGuard Web UI Server",
    )
    p.add_argument("--host",      default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    p.add_argument("--port",      default=8000, type=int, help="Port (default: 8000)")
    p.add_argument("--no-open",   action="store_true", help="Don't auto-open browser")
    p.add_argument(
        "--log-level",
        default=os.getenv("LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return p.parse_args()


def main():
    import uvicorn

    args = _parse_args()

    level = getattr(logging, args.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    for noisy in ("httpx", "httpcore", "google.auth", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    url = f"http://{args.host}:{args.port}"
    print(f"\n{'=' * 58}")
    print(f"  🏥  MedGuard AI Agent — Web UI")
    print(f"  🌐  Open: {url}")
    print(f"  📋  API:  {url}/docs")
    print(f"  Press Ctrl+C to stop")
    print(f"{'=' * 58}\n")

    if not args.no_open:
        import threading
        import webbrowser

        def _open_browser():
            time.sleep(1.5)
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=_open_browser, daemon=True).start()

    uvicorn.run(
        "ui_server:app",
        host=args.host,
        port=args.port,
        log_level=args.log_level.lower(),
        reload=False,
    )


if __name__ == "__main__":
    main()
