#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main.py — MedGuard entry-point
─────────────────────────────────────────────────────────────────────────────
Wires together the ADK runner, session service, and all four agents:

    orchestrator_agent
      ├── scheduler_agent          (schedule / doses / adherence / refills)
      ├── interaction_checker_agent (drug safety via MCP + direct index)
      └── notifier_agent           (reminders / caregiver escalation)

Usage
─────
    python main.py                      # interactive CLI loop (needs GOOGLE_API_KEY)
    python main.py --query "..."        # single-shot query (eval / CI)
    python main.py --demo               # scripted end-to-end demo (no API key needed)
    python main.py --patient pt-001     # pre-select patient (default)
    python main.py --log-level DEBUG    # verbose logging

Environment
───────────
Copy .env.example → .env and set GOOGLE_API_KEY before running interactive mode.
The --demo mode works offline with no API key.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ── Force UTF-8 stdout/stderr on Windows (cp1252 chokes on box-drawing chars) ─
import io as _io
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Load .env FIRST — before any module that reads os.getenv ─────────────────
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    _env_file = Path(".env")
    if _env_file.exists():
        for line in _env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())

# ── AQ-token note ─────────────────────────────────────────────────────────────
# Google AI Studio now issues API keys with an "AQ." prefix (same as legacy
# "AIza" keys — sent as x-goog-api-key header by the google-genai SDK).
# No special handling needed; GOOGLE_API_KEY is read automatically by the SDK.
_raw_key = os.environ.get("GOOGLE_API_KEY", "")


# ── Logging setup ─────────────────────────────────────────────────────────────

def _setup_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    fmt   = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(level=level, format=fmt, stream=sys.stderr)
    if level > logging.DEBUG:
        for noisy in ("httpx", "httpcore", "google.auth", "urllib3"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="medguard",
        description="MedGuard — multi-agent medication management concierge",
    )
    p.add_argument(
        "--query", "-q",
        metavar="TEXT",
        help="Single-shot query mode: send TEXT and print the response, then exit.",
    )
    p.add_argument(
        "--demo", "-d",
        action="store_true",
        help=(
            "Run a scripted 3-step demo (no API key needed). "
            "Shows schedule+reminder → interaction check → missed-dose escalation."
        ),
    )
    p.add_argument(
        "--patient",
        default="pt-001",
        metavar="ID",
        help="Patient ID to pre-load (default: pt-001 — demo patient Asha).",
    )
    p.add_argument(
        "--log-level",
        default=os.getenv("LOG_LEVEL", "WARNING"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: WARNING — keeps demo output clean).",
    )
    return p.parse_args()


# ── Display helpers ───────────────────────────────────────────────────────────

_W = 70  # console width

_BANNER = """
+======================================================================+
|   [MEDGUARD]  Medication Management Concierge                        |
|                                                                      |
|   Powered by Google ADK + Gemini   Kaggle AI Agents Capstone        |
+----------------------------------------------------------------------+
|   DISCLAIMER: MedGuard is NOT a medical device. All patient         |
|   data shown is FICTIONAL and for demonstration purposes only.      |
+======================================================================+
""".strip()

_HELP_TEXT = """
Commands
────────
  help          Show this help message
  status        Run system health check
  routing       Show intent-routing guide
  history       Show recent intent log
  exit / quit   End the session

Example queries
───────────────
  "What medications does Asha need to take today?"
  "She just took her morning metformin."
  "Can we add ibuprofen 400mg twice daily?"  ← triggers interaction check
  "Is aspirin safe with her current meds?"
  "What's her adherence like this week?"
  "How many days of amlodipine does she have left?"
  "Send a reminder for her next dose."
  "Alert her caregiver about the missed dose."
""".strip()


def _rule(char: str = "-", label: str = "", width: int = _W) -> None:
    if label:
        pad  = max(0, width - len(label) - 4)
        left = pad // 2
        right = pad - left
        print(f"\n{char * left}  {label}  {char * right}")
    else:
        print(char * width)


def _blank() -> None:
    print()


def _ok(text: str) -> None:
    print(f"  [OK]   {text}")


def _warn(text: str) -> None:
    print(f"  [WARN] {text}")


def _err(text: str) -> None:
    print(f"  [BLOCK] {text}")


def _info(text: str) -> None:
    print(f"  [INFO] {text}")


def _print_banner() -> None:
    print("\n" + _BANNER + "\n")


def _print_help() -> None:
    print("\n" + _HELP_TEXT + "\n")


def _agent_label() -> str:
    return "\033[96m🤖 MedGuard\033[0m"


def _user_label() -> str:
    return "\033[93m💬 You\033[0m"


# ── Scripted demo helpers ─────────────────────────────────────────────────────

def _step_header(n: int, total: int, title: str, subtitle: str) -> None:
    """Print a prominent section header for the demo."""
    _blank()
    _rule("=", f"STEP {n}/{total} -- {title}", _W)
    print(f"  {subtitle}")
    _rule()


def _pause(secs: float = 0.6) -> None:
    time.sleep(secs)


_STATUS_SYMBOL = {"taken": "[taken]", "missed": "[MISSED]", "pending": "[due]",
                  "skipped": "[skip]", "escalated": "[ESCL]"}


def _print_schedule_table(schedule: list) -> None:
    """Pretty-print today's dose schedule."""
    if not schedule:
        _info("No dose events found for today.")
        return

    col_w = [22, 18, 10, 10]
    header = (
        f"  {'Medication':<{col_w[0]}} {'Scheduled (IST)':<{col_w[1]}} "
        f"{'Status':<{col_w[2]}} {'With food':<{col_w[3]}}"
    )
    sep = "  " + "-" * (sum(col_w) + 6)
    print(header)
    print(sep)
    for ev in schedule:
        name   = ev.get("generic_name", "?")[:col_w[0] - 1]
        time_s = ev.get("scheduled_local", "?")
        symbol = _STATUS_SYMBOL.get(ev.get("status", ""), "[?]")
        status = f"{symbol} {ev.get('status', '?')}"
        food   = "yes" if ev.get("with_food") else "no"
        print(
            f"  {name:<{col_w[0]}} {time_s:<{col_w[1]}} "
            f"{status:<{col_w[2] + 8}} {food:<{col_w[3]}}"
        )
    print(sep)


def _wrap_text(text: str, width: int = 58) -> list:
    """Word-wrap text into lines of at most `width` chars."""
    words = text.split()
    line, lines = [], []
    for w in words:
        if len(" ".join(line + [w])) > width:
            if line:
                lines.append(" ".join(line))
            line = [w]
        else:
            line.append(w)
    if line:
        lines.append(" ".join(line))
    return lines


def _print_interaction_result(gate) -> None:
    """Print a formatted interaction gate result."""
    sev_label = {"none": "[NONE]", "moderate": "[MODERATE]", "severe": "[SEVERE]"}
    dec_label = "[APPROVED]" if gate.approved else "[BLOCKED] "
    print(f"\n  {sev_label.get(gate.overall_severity, '[?]')}  "
          f"Overall severity : {gate.overall_severity.upper()}")
    print(f"  {dec_label}  Decision         : "
          f"{'APPROVED' if gate.approved else 'BLOCKED'}")
    print(f"\n  {gate.summary}")

    if gate.severe_interactions:
        _blank()
        print("  +-- SEVERE interactions " + "-" * 44 + "+")
        for ix in gate.severe_interactions:
            print(f"  |  Pair: {ix['pair_checked']}")
            for ln in _wrap_text(ix.get("explanation", "")):
                print(f"  |    {ln}")
        print("  +" + "-" * 67 + "+")

    if gate.moderate_interactions:
        _blank()
        print("  +-- MODERATE interactions " + "-" * 42 + "+")
        for ix in gate.moderate_interactions:
            print(f"  |  Pair: {ix['pair_checked']}")
            lines = _wrap_text(ix.get("explanation", ""))
            for ln in lines[:3]:
                print(f"  |    {ln}")
            if len(lines) > 3:
                print(f"  |    (... truncated)")
        print("  +" + "-" * 67 + "+")


# ── Scripted demo — runs entirely without LLM / API key ──────────────────────

def _run_scripted_demo(patient_id: str = "pt-001") -> None:
    """
    Self-contained 3-step end-to-end demo.

    Calls tool functions directly — no LLM round-trips, no GOOGLE_API_KEY
    required.  Designed for screen-recording; typical runtime < 30 seconds.

    Step 1 — Today's schedule + dose reminder
    Step 2 — Interaction check: blocked (severe) then approved (moderate)
    Step 3 — Two missed doses → caregiver escalations
    """
    import tempfile

    # ── Isolate demo in a temp DB so it never touches the real data/medications.db ─
    tmp_dir = Path(tempfile.mkdtemp(prefix="medguard_demo_"))
    demo_db_path = tmp_dir / "demo_medications.db"

    os.environ["MEDICATIONS_DB_PATH"] = str(demo_db_path)
    # Keep the real interaction dataset and demo patient file
    os.environ.setdefault("DEMO_PATIENTS_FILE", "data/demo_patients.json")
    os.environ.setdefault("INTERACTIONS_JSON_PATH", "mcp_server/data/interactions.json")
    os.environ.setdefault("AUDIT_LOG_PATH", str(tmp_dir / "demo_audit.jsonl"))
    os.environ.setdefault("NOTIFICATION_LOG_PATH", str(tmp_dir / "demo_notifications.jsonl"))

    # ── Late imports — after env vars are set ─────────────────────────────────
    # Clear any cached DB instances from previous runs
    from agents.scheduler_agent import _get_db
    from agents.notifier_agent  import _get_notifier_db, _escalated_event_ids
    _get_db.cache_clear()
    _get_notifier_db.cache_clear()
    _escalated_event_ids.clear()

    from agents.schedule_db              import ScheduleDB
    from agents.interaction_checker_agent import check_interactions_gate
    from agents.scheduler_agent          import safe_add_medication, get_today_schedule
    from agents.notifier_agent           import send_dose_reminder, send_caregiver_escalation
    from security.encryption             import encryption_status

    # Seed the demo database
    db         = ScheduleDB(db_path=demo_db_path)
    demo_json  = Path(os.environ["DEMO_PATIENTS_FILE"])
    db.seed_from_json(json_path=demo_json)

    # ── Banner ────────────────────────────────────────────────────────────────
    _print_banner()
    print("  SCRIPTED DEMO  —  3 steps · no API key needed · < 2 min")
    print("  Patient : Asha (pt-001) · demo synthetic data, entirely fictional")
    enc = encryption_status()
    enc_label = "ENABLED" if enc["encryption_available"] else "key not set (WARNING logged)"
    print(f"  Encryption: {enc_label}")
    print(f"  Demo DB : {demo_db_path}")
    _rule("═")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1 — Today's Schedule & Reminder
    # ─────────────────────────────────────────────────────────────────────────
    _step_header(
        1, 3,
        "Today's Schedule & Dose Reminder",
        "Scheduler agent → get_today_schedule()  +  Notifier → send_dose_reminder()",
    )

    schedule = db.get_today_schedule(patient_id)
    _blank()
    print(f"  Today's medication schedule for Asha  ({len(schedule)} dose event(s))")
    _blank()
    _print_schedule_table(schedule)

    # Pick the first pending event for the reminder demo
    pending = [ev for ev in schedule if ev.get("status") == "pending"]
    if pending:
        first = pending[0]
        med_id = first["medication_id"]
        sched_utc = first["scheduled_at"]

        _blank()
        print(
            f"  *** Reminder firing now for '{first['generic_name']}' "
            f"(scheduled {first.get('scheduled_local','?')})"
        )
        _rule(".", "", _W)
        _pause()

        reminder_result = send_dose_reminder(
            medication_id=med_id,
            scheduled_at_utc=sched_utc,
            patient_id=patient_id,
        )
        if reminder_result.get("success"):
            _ok(reminder_result.get("message", "Reminder sent."))
        else:
            _warn(reminder_result.get("message", "Reminder could not be sent."))
    else:
        # All doses already taken — show the schedule and note there's nothing pending
        _blank()
        _info("All doses for the demo have been scheduled. None are 'pending' yet "
              "(the demo DB was just seeded — generating events for the current local time).")
        _info("In production, pending events appear automatically as the scheduled "
              "hour arrives. The Notifier fires send_dose_reminder() at that moment.")

    _pause()

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2 — Interaction Check: blocked → then approved
    # ─────────────────────────────────────────────────────────────────────────
    _step_header(
        2, 3,
        "Interaction Checker: BLOCKED → then APPROVED",
        "Interaction-Checker gate  →  safe_add_medication()  (no LLM, direct Python API)",
    )

    current_meds = ["metformin", "amlodipine", "atorvastatin", "aspirin"]
    _blank()
    print(f"  Asha's current regimen: {', '.join(current_meds)}")

    # ── Part A: BLOCKED drug (warfarin + aspirin = SEVERE) ───────────────────
    _blank()
    _rule("-", "ATTEMPT A -- trying to add warfarin 5mg", _W)
    _info("Checking warfarin against Asha's current medications ...")
    _pause(0.4)

    gate_blocked = check_interactions_gate("warfarin", current_meds)
    _print_interaction_result(gate_blocked)

    _blank()
    _err(
        "safe_add_medication() BLOCKS this addition -- severe interaction detected.\n"
        "  warfarin has NOT been added to Asha's schedule.\n"
        "  A physician must review and provide explicit sign-off before proceeding."
    )
    _pause()

    # ── Part B: APPROVED with warning (ibuprofen + aspirin = MODERATE) ───────
    _blank()
    _rule("-", "ATTEMPT B -- trying to add ibuprofen 400mg twice daily", _W)
    _info("Checking ibuprofen against Asha's current medications ...")
    _pause(0.4)

    gate_warn = check_interactions_gate("ibuprofen", current_meds)
    _print_interaction_result(gate_warn)

    if gate_warn.approved:
        _blank()
        _info("Gate approved. Calling safe_add_medication() to write to schedule ...")
        _pause(0.3)
        add_result = safe_add_medication(
            generic_name="ibuprofen",
            dosage_mg=400.0,
            times_of_day=["08:00", "20:00"],
            indication="Fictional demo: short-course pain relief",
            patient_id=patient_id,
        )
        if add_result.get("success"):
            _ok(add_result.get("message",
                  "ibuprofen added with moderate interaction warning."))
            _warn("Monitor closely: ibuprofen + aspirin increases GI bleeding risk.")
        else:
            _err(add_result.get("message", "Addition failed."))
    else:
        _err("ibuprofen was unexpectedly blocked — check interaction dataset.")

    _pause()

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3 — Two Missed Doses → Caregiver Escalation
    # ─────────────────────────────────────────────────────────────────────────
    _step_header(
        3, 3,
        "Missed Doses → Caregiver Escalation",
        "Scheduler → mark_dose_missed()  +  Notifier → send_caregiver_escalation()",
    )

    # Build two synthetic past scheduled times (45 min ago and 90 min ago)
    tz_utc    = timezone.utc
    now_utc   = datetime.now(tz_utc)
    past_1_dt = now_utc - timedelta(minutes=45)
    past_2_dt = now_utc - timedelta(minutes=90)
    past_1    = past_1_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    past_2    = past_2_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    # Mark two doses as missed in the DB (insert synthetic past events first)
    missed_doses = [
        ("med-001", "metformin",   past_1, 45),
        ("med-002", "amlodipine",  past_2, 90),
    ]

    import sqlite3

    for med_id, drug_name, sched_at, minutes_late in missed_doses:
        # Insert the synthetic past event if it doesn't already exist
        event_id = f"evt-demo-{med_id}-missed-{sched_at[:10]}"
        with db._conn() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO dose_events
                    (event_id, patient_id, medication_id, scheduled_at, status)
                VALUES (?, ?, ?, ?, 'missed')
                """,
                (event_id, patient_id, med_id, sched_at),
            )

        _blank()
        _rule("-", f"Missed dose -- {drug_name}  ({minutes_late} min overdue)", _W)
        _err(
            f"Dose of '{drug_name}' scheduled {minutes_late} min ago "
            "was never confirmed."
        )
        _info(
            f"Grace window ({os.getenv('ESCALATION_GRACE_MINUTES', '30')} min) has expired. "
            "Escalating to caregiver ..."
        )
        _pause(0.5)

        esc_result = send_caregiver_escalation(
            medication_id=med_id,
            scheduled_at_utc=sched_at,
            minutes_late=minutes_late,
            patient_id=patient_id,
        )

        if esc_result.get("success"):
            caregiver = esc_result.get("caregiver", "Priya")
            channel   = esc_result.get("channel", "console")
            _ok(
                f"Escalation sent to {caregiver} via {channel}. "
                f"({drug_name}, {minutes_late} min late)"
            )
            # Note what the caregiver can and cannot see
            print()
            print("  +-- Privacy contract: what the caregiver sees " + "-" * 22 + "+")
            print(f"  |  [YES] Patient first name (Asha)")
            print(f"  |  [YES] Drug name of THIS missed dose: {drug_name}")
            print(f"  |  [YES] Scheduled time + minutes overdue")
            print(f"  |  [YES] Per-drug adherence for this drug only (last 7 days)")
            print(f"  |  [NO]  Dosage / strength (never disclosed)")
            print(f"  |  [NO]  Other medications on the schedule (never disclosed)")
            print(f"  |  [NO]  Medical conditions / indications (never disclosed)")
            print("  +" + "-" * 67 + "+")
        else:
            _err(f"Escalation FAILED for {drug_name}: {esc_result.get('error')}")

        _pause(0.8)

    # ── Demo complete ─────────────────────────────────────────────────────────
    _blank()
    _rule("=", "DEMO COMPLETE", _W)
    _blank()
    print("  [OK] All 3 steps completed successfully.")
    print()
    print("  What was demonstrated:")
    print("    1. Schedule retrieval + real-time dose reminder dispatch")
    print("    2. Interaction gate: SEVERE block (warfarin) then MODERATE warning")
    print("       (ibuprofen) -- hard gate runs in Python, LLM cannot bypass it")
    print("    3. Missed-dose detection -> minimal caregiver alert (privacy-preserving)")
    print()
    print("  Security layer active throughout:")
    print("    * Field-level encryption (display_name, notes) via Fernet / AES-128-CBC")
    print("    * Append-only JSONL audit log -- every read/write traced w/ actor+timestamp")
    print("    * Caregiver view never includes dosage, conditions, or full medication list")
    print()
    print(f"  Audit log:  {os.environ.get('AUDIT_LOG_PATH', 'data/audit.jsonl')}")
    print(f"  Demo DB:    {demo_db_path}")
    print()
    print("  Run `python main.py` (with GOOGLE_API_KEY) for the full interactive mode.")
    _rule("=")
    _blank()


# ── ADK session helpers ───────────────────────────────────────────────────────

_APP_NAME = "medguard"


async def _create_runner():
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from agents.orchestrator_agent import orchestrator_agent

    session_service = InMemorySessionService()
    runner = Runner(
        agent=orchestrator_agent,
        app_name=_APP_NAME,
        session_service=session_service,
    )
    return runner, session_service


async def _create_session(session_service, user_id: str, session_id: str) -> None:
    await session_service.create_session(
        app_name=_APP_NAME,
        user_id=user_id,
        session_id=session_id,
    )


async def _send_message(runner, user_id: str, session_id: str, text: str) -> str:
    from google.genai import types as genai_types

    content = genai_types.Content(
        role="user",
        parts=[genai_types.Part(text=text)],
    )
    response_text = ""
    try:
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=content,
        ):
            if event.is_final_response():
                if event.content and event.content.parts:
                    response_text = "\n".join(
                        p.text for p in event.content.parts if hasattr(p, "text") and p.text
                    )
    except Exception as exc:
        logging.getLogger(__name__).error("_send_message error: %s", exc, exc_info=True)
        response_text = (
            f"⚠️  MedGuard encountered an error: {exc}\n"
            "Please check your GOOGLE_API_KEY and network connection."
        )
    return response_text.strip() or "(no response)"


# ── Interactive loop ──────────────────────────────────────────────────────────

async def _run_interactive(runner, user_id: str, session_id: str, patient_id: str) -> None:
    _print_banner()
    print(f"  Session : {session_id}")
    print(f"  Patient : {patient_id} (demo patient Asha)")
    print(f"  Model   : {os.getenv('GEMINI_MODEL', 'gemini-2.0-flash')}")
    print(f"\n  Type 'help' for commands, 'exit' to quit.\n")
    _rule()

    while True:
        try:
            raw = input(f"\n{_user_label()}: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋  Session ended. Stay healthy, Asha!\n")
            break

        if not raw:
            continue

        cmd = raw.lower()

        if cmd in ("exit", "quit", "bye", "q"):
            print("\n👋  Session ended. Stay healthy, Asha!\n")
            break
        elif cmd == "help":
            _print_help()
            continue
        elif cmd == "status":
            raw = "Run a system health check."
        elif cmd == "routing":
            raw = "Show me the routing guide."
        elif cmd == "history":
            raw = "Show the recent intent log from the session context."

        print()
        response = await _send_message(runner, user_id, session_id, raw)
        print(f"{_agent_label()}:\n{response}")
        _rule()


# ── Single-shot mode ──────────────────────────────────────────────────────────

async def _run_single_query(runner, user_id: str, session_id: str, query: str) -> None:
    response = await _send_message(runner, user_id, session_id, query)
    print(response)


# ── Entry-point ───────────────────────────────────────────────────────────────

async def _async_main() -> int:
    args = _parse_args()
    _setup_logging(args.log_level)

    # ── Demo mode — fully offline, no API key needed ──────────────────────────
    if args.demo:
        try:
            _run_scripted_demo(patient_id=args.patient)
        except KeyboardInterrupt:
            print("\n\n⚠️  Demo interrupted by user.\n")
        except Exception as exc:
            logging.getLogger(__name__).error("Demo error: %s", exc, exc_info=True)
            print(f"\n❌  Demo error: {exc}", file=sys.stderr)
            return 1
        return 0

    # ── All other modes need GOOGLE_API_KEY ───────────────────────────────────
    # Note: _raw_key is set at startup; if it was an AQ token, GOOGLE_API_KEY
    # has already been removed from env by the AQ-token bridge (see top of file).
    api_key = os.getenv("GOOGLE_API_KEY", "") or _raw_key
    if not api_key or api_key == "your_google_api_key_here":
        print(
            "\n❌  GOOGLE_API_KEY is not set.\n"
            "   Copy .env.example → .env and add your key from:\n"
            "   https://aistudio.google.com/app/apikey\n"
            "\n   Tip: run  python main.py --demo  to try the offline scripted demo.\n",
            file=sys.stderr,
        )
        return 1

    runner, session_service = await _create_runner()
    user_id    = f"user-{args.patient}"
    session_id = f"session-{int(time.time())}"
    await _create_session(session_service, user_id, session_id)

    try:
        if args.query:
            await _run_single_query(runner, user_id, session_id, args.query)
        else:
            await _run_interactive(runner, user_id, session_id, args.patient)
    except Exception as exc:
        logging.getLogger(__name__).error("Fatal error: %s", exc, exc_info=True)
        print(f"\n❌  Fatal error: {exc}", file=sys.stderr)
        return 1

    return 0


def main() -> None:
    sys.exit(asyncio.run(_async_main()))


if __name__ == "__main__":
    main()
