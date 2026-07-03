"""
mcp_server/server.py
────────────────────
MedGuard MCP server entry-point.

Delegates to drug_interaction_server which owns the FastMCP app and
all tool definitions.  This thin wrapper exists so docker-compose and
the CLI can both use:

    python mcp_server/server.py [--http] [--port 8081]

Usage (stdio — used by ADK McpToolset):
    python mcp_server/server.py

Usage (HTTP/SSE — used by docker-compose):
    python mcp_server/server.py --http [--port 8081]
"""

from mcp_server.drug_interaction_server import main

if __name__ == "__main__":
    main()
