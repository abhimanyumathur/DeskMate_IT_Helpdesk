"""IT Helpdesk MCP Server.

Exposes two tools over MCP (streamable HTTP):
  - create_support_ticket: create a new IT support ticket
  - check_ticket_status:   look up an existing ticket by its ID

Tickets live in an in-memory Python dictionary, seeded from
data/mcp_tool_data.json. Because the dictionary lives in this process, keep the
server running while you use the chatbot. Restarting it resets the tickets to
the seed data.

Run with:  python mcp_server.py      (serves http://localhost:3000/mcp)
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

from mcp.server import MCPServer

HOST = "127.0.0.1"
PORT = 3000
SEED_FILE = Path(__file__).resolve().parent / "data" / "mcp_tool_data.json"

VALID_PRIORITIES = ("Low", "Medium", "High")

mcp_server = MCPServer(
    name="IT Helpdesk MCP Server",
    version="1.0.0",
    instructions="Create IT support tickets and check the status of existing tickets.",
)

# ------------------------------------------------------------------ storage
# ticket_id -> ticket dict. This is the in-memory "database".
TICKETS: dict[str, dict] = {}


def _load_seed_tickets() -> None:
    with open(SEED_FILE, encoding="utf-8") as f:
        for ticket in json.load(f):
            TICKETS[ticket["ticket_id"].upper()] = dict(ticket)


def _next_ticket_id() -> str:
    numbers = [int(tid.split("-")[1]) for tid in TICKETS if tid.split("-")[-1].isdigit()]
    return f"IT-{max(numbers, default=100) + 1}"


_load_seed_tickets()


# -------------------------------------------------------------------- tools
@mcp_server.tool(
    name="create_support_ticket",
    description=(
        "Create a new IT support ticket for an employee. Use when the user asks to "
        "raise, log, open or create a ticket, or when an issue needs the IT team. "
        "Returns the created ticket, including its new ticket_id."
    ),
)
def create_support_ticket(
    employee: str,
    issue: str,
    description: str,
    priority: str = "Medium",
) -> str:
    """Create a ticket.

    Args:
        employee: Name of the employee reporting the issue.
        issue: Short title of the issue, e.g. "Laptop running slowly".
        description: More detail about the problem.
        priority: One of Low, Medium or High.
    """
    priority = priority.strip().capitalize()
    if priority not in VALID_PRIORITIES:
        priority = "Medium"

    ticket = {
        "ticket_id": _next_ticket_id(),
        "employee": employee.strip() or "Unknown",
        "issue": issue.strip(),
        "description": description.strip(),
        "priority": priority,
        "status": "Open",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    TICKETS[ticket["ticket_id"]] = ticket
    return json.dumps({"result": "created", "ticket": ticket})


@mcp_server.tool(
    name="check_ticket_status",
    description=(
        "Get the current status and details of an existing IT support ticket by its "
        "ID, e.g. IT-101."
    ),
)
def check_ticket_status(ticket_id: str) -> str:
    """Look up a ticket.

    Args:
        ticket_id: The ticket ID, e.g. IT-101.
    """
    key = ticket_id.strip().upper()
    if key.isdigit():  # allow "101" as shorthand for "IT-101"
        key = f"IT-{key}"

    ticket = TICKETS.get(key)
    if ticket is None:
        return json.dumps(
            {
                "result": "not_found",
                "message": f"No ticket found with ID {key}.",
                "known_ticket_ids": sorted(TICKETS),
            }
        )
    return json.dumps({"result": "found", "ticket": ticket})


# ---------------------------------------------------------------------- run
if __name__ == "__main__":
    # On Windows the default Proactor loop logs a harmless ConnectionResetError
    # each time a short-lived client disconnects; a Selector loop avoids that.
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None

    print(f"IT Helpdesk MCP Server running at http://localhost:{PORT}/mcp")
    print(f"Loaded {len(TICKETS)} seed tickets: {', '.join(TICKETS)}")
    asyncio.run(
        mcp_server.run_streamable_http_async(host=HOST, port=PORT),
        loop_factory=loop_factory,
    )
