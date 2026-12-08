"""Core logic for DeskMate, the AI-powered IT Helpdesk Assistant.

Pieces:
  1. RAG:          it_sector.txt -> section chunks -> Voyage AI embeddings -> Qdrant
                   (in-memory vector DB), exposed to Claude as `search_it_knowledge_base`.
  2. Tool calling: `get_current_datetime` (runs here, client side) and `web_search`
                   (Anthropic server tool: runs on Anthropic's side, no code needed here).
  3. MCP:          `create_support_ticket` / `check_ticket_status`, discovered from
                   the IT Helpdesk MCP Server (mcp_server.py) and called over HTTP.
  4. Agent loop:   send the conversation + tools to Claude, run whatever tools it
                   asks for, feed results back, repeat until it answers.

streamlit.py is only the UI; everything here can also be used from a notebook.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import anthropic
import voyageai
from dotenv import load_dotenv
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from qdrant_client import QdrantClient, models

# ------------------------------------------------------------------ config
APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")

FAQ_FILE = APP_DIR / "data" / "it_sector.txt"
MCP_SERVER_URL = "http://localhost:3000/mcp"

MODELS = {
    "Claude Opus 5.5": "claude-opus-5-5",
    "Claude Sonnet 5.5": "claude-sonnet-5-5",
    "Claude Haiku 5.5": "claude-haiku-5-5",
}
DEFAULT_MODEL = "claude-opus-5-5"
EFFORT_LEVELS = ["low", "medium", "high"]
DEFAULT_EFFORT = "medium"

# Models that support server-side refusal fallbacks (re-run on a fallback model
# if a safety classifier declines the request). Haiku has no server-side fallback.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

EMBEDDING_MODEL = "voyage-4-lite"
COLLECTION = "it_support_faq"
MAX_LOOP_STEPS = 10

# ===================================================================== RAG


def chunk_by_section(text: str) -> list[str]:
    """Split the FAQ on its '## ' headings: one chunk per topic (Q + A)."""
    parts = re.split(r"\n(?=## )", text.strip())
    return [p.strip() for p in parts if p.strip()]


class ITKnowledgeBase:
    """IT Support FAQ stored in a Qdrant vector database with Voyage AI embeddings."""

    def __init__(self, faq_file: Path = FAQ_FILE):
        self.voyage = voyageai.Client()  # reads VOYAGE_API_KEY
        self.db = QdrantClient(":memory:")  # in-process vector DB
        self.chunks = chunk_by_section(faq_file.read_text(encoding="utf-8"))

        vectors = self._embed(self.chunks, input_type="document")
        self.db.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
        )
        self.db.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=i,
                    vector=vec,
                    payload={"title": chunk.splitlines()[0].lstrip("# ").strip(), "content": chunk},
                )
                for i, (chunk, vec) in enumerate(zip(self.chunks, vectors))
            ],
        )

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        return self.voyage.embed(texts, model=EMBEDDING_MODEL, input_type=input_type).embeddings

    def search(self, query: str, k: int = 3) -> list[dict]:
        query_vector = self._embed([query], input_type="query")[0]
        hits = self.db.query_points(COLLECTION, query=query_vector, limit=k, with_payload=True).points
        return [
            {"title": h.payload["title"], "score": round(h.score, 3), "content": h.payload["content"]}
            for h in hits
        ]

    def __len__(self) -> int:
        return len(self.chunks)


# ================================================== local (client) tools


def get_current_datetime(date_format: str = "%A, %d %B %Y, %H:%M:%S") -> str:
    """Current local date and time, formatted with a strftime format string."""
    if not date_format:
        raise ValueError("date_format cannot be empty")
    now = datetime.now().astimezone()
    return f"{now.strftime(date_format)} (timezone: {now.tzname()})"


LOCAL_TOOL_SCHEMAS = [
    {
        "name": "search_it_knowledge_base",
        "description": (
            "Search the company's IT Support FAQ (vector database) for troubleshooting "
            "steps and how-to guidance. Covers: network connectivity, software "
            "installation and configuration, slow computer / performance, data backup "
            "and recovery, email setup, virus and malware protection, printer and "
            "hardware issues, VPN setup, and smartphone/tablet issues. Use this first "
            "for any IT how-to or troubleshooting question."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The employee's question, in plain words."}
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_current_datetime",
        "description": "Returns the current local date and time.",
        "input_schema": {
            "type": "object",
            "properties": {
                "date_format": {
                    "type": "string",
                    "description": "Optional Python strftime format, e.g. '%H:%M:%S' for just the time.",
                }
            },
            "required": [],
            "additionalProperties": False,
        },
    },
]

# Anthropic server tool: Claude runs the search on Anthropic's side and the
# results come back inside the same response. Nothing to execute locally.
WEB_SEARCH_TOOL = {"type": "web_search_20260318", "name": "web_search", "max_uses": 3}


# ============================================================= MCP client


async def _mcp_call(fn: Callable):
    """Open a fresh MCP connection, run fn(session), then close the connection."""
    async with streamable_http_client(MCP_SERVER_URL) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            return await fn(session)


def list_mcp_tools() -> list[dict]:
    """Fetch the MCP server's tools and convert them to Claude tool definitions."""

    async def _list(session):
        return await session.list_tools()

    result = asyncio.run(_mcp_call(_list))
    return [
        {"name": t.name, "description": t.description or t.name, "input_schema": t.input_schema}
        for t in result.tools
    ]


def call_mcp_tool(name: str, arguments: dict) -> tuple[str, bool]:
    """Call one MCP tool. Returns (text output, is_error)."""

    async def _call(session):
        return await session.call_tool(name, arguments)

    result = asyncio.run(_mcp_call(_call))
    text = "\n".join(block.text for block in result.content if block.type == "text")
    return text, bool(getattr(result, "is_error", False))


def mcp_server_online() -> bool:
    try:
        list_mcp_tools()
        return True
    except Exception:
        return False


# ============================================================ agent loop

SYSTEM_PROMPT = """You are DeskMate, the AI IT Helpdesk Assistant for our organization. Employees chat with you about IT problems.

How to use your tools:
- IT how-to and troubleshooting questions (network, Wi-Fi, slow computer, email setup, software install, backups, malware, printers, VPN, phones): call search_it_knowledge_base first and base your answer on what it returns. Say the steps come from the IT Support FAQ.
- web_search: use it when the employee asks you to search, wants the latest information, or names a specific product/version/error the FAQ does not cover (for example Windows 11 or Outlook issues). Mention the sources you used.
- create_support_ticket: use it when the employee asks to raise, log or create a ticket, or wants the IT team to take over. Use the employee's name below. Write a short issue title and a clear description from the conversation. Choose priority: High if they cannot work at all or security is at risk, Medium if work is slowed, Low otherwise.
- check_ticket_status: use it when the employee asks about a ticket. Ticket IDs look like IT-101.
- get_current_datetime: use it for any question about today's date or the current time. Never guess the date.

How to answer:
- Be friendly and brief. Give troubleshooting steps as a short numbered list.
- After creating or checking a ticket, state the ticket ID, issue, priority and status.
- If the problem persists after the steps, offer to create a support ticket.
- Only help with IT-support topics; politely decline anything unrelated."""


@dataclass
class ToolEvent:
    """One tool call made during a turn, for display in the UI."""

    kind: str  # "RAG", "MCP", "Tool", "Web search"
    name: str
    input: dict
    output: Any = None
    is_error: bool = False


@dataclass
class TurnResult:
    answer: str
    events: list[ToolEvent] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)  # web search results: {title, url}
    stop_reason: str | None = None
    model: str | None = None


def _parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return text


def _run_local_or_mcp_tool(block, kb: ITKnowledgeBase | None, mcp_tool_names: set[str]) -> tuple[str, ToolEvent]:
    """Execute one client-side tool_use block. Returns (text for Claude, event for UI)."""
    name, args = block.name, dict(block.input or {})

    if name == "search_it_knowledge_base":
        if kb is None:
            raise RuntimeError("The IT knowledge base is not available (check VOYAGE_API_KEY).")
        hits = kb.search(str(args.get("query", "")))
        text = "\n\n---\n\n".join(f"[{h['title']}] (similarity {h['score']})\n{h['content']}" for h in hits)
        return text or "No matching FAQ entries.", ToolEvent("RAG", name, args, hits)

    if name == "get_current_datetime":
        text = get_current_datetime(args.get("date_format") or "%A, %d %B %Y, %H:%M:%S")
        return text, ToolEvent("Tool", name, args, text)

    if name in mcp_tool_names:
        text, is_error = call_mcp_tool(name, args)
        return text, ToolEvent("MCP", name, args, _parse_json(text), is_error)

    raise ValueError(f"Unknown tool: {name}")


def _collect_server_tool_blocks(content, events: list[ToolEvent], sources: list[dict]) -> None:
    """Record web searches (server tool) that ran inside a response."""
    for block in content:
        if block.type == "server_tool_use" and block.name == "web_search":
            events.append(ToolEvent("Web search", "web_search", dict(block.input or {})))
        elif block.type == "web_search_tool_result":
            # Success: a list of results. Error: a single object with error_code.
            if isinstance(block.content, list):
                results = [{"title": r.title, "url": r.url} for r in block.content if r.type == "web_search_result"]
                sources.extend(r for r in results if r not in sources)
                if events and events[-1].name == "web_search" and events[-1].output is None:
                    events[-1].output = results
            else:
                code = getattr(block.content, "error_code", "unknown_error")
                if events and events[-1].name == "web_search":
                    events[-1].output, events[-1].is_error = f"Search failed: {code}", True


def run_turn(
    client: anthropic.Anthropic,
    messages: list[dict],
    *,
    kb: ITKnowledgeBase | None,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    employee_name: str = "Employee",
    on_step: Callable[[str], None] | None = None,
) -> TurnResult:
    """Run one user turn: call Claude, execute requested tools, loop until done.

    `messages` must end with the new user message. It is updated in place with
    the assistant and tool-result turns, so pass the same list on the next turn.
    """
    notify = on_step or (lambda _msg: None)

    try:
        mcp_tools = list_mcp_tools()
    except Exception:
        mcp_tools = []  # server offline: Claude simply won't see the ticket tools
    mcp_tool_names = {t["name"] for t in mcp_tools}

    tools = [*LOCAL_TOOL_SCHEMAS, *mcp_tools, WEB_SEARCH_TOOL]
    system = f"{SYSTEM_PROMPT}\n\nThe employee you are chatting with is: {employee_name}."
    if not mcp_tools:
        system += "\nThe ticketing system is offline right now: if asked for tickets, say so and suggest trying again later."

    request: dict[str, Any] = {
        "model": model,
        "max_tokens": 16000,
        "system": system,
        "tools": tools,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort},
        "cache_control": {"type": "ephemeral"},  # caches the system prompt + tools + history
    }
    if model in FALLBACK_MODELS:
        request["betas"] = [FALLBACK_BETA]
        request["fallbacks"] = "default"

    events: list[ToolEvent] = []
    sources: list[dict] = []
    response = None

    for _ in range(MAX_LOOP_STEPS):
        notify("Thinking...")
        response = client.beta.messages.create(messages=messages, **request)
        messages.append({"role": "assistant", "content": response.content})
        _collect_server_tool_blocks(response.content, events, sources)

        if response.stop_reason == "pause_turn":  # long server-tool turn: send it back to continue
            continue
        if response.stop_reason != "tool_use":
            break

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            notify(f"Running tool: {block.name}")
            try:
                output, event = _run_local_or_mcp_tool(block, kb, mcp_tool_names)
                events.append(event)
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": output, "is_error": event.is_error}
                )
            except Exception as e:
                events.append(ToolEvent("Error", block.name, dict(block.input or {}), str(e), True))
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": f"Error: {e}", "is_error": True}
                )
        # All results for this step go back in ONE user message.
        messages.append({"role": "user", "content": tool_results})

    answer = "\n".join(b.text for b in response.content if b.type == "text").strip()
    if response.stop_reason == "refusal":
        answer = "Sorry, I can't help with that request. Please contact the IT team directly."
    elif response.stop_reason == "max_tokens":
        answer += "\n\n_(The answer was cut off because it hit the length limit.)_"
    elif not answer:
        answer = "I wasn't able to finish that request. Please try rephrasing it."

    return TurnResult(answer, events, sources, response.stop_reason, response.model)


def friendly_api_error(e: Exception) -> str:
    """Turn an Anthropic SDK exception into a short message for the UI."""
    if isinstance(e, anthropic.AuthenticationError) or "Could not resolve authentication" in str(e):
        return "Invalid or missing Anthropic API key. Set ANTHROPIC_API_KEY in the .env file."
    if isinstance(e, anthropic.PermissionDeniedError):
        return "Your API key does not have access to this model or feature."
    if isinstance(e, anthropic.NotFoundError):
        return "Model not found. Pick another model in the sidebar."
    if isinstance(e, anthropic.RateLimitError):
        return "Rate limited by the API. Wait a moment and try again."
    if isinstance(e, anthropic.BadRequestError):
        return f"Bad request: {e.message}"
    if isinstance(e, anthropic.APIStatusError):
        return f"API error ({e.status_code}): {e.message}"
    if isinstance(e, anthropic.APIConnectionError):
        return "Could not reach the Anthropic API. Check your internet connection."
    return f"Unexpected error: {e}"
