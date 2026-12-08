# DeskMate: AI-Powered IT Helpdesk Assistant (RAG + MCP + Tool Calling)

**DeskMate** is a Streamlit chatbot where employees ask IT questions. Claude decides, per question, whether to:

| Capability | How it works | Tool name |
|---|---|---|
| **RAG** | `data/it_sector.txt` is split into one chunk per FAQ topic, embedded with **Voyage AI** (`voyage-4-lite`) and stored in a **Qdrant** vector database (in-memory). | `search_it_knowledge_base` |
| **Web search** | Anthropic's server-side web search tool. It runs on Anthropic's side, and the sources are shown in the UI. | `web_search` |
| **Date/time** | Local Python function (client-side tool). | `get_current_datetime` |
| **MCP** | `mcp_server.py` is the **IT Helpdesk MCP Server** (streamable HTTP). Tickets are stored in an in-memory Python dict seeded from `data/mcp_tool_data.json` (IT-101, IT-102, IT-103). | `create_support_ticket`, `check_ticket_status` |

```
streamlit.py  ──►  app_implementation.py  ──►  Claude API (tools: RAG, datetime, web_search, MCP tools)
                         │   ├─ Voyage AI embeddings → Qdrant (RAG)
                         │   └─ MCP client ──HTTP──►  mcp_server.py  (tickets dict)
```

## Files

- `streamlit.py`: chat UI with a sidebar (your name, model, effort, system status, sample prompts), ticket cards, web sources and a "Tools used" panel.
- `app_implementation.py`: RAG knowledge base, tool definitions, MCP client and the Claude tool-calling loop.
- `mcp_server.py`: IT Helpdesk MCP Server.
- `data/`: the IT FAQ document and the seed tickets.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # then put your keys in .env
```

`.env` needs:

- `ANTHROPIC_API_KEY`: from https://platform.claude.com (or run `ant auth login` instead of setting a key)
- `VOYAGE_API_KEY`: from https://dash.voyageai.com

## Run

Open two terminals in this folder:

```bash
# Terminal 1: MCP server (keep it running; restarting it resets tickets to the seed data)
python mcp_server.py

# Terminal 2: chatbot
streamlit run streamlit.py
```

> Use `streamlit run streamlit.py`, not `python -m streamlit run ...`. Because this file is named `streamlit.py`, `python -m streamlit` from inside this folder would import the file instead of the Streamlit package.

## Sample prompts

| Category | Prompt | Expected behaviour |
|---|---|---|
| RAG | How do I fix network connectivity issues? | `search_it_knowledge_base` |
| RAG | My computer is running slow. What should I do? | `search_it_knowledge_base` |
| RAG | How do I configure my email? | `search_it_knowledge_base` |
| RAG | How can I protect my laptop from malware? | `search_it_knowledge_base` |
| Web search | Search for the latest Windows 11 Wi-Fi troubleshooting steps. | `web_search` |
| Web search | Find solutions for Outlook not syncing emails. | `web_search` |
| MCP | Create a ticket for my laptop running slowly. | `create_support_ticket` → new ticket IT-104 |
| MCP | Check the status of ticket IT-101. | `check_ticket_status` |
| Tool calling | What is the current date and time? | `get_current_datetime` |

All of them are also buttons in the sidebar.

## Notes

- Default model: Claude Opus 5.5 with adaptive thinking. You can switch to Sonnet 5.5 or Haiku 5.5, and change the effort level, in the sidebar.
- For Opus/Sonnet 5.5, server-side refusal fallbacks (`fallbacks: "default"`) are enabled, so a request declined by a safety classifier is retried on a fallback model.
- Prompt caching is on, so the system prompt, tools and history are cached between turns.
- If the MCP server is offline, the chat still works and Claude says the ticketing system is unavailable.
