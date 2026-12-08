"""Streamlit chat UI for DeskMate, the AI-powered IT Helpdesk Assistant.

Run (with mcp_server.py already running in another terminal):
    streamlit run streamlit.py
"""

from __future__ import annotations

import anthropic
import streamlit as st

from app_implementation import (
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    EFFORT_LEVELS,
    MCP_SERVER_URL,
    MODELS,
    ITKnowledgeBase,
    TurnResult,
    friendly_api_error,
    mcp_server_online,
    run_turn,
)

SAMPLE_PROMPTS = {
    "RAG": [
        "How do I fix network connectivity issues?",
        "My computer is running slow. What should I do?",
        "How do I configure my email?",
        "How can I protect my laptop from malware?",
    ],
    "Web search": [
        "Search for the latest Windows 11 Wi-Fi troubleshooting steps.",
        "Find solutions for Outlook not syncing emails.",
    ],
    "MCP": [
        "Create a ticket for my laptop running slowly.",
        "Check the status of ticket IT-101.",
    ],
    "Tool calling": ["What is the current date and time?"],
}

KIND_ICONS = {"RAG": "📚", "MCP": "🎫", "Tool": "🕒", "Web search": "🌐", "Error": "⚠️"}
STATUS_COLORS = {"Open": "blue", "In Progress": "orange", "Resolved": "green", "Closed": "gray"}

st.set_page_config(page_title="DeskMate | AI IT Helpdesk", page_icon="🛠️", layout="wide")


# ------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Building the IT knowledge base (Voyage AI embeddings → Qdrant)...")
def load_knowledge_base() -> ITKnowledgeBase:
    return ITKnowledgeBase()


@st.cache_resource
def get_client() -> anthropic.Anthropic:
    return anthropic.Anthropic()


@st.cache_data(ttl=10, show_spinner=False)
def check_mcp() -> bool:
    return mcp_server_online()


# ----------------------------------------------------------------- state
if "api_messages" not in st.session_state:
    st.session_state.api_messages = []  # full history sent to Claude (incl. tool blocks)
if "chat" not in st.session_state:
    st.session_state.chat = []  # what the UI shows: {role, text, result}
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def reset_chat():
    st.session_state.api_messages = []
    st.session_state.chat = []


# --------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    employee_name = st.text_input("Your name", value="Employee", help="Used when creating support tickets.")
    model_label = st.selectbox(
        "Claude model",
        list(MODELS),
        index=list(MODELS.values()).index(DEFAULT_MODEL),
    )
    effort = st.select_slider("Effort", options=EFFORT_LEVELS, value=DEFAULT_EFFORT)

    st.divider()
    st.subheader("System status")
    kb = None
    try:
        kb = load_knowledge_base()
        st.success(f"Knowledge base: {len(kb)} FAQ topics loaded", icon="📚")
    except Exception as e:
        st.error(f"Knowledge base unavailable: {e}\n\nSet VOYAGE_API_KEY in .env.", icon="📚")

    if check_mcp():
        st.success("IT Helpdesk MCP Server: online", icon="🎫")
    else:
        st.warning(f"MCP server offline. Run `python mcp_server.py` ({MCP_SERVER_URL}).", icon="🎫")

    st.divider()
    st.subheader("Try a sample prompt")
    for category, prompts in SAMPLE_PROMPTS.items():
        with st.expander(category):
            for p in prompts:
                if st.button(p, key=f"sample-{p}", use_container_width=True):
                    st.session_state.pending_prompt = p

    st.divider()
    st.button("🗑️ Clear conversation", on_click=reset_chat, use_container_width=True)


# ------------------------------------------------------------- rendering
def render_ticket(ticket: dict):
    status = ticket.get("status", "")
    color = STATUS_COLORS.get(status, "gray")
    with st.container(border=True):
        cols = st.columns([1.2, 2, 1, 1])
        cols[0].markdown(f"**🎫 {ticket.get('ticket_id', '?')}**")
        cols[1].markdown(f"**{ticket.get('issue', '')}**")
        cols[2].markdown(f"Priority: **{ticket.get('priority', '')}**")
        cols[3].markdown(f"Status: :{color}[**{status}**]")
        details = f"👤 {ticket.get('employee', '')} · {ticket.get('description', '')}"
        if ticket.get("created_at"):
            details += f" · 🕒 {ticket['created_at']}"
        st.caption(details)


def render_result(result: TurnResult):
    # Ticket cards for any MCP call that returned a ticket
    for ev in result.events:
        if ev.kind == "MCP" and isinstance(ev.output, dict) and "ticket" in ev.output:
            render_ticket(ev.output["ticket"])

    if result.sources:
        with st.expander(f"🌐 Web sources ({len(result.sources)})"):
            for s in result.sources:
                st.markdown(f"- [{s['title'] or s['url']}]({s['url']})")

    if result.events:
        with st.expander(f"🔧 Tools used ({len(result.events)})"):
            for ev in result.events:
                icon = KIND_ICONS.get(ev.kind, "🔧")
                st.markdown(f"{icon} **{ev.kind}** · `{ev.name}`" + (" — :red[error]" if ev.is_error else ""))
                st.caption(f"Input: {ev.input}")
                if ev.kind == "RAG" and isinstance(ev.output, list):
                    for hit in ev.output:
                        st.markdown(f"- *{hit['title']}* (similarity {hit['score']})")
                elif ev.output is not None and ev.kind != "Web search":
                    st.json(ev.output) if isinstance(ev.output, (dict, list)) else st.code(str(ev.output))
    st.caption(f"Answered by {result.model}")


# ------------------------------------------------------------------ main
st.title("🛠️ DeskMate")
st.subheader("Your AI-powered IT Helpdesk Assistant")
st.caption("Ask IT questions, search the web for fixes, and create or check support tickets.")

if not st.session_state.chat:
    with st.chat_message("assistant"):
        st.markdown(
            f"Hi {employee_name}, I'm **DeskMate**, your IT helpdesk assistant. I can help with network, email, performance, security, VPN, "
            "printer and device issues, search the web for the latest fixes, and create or check "
            "support tickets. What can I help you with?"
        )

for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        if msg.get("result"):
            render_result(msg["result"])

typed = st.chat_input("Describe your IT issue...")
prompt = typed or st.session_state.pending_prompt
st.session_state.pending_prompt = None

if prompt:
    st.session_state.chat.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # Work on a copy so a failed turn doesn't leave a half-finished history behind.
        messages = list(st.session_state.api_messages) + [{"role": "user", "content": prompt}]
        try:
            with st.status("Working on it...", expanded=False) as status:
                result = run_turn(
                    get_client(),
                    messages,
                    kb=kb,
                    model=MODELS[model_label],
                    effort=effort,
                    employee_name=employee_name.strip() or "Employee",
                    on_step=lambda m: status.update(label=m),
                )
                status.update(label="Done", state="complete")
        except Exception as e:
            st.error(friendly_api_error(e))
            st.session_state.chat.pop()  # drop the unanswered user message
        else:
            st.session_state.api_messages = messages
            st.markdown(result.answer)
            render_result(result)
            st.session_state.chat.append({"role": "assistant", "text": result.answer, "result": result})
