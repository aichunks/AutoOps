
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
try:
    from Agents.agent_system import build_graph, DevAgentState, set_model, ALLOWED_GROQ_MODELS
except ModuleNotFoundError:
    from agent_system import build_graph, DevAgentState, set_model, ALLOWED_GROQ_MODELS
import re
try:
    from Agents.chat_db import init_db, new_chat_id, ensure_chat, save_message
except ModuleNotFoundError:
    from chat_db import init_db, new_chat_id, ensure_chat, save_message

# ----------------------------
# Global Styles & Sticky Footer Spacer
# ----------------------------
st.markdown(
    """
    <style>
        /* Position chat input closer to the bottom */
        [data-testid="stChatInput"] { bottom: 20px !important; }

        /* Ensure page content doesn't hide behind footer and keep a gap above input */
        div[data-testid="stAppViewContainer"] { padding-bottom: 120px; }

        /* Sticky footer styles */
        .app-footer {
            position: fixed;
            left: 0; right: 0; bottom: 0;
            padding: 10px 16px;
            background: transparent;
            text-align: center;
            font-size: 13px;
            color: #6b7280;
            z-index: 9990;
        }
        .app-footer strong { color: #374151; }

        /* Reset chat input height back to default when empty
           This ensures that after submitting a long message (which expands the textarea),
           it collapses to the compact size when cleared/empty on rerun. */
        [data-testid="stChatInput"] textarea:placeholder-shown {
            height: 44px !important;
            min-height: 44px !important;
        }

        /* Ensure visible gap between last chat message and input box */
        .chat-bottom-spacer { height: 160px; }
        @media (max-width: 768px) {
            .chat-bottom-spacer { height: 200px; }
        }

        /* Make sidebar span full viewport height and stay pinned */
        [data-testid="stSidebar"] {
            min-height: 100vh;
        }
        [data-testid="stSidebar"] > div {
            height: 100vh;
            position: sticky;
            top: 0;
            overflow-y: auto;
        }

        /* Slightly widen conversation area compared to default */
        div[data-testid="stAppViewContainer"] .main .block-container {
            max-width: 1500px !important;
            padding-left: 24px !important;
            padding-right: 24px !important;
        }
        /* Fallback selector for newer Streamlit versions */
        section.main > div.block-container {
            max-width: 1500px !important;
            padding-left: 24px !important;
            padding-right: 24px !important;
        }

        /* Ensure chat messages can span full container width */
        [data-testid="stChatMessage"] {
            max-width: none !important;
            width: 100% !important;
        }

        /* Do NOT expand the input box width; keep it close to previous size and center it */
        [data-testid="stChatInput"] {
            width: 760px !important;
            max-width: 100% !important;
            left: 50% !important;
            transform: translateX(-50%);
        }
        @media (max-width: 820px) {
            [data-testid="stChatInput"] {
                width: calc(100% - 32px) !important;
                left: 16px !important;
                right: 16px !important;
                transform: none !important;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# App layout: centered; we'll slightly widen the main content via CSS but not the input box
st.set_page_config(page_title="Agentic Dev System - Coding, Research & Proposals", page_icon="🤖", layout="centered")


# ----------------------------
# Initialize LangGraph and State
# ----------------------------
graph = build_graph()

if "messages" not in st.session_state:
    st.session_state.messages = []  # Chat history
if "output" not in st.session_state:
    st.session_state.output = ""
if "next_agent" not in st.session_state:
    st.session_state.next_agent = ""
if "awaiting_confirmation_for" not in st.session_state:
    st.session_state.awaiting_confirmation_for = ""
if "recommended_route" not in st.session_state:
    st.session_state.recommended_route = ""
if "task" not in st.session_state:
    st.session_state.task = ""
if "research_iteration" not in st.session_state:
    st.session_state.research_iteration = 0
if "research_seen_urls" not in st.session_state:
    st.session_state.research_seen_urls = []
if "chat_id" not in st.session_state:
    # Initialize DB and a fresh chat id for this conversation
    init_db()
    st.session_state.chat_id = new_chat_id()
    ensure_chat(st.session_state.chat_id)

# ----------------------------
# Title
# ----------------------------
st.title("🤖 Agentic Dev System - Coding, Research & Proposals")

# Model selector (restricted to approved Groq models)
with st.sidebar:
    st.markdown("**Model**")
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = ALLOWED_GROQ_MODELS[0]
    selected_model = st.selectbox(
        "Choose Groq model",
        ALLOWED_GROQ_MODELS,
        index=ALLOWED_GROQ_MODELS.index(st.session_state.get("selected_model", ALLOWED_GROQ_MODELS[0])),
    )
    if selected_model != st.session_state.get("selected_model"):
        st.session_state.selected_model = selected_model
        set_model(selected_model)
        st.success(f"Model set to: {selected_model}")

    st.divider()
    if st.button("🆕 New Chat", use_container_width=True):
        # Clear all session state variables to start fresh
        st.session_state.messages = []
        st.session_state.output = ""
        st.session_state.next_agent = ""
        st.session_state.awaiting_confirmation_for = ""
        st.session_state.recommended_route = ""
        st.session_state.task = ""
        st.session_state.research_iteration = 0
        st.session_state.research_seen_urls = []
        # Start a new conversation id and ensure it exists in DB
        st.session_state.chat_id = new_chat_id()
        ensure_chat(st.session_state.chat_id)
        st.rerun()

# Add description of capabilities
st.markdown("""
**This AI-powered system can help you with:**
- **💻 Coding & Development** - Programming tasks, code review, debugging
- **🔍 Research & Analysis** - Technical research, finding solutions, gathering information  
- **📝 Proposal Building** - Creating professional job proposals based on descriptions
""")

# Add usage instructions
with st.expander("ℹ️ How to use this system", expanded=False):
    st.markdown("""
    **Getting Started:**
    1. **Describe your task** - Tell us what you need help with
    2. **Follow the AI's guidance** - The system will route you to the best agent
    3. **Respond to prompts** - Use: `yes`/`no`, `coding`, `research`, `proposal`, or `end`
    
    **Examples:**
    - "I need help debugging a Python script" → Coding Engineer
    - "Research the latest AI frameworks" → Research Engineer  
    - "Create a proposal for this job description: [paste job]" → Proposal Builder
    """)

# ----------------------------
# New Chat Button (moved to sidebar)
# ----------------------------



# ----------------------------
# Chat Message Display
# ----------------------------

def _render_text_with_think(text: str) -> None:
    """Render text that may contain <think>...</think> blocks using an expander."""
    if not text:
        return
    pattern = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
    pos = 0
    for match in pattern.finditer(text):
        before = text[pos:match.start()]
        if before.strip():
            st.markdown(before)
        think_content = match.group(1).strip()
        with st.expander("Show thinking", expanded=False):
            st.markdown(think_content)
        pos = match.end()
    tail = text[pos:]
    if tail.strip():
        st.markdown(tail)


def _render_message_content(content: str) -> None:
    """Render message content supporting code fences and <think> blocks."""
    if "```" not in content:
        _render_text_with_think(content)
        return
    parts = content.split("```")
    for i, part in enumerate(parts):
        if i % 2 == 0:
            if part.strip():
                _render_text_with_think(part)
        else:
            lang, *code = part.split("\n", 1)
            code_block = code[0] if code else ""
            st.code(code_block, language=(lang or "").strip() or "text")


for msg in st.session_state.messages:
    with st.chat_message("user" if isinstance(msg, HumanMessage) else "assistant"):
        _render_message_content(msg.content)

# Spacer to prevent overlap of fixed input with chat content when scrolling
st.markdown('<div class="chat-bottom-spacer"></div>', unsafe_allow_html=True)

"""
Attachments support: users can upload multiple files of various types. We pass them to the agents as bytes.
Supported: .pdf, .docx, .txt/.md, .json, .csv/.xlsx, images, audio (kept as metadata unless parsers added server-side).
"""
with st.expander("📎 Attach files (optional)", expanded=False):
    uploaded_files = st.file_uploader(
        "Upload any supporting documents (PDF, DOCX, TXT, CSV/XLSX, JSON, images, audio)",
        type=[
            "pdf", "docx", "txt", "md", "json", "csv", "xlsx", "xls",
            "png", "jpg", "jpeg", "webp", "gif", "svg",
            "mp3", "wav", "m4a", "ogg"
        ],
        accept_multiple_files=True,
    )

# ----------------------------
# Prompt Input at Bottom
# ----------------------------
# Shared handler so both text input and buttons follow the exact same logic
def _process_user_input(user_text: str) -> None:
    def is_routing_response(text: str) -> bool:
        t = (text or "").strip().lower()
        return t in {
            "yes", "y", "no", "n", "coding", "code", "coder", "research", "researcher",
            "proposal", "proposals", "continue", "end", "done", "finish", "stop",
            "task_steps", "task steps", "steps", "timeline", "time line", "schedule",
            "related_work", "related work", "github", "repos", "all"
        } or t.startswith("continue:") or t.startswith("continue ")

    awaiting = st.session_state.awaiting_confirmation_for
    if awaiting and is_routing_response(user_text):
        st.session_state.messages = (st.session_state.messages or []) + [HumanMessage(content=user_text)]
        save_message(st.session_state.chat_id, "human", user_text)
    else:
        st.session_state.messages = (st.session_state.messages or []) + [HumanMessage(content=user_text)]
        save_message(st.session_state.chat_id, "human", user_text)
        t = (user_text or "").strip().lower()
        if not (t == "continue" or t.startswith("continue:") or t.startswith("continue ")):
            st.session_state.task = user_text
            st.session_state.awaiting_confirmation_for = ""
            st.session_state.recommended_route = ""
            st.session_state.research_iteration = 0
            st.session_state.research_seen_urls = []

    # Build attachments payload (bytes + basic metadata)
    attachments_payload = []
    try:
        for f in (uploaded_files or []):
            try:
                data = f.getvalue()
            except Exception:
                # fallback for older streamlit
                data = f.read() if hasattr(f, "read") else b""
            attachments_payload.append({
                "name": getattr(f, "name", "attachment"),
                "mime": getattr(f, "type", ""),
                "data": data,
            })
    except Exception:
        attachments_payload = []

    state = DevAgentState(
        messages=st.session_state.messages,
        task=st.session_state.task,
        next_agent=st.session_state.next_agent,
        output=st.session_state.output,
        awaiting_confirmation_for=st.session_state.awaiting_confirmation_for,
        recommended_route=st.session_state.recommended_route,
        research_iteration=st.session_state.research_iteration,
        research_seen_urls=st.session_state.research_seen_urls,
        last_agent=st.session_state.get("last_agent", ""),
        attachments=attachments_payload,
    )

    before_len = len(st.session_state.messages)
    result_state = graph.invoke(state)

    st.session_state.messages = result_state["messages"]
    st.session_state.output = result_state.get("output", "")
    st.session_state.next_agent = result_state.get("next_agent", "")
    st.session_state.awaiting_confirmation_for = result_state.get("awaiting_confirmation_for", "")
    st.session_state.recommended_route = result_state.get("recommended_route", "")
    st.session_state.task = result_state.get("task", st.session_state.task)
    st.session_state.research_iteration = result_state.get("research_iteration", st.session_state.get("research_iteration", 0))
    st.session_state.research_seen_urls = result_state.get("research_seen_urls", st.session_state.get("research_seen_urls", []))
    st.session_state.last_agent = result_state.get("last_agent", st.session_state.get("last_agent", ""))

    try:
        for m in (st.session_state.messages or [])[before_len:]:
            if isinstance(m, AIMessage):
                save_message(st.session_state.chat_id, "ai", m.content)
    except Exception:
        pass

    st.rerun()

# Context-aware quick action buttons
def _render_quick_actions() -> None:
    awaiting = st.session_state.get("awaiting_confirmation_for", "")

    def btn_row(labels):
        cols = st.columns(len(labels))
        for i, (label, value) in enumerate(labels):
            if cols[i].button(label, use_container_width=True):
                _process_user_input(value)

    with st.container():
        if awaiting in {"manager_routing", "manager_choice"}:
            st.markdown("**Quick actions:**")
            btn_row([
                ("✅ Yes", "yes"), ("❌ No", "no"), ("💻 Coding", "coding"),
                ("🔍 Research", "research"), ("📝 Proposal", "proposal"), ("⏭ Continue", "continue"), ("🛑 End", "end")
            ])
        elif awaiting == "researcher_subagent":
            st.markdown("**Choose a research sub-agent:**")
            btn_row([
                ("📋 Task Steps", "task_steps"), ("🗓 Timeline", "timeline"), ("📚 Related Work", "related_work"), ("🔁 All", "all")
            ])
        elif awaiting == "post_research":
            st.markdown("**Next step after research:**")
            btn_row([
                ("💻 Coding", "coding"), ("🔍 Research", "research"), ("📝 Proposal", "proposal"), ("⏭ Continue", "continue"), ("🛑 End", "end")
            ])
        else:
            # Global helpful actions always available
            st.markdown("**Quick actions:**")
            btn_row([
                ("💻 Coding", "coding"), ("🔍 Research", "research"), ("📝 Proposal", "proposal"), ("🛑 End", "end")
            ])

_render_quick_actions()
if prompt := st.chat_input("Describe your task, job description, or reply with coding/research/proposal..."):
    _process_user_input(prompt)

# ----------------------------
# Sticky Footer (always visible at bottom)
# ----------------------------
st.markdown(
    """
    <div class="app-footer">© 2025 • Built with ❤️ for researchers</div>
    """,
    unsafe_allow_html=True,
)