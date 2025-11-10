# agentic_system.py

import os
import json
from datetime import datetime
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
# Prefer the new Tavily tool; fallback to deprecated one if not installed
try:
    from langchain_tavily import TavilySearch as TavilySearchTool
except ImportError:  # fallback for environments without langchain-tavily
    from langchain_community.tools.tavily_search import TavilySearchResults as TavilySearchTool

from dotenv import load_dotenv

load_dotenv()

tavily_tool = TavilySearchTool()

from langgraph.graph import StateGraph, END

os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

os.environ["LANGSMITH_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGSMITH_TRACING"]="true"
os.environ["LANGSMITH_PROJECT"]="TestProject"

# ----------------------------------------
# Initialize LLM (with runtime-switchable model)
# ----------------------------------------

ALLOWED_GROQ_MODELS = [
    "qwen/qwen3-32b",
    "deepseek-r1-distill-llama-70b",
    "llama-3.1-8b-instant",
]

# Default model
llm = ChatGroq(
    model_name=os.getenv("GROQ_MODEL", "qwen/qwen3-32b"),
    groq_api_key=os.getenv("GROQ_API_KEY")
)

def set_model(model_name: str) -> None:
    """Update the global LLM to use a different Groq model at runtime."""
    global llm
    selected = model_name.strip()
    if selected not in ALLOWED_GROQ_MODELS:
        # Fallback to default if invalid
        selected = "qwen/qwen3-32b"
    llm = ChatGroq(
        model_name=selected,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )

def load_prompt_components():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_path = os.path.join(script_dir, "prompts", "coding_engineer", "coding_engineer_prompts.txt")
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()
    
def load_research_prompt():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_path = os.path.join(script_dir, "prompts", "research_engineer", "research_engineer_prompts.txt")
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()

def load_task_steps_prompt():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_path = os.path.join(script_dir, "prompts", "research_engineer", "task_steps_prompts.txt")
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()

def load_timeline_prompt():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_path = os.path.join(script_dir, "prompts", "research_engineer", "timeline_prompts.txt")
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()

def load_related_work_prompt():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_path = os.path.join(script_dir, "prompts", "research_engineer", "related_work_prompts.txt")
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()

def load_proposal_builder_prompt():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_path = os.path.join(script_dir, "prompts", "proposal_builder", "proposal_builder_system_prompt.txt")
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()

# ----------------------------------------
# Helpers
# ----------------------------------------

def get_effective_task_description(state: "DevAgentState") -> str:
    """Return the appropriate task description for research sub-agents.

    Scan recent human messages backwards and return the first one that is not a
    routing/meta command (e.g., 'task_steps', 'timeline', 'related_work', 'all',
    'research', 'coding', 'proposal', 'continue', 'yes', 'no', 'show thinking').
    Fallback to state.task.
    """
    control_keywords = {
        "task_steps", "task steps", "steps",
        "timeline", "time line", "schedule",
        "related_work", "related work", "github", "repos",
        "all", "research", "researcher", "coding", "coder",
        "proposal", "proposal builder", "end", "done", "finish", "stop",
        "yes", "y", "no", "n", "continue", "show thinking"
    }

    for msg in reversed(state.messages or []):
        if isinstance(msg, HumanMessage):
            raw = (msg.content or "").strip()
            lowered = raw.lower()
            if not lowered:
                continue
            # Treat prefixes like 'continue:' as control as well
            if (
                lowered in control_keywords
                or lowered.startswith("continue:")
                or lowered.startswith("continue ")
                or lowered.startswith("show thinking")
            ):
                continue
            # Heuristic: skip extremely short tokens (likely commands)
            if len(lowered) < 5 and " " not in lowered:
                continue
            return raw
    return state.task

# Attachment Tools for Agentic Architecture
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import base64

# Tool schemas for attachment processing
class AttachmentData(BaseModel):
    name: str = Field(description="Name of the attachment file")
    mime_type: str = Field(description="MIME type of the attachment")
    data: str = Field(description="Base64 encoded file data")
    size_bytes: Optional[int] = Field(default=None, description="Size of the file in bytes")

class AttachmentExtractionResult(BaseModel):
    filename: str = Field(description="Name of the processed file")
    extracted_text: str = Field(description="Text content extracted from the file")
    success: bool = Field(description="Whether extraction was successful")
    error_message: Optional[str] = Field(default=None, description="Error message if extraction failed")

# Helper functions for attachment processing
def _safe_decode_bytes(data: bytes) -> str:
    """Safely decode bytes to string with error handling."""
    try:
        return data.decode("utf-8", errors="replace")
    except Exception:
        return ""

def _extract_text_from_pdf_bytes(data: bytes) -> str:
    """Extract text from PDF bytes."""
    try:
        from pypdf import PdfReader
        import io
        reader = PdfReader(io.BytesIO(data))
        texts = []
        for page in reader.pages[:20]:  # limit to first 20 pages
            try:
                texts.append(page.extract_text() or "")
            except Exception:
                continue
        return "\n".join([t for t in texts if t]).strip()
    except Exception:
        return ""

def _extract_text_from_docx_bytes(data: bytes) -> str:
    """Extract text from DOCX bytes."""
    try:
        import io
        from docx import Document
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs if p.text).strip()
    except Exception:
        return ""

def _extract_text_from_xlsx_bytes(data: bytes, filename: str) -> str:
    """Extract text from XLSX bytes."""
    try:
        import io
        import pandas as pd
        buffer = io.BytesIO(data)
        try:
            df = pd.read_excel(buffer, sheet_name=0, nrows=20)
        except Exception:
            return ""
        preview = df.head(10).to_csv(index=False)
        return f"Preview of {filename} (first 10 rows):\n" + preview
    except Exception:
        return ""

def _extract_text_from_csv_bytes(data: bytes, filename: str) -> str:
    """Extract text from CSV bytes."""
    try:
        import io
        import pandas as pd
        df = pd.read_csv(io.BytesIO(data), nrows=200)
        preview = df.head(20).to_csv(index=False)
        return f"Preview of {filename} (first 20 rows):\n" + preview
    except Exception:
        return _safe_decode_bytes(data)[:5000]

def _extract_text_from_json_bytes(data: bytes) -> str:
    """Extract text from JSON bytes."""
    try:
        obj = json.loads(_safe_decode_bytes(data))
        return json.dumps(obj, indent=2)[:20000]
    except Exception:
        return _safe_decode_bytes(data)[:5000]

# LangChain Tools for Attachment Processing
@tool
def extract_text_from_attachment(attachment_data: AttachmentData) -> AttachmentExtractionResult:
    """
    Extract text content from various file attachments including PDF, DOCX, XLSX, CSV, JSON, and text files.
    
    Args:
        attachment_data: AttachmentData object containing filename, MIME type, and base64 encoded data
        
    Returns:
        AttachmentExtractionResult with extracted text and success status
    """
    try:
        # Decode base64 data
        data_bytes = base64.b64decode(attachment_data.data)
        
        # Get file extension
        _, ext = os.path.splitext(attachment_data.name.lower())
        
        # Route by extension and MIME type
        extracted_text = ""
        
        if ext == ".pdf" or "pdf" in attachment_data.mime_type.lower():
            extracted_text = _extract_text_from_pdf_bytes(data_bytes)
        elif ext in {".docx"} or "word" in attachment_data.mime_type.lower():
            extracted_text = _extract_text_from_docx_bytes(data_bytes)
        elif ext in {".xlsx", ".xls"} or "excel" in attachment_data.mime_type.lower():
            extracted_text = _extract_text_from_xlsx_bytes(data_bytes, attachment_data.name)
        elif ext in {".csv"} or "csv" in attachment_data.mime_type.lower():
            extracted_text = _extract_text_from_csv_bytes(data_bytes, attachment_data.name)
        elif ext in {".json"} or "json" in attachment_data.mime_type.lower():
            extracted_text = _extract_text_from_json_bytes(data_bytes)
        elif ext in {".txt", ".md", ".py", ".js", ".ts", ".java", ".go", ".rs", ".yaml", ".yml"}:
            extracted_text = _safe_decode_bytes(data_bytes)[:20000]
        else:
            # Try to decode as text for unknown types
            extracted_text = _safe_decode_bytes(data_bytes)[:5000]
        
        return AttachmentExtractionResult(
            filename=attachment_data.name,
            extracted_text=extracted_text,
            success=bool(extracted_text.strip()),
            error_message=None if extracted_text.strip() else "No text content found or extraction failed"
        )
        
    except Exception as e:
        return AttachmentExtractionResult(
            filename=attachment_data.name,
            extracted_text="",
            success=False,
            error_message=f"Extraction failed: {str(e)}"
        )

@tool
def process_multiple_attachments(attachments: List[AttachmentData]) -> List[AttachmentExtractionResult]:
    """
    Process multiple file attachments and extract text content from each.
    
    Args:
        attachments: List of AttachmentData objects to process
        
    Returns:
        List of AttachmentExtractionResult objects with extracted text and success status
    """
    results = []
    for attachment in attachments:
        # Convert AttachmentData to dictionary for tool invocation
        attachment_dict = {
            "name": attachment.name,
            "mime_type": attachment.mime_type,
            "data": attachment.data,
            "size_bytes": attachment.size_bytes
        }
        result = extract_text_from_attachment.invoke({"attachment_data": attachment_dict})
        results.append(result)
    return results

@tool
def build_attachment_context_from_results(extraction_results: List[AttachmentExtractionResult]) -> str:
    """
    Build a formatted context string from attachment extraction results.
    
    Args:
        extraction_results: List of AttachmentExtractionResult objects
        
    Returns:
        Formatted string containing all attachment information and extracted text
    """
    if not extraction_results:
        return ""
    
    parts = []
    for idx, result in enumerate(extraction_results, start=1):
        header = f"Attachment {idx}: {result.filename}"
        if result.success:
            truncated_text = result.extracted_text[:20000]
            parts.append(f"{header}\n---\n{truncated_text}\n")
        else:
            parts.append(f"{header}\n(Note: {result.error_message})\n")
    
    return "\n\n".join(parts).strip()

# Helper: run attachment tools via LLM tool-calls so LangSmith groups traces
def run_attachment_tools_via_llm(attachments_legacy: List[Dict[str, Any]], base_messages: List[HumanMessage | SystemMessage], agent_name: str = "agent") -> tuple[list, str]:
    """Bind attachment tools and execute them via LLM tool-calls.

    Returns a tuple of (messages_with_tool_interactions, attachment_context_str).
    """
    if not attachments_legacy:
        return base_messages, ""

    # Convert to tool schema (base64-encoded)
    tool_attachments = convert_legacy_attachments_to_tool_format(attachments_legacy)

    # Prepare guidance so the model calls tools with correct args
    guidance = (
        "You have files attached. First, call the process_multiple_attachments tool with the exact JSON provided in 'attachments_tool_input'. "
        "Then call build_attachment_context_from_results with its 'extraction_results'. After tools finish, continue the main task using the built context."
    )

    attachments_payload = {
        "attachments": [
            {
                "name": a.name,
                "mime_type": a.mime_type,
                "data": a.data,
                "size_bytes": a.size_bytes,
            }
            for a in tool_attachments
        ]
    }

    tool_intro = SystemMessage(content=(
        guidance + "\nattachments_tool_input:" + json.dumps(attachments_payload)[:50000]
    ))

    history = [*base_messages, tool_intro]

    llm_with_tools = (
        llm.with_config({
            "run_name": f"{agent_name}.AttachmentToolPhase",
            "tags": ["attachments", agent_name],
            "metadata": {"phase": "attachments"}
        }).bind_tools([
            process_multiple_attachments.with_config({
                "run_name": f"{agent_name}.process_multiple_attachments",
                "tags": ["attachments", agent_name]
            }),
            build_attachment_context_from_results.with_config({
                "run_name": f"{agent_name}.build_attachment_context",
                "tags": ["attachments", agent_name]
            }),
            extract_text_from_attachment.with_config({
                "run_name": f"{agent_name}.extract_text_from_attachment",
                "tags": ["attachments", agent_name]
            }),
        ])
    )

    # Execute up to 3 tool hops
    config = {"run_name": f"{agent_name}.AttachmentToolPhase.invoke", "tags": ["attachments", agent_name]}
    ai = llm_with_tools.invoke(history, config)
    hops = 0
    attachment_context = ""
    while getattr(ai, "tool_calls", None) and hops < 3:
        hops += 1
        for tc in ai.tool_calls:
            name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
            args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})
            call_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)

            try:
                if name == "process_multiple_attachments":
                    result = process_multiple_attachments.invoke(args, {"run_name": f"{agent_name}.process_multiple_attachments.invoke", "tags": ["attachments", agent_name]})
                elif name == "build_attachment_context_from_results":
                    result = build_attachment_context_from_results.invoke(args, {"run_name": f"{agent_name}.build_attachment_context.invoke", "tags": ["attachments", agent_name]})
                    # Capture context when produced
                    if isinstance(result, str):
                        attachment_context = result
                elif name == "extract_text_from_attachment":
                    result = extract_text_from_attachment.invoke(args, {"run_name": f"{agent_name}.extract_text_from_attachment.invoke", "tags": ["attachments", agent_name]})
                else:
                    result = {"error": f"unknown_tool:{name}"}
            except Exception as _:
                result = {"error": "tool_invoke_failed"}

            history = history + [
                ai,
                ToolMessage(content=(json.dumps(result) if not isinstance(result, str) else result), tool_call_id=call_id or ""),
            ]
            ai = llm_with_tools.invoke(history, config)
    # If the model never produced a context, proactively run the tools once so traces still appear
    if not attachment_context and attachments_payload.get("attachments"):
        try:
            res = process_multiple_attachments.invoke(attachments_payload, {"run_name": f"{agent_name}.process_multiple_attachments.invoke", "tags": ["attachments", agent_name]})
            ctx = build_attachment_context_from_results.invoke({"extraction_results": res}, {"run_name": f"{agent_name}.build_attachment_context.invoke", "tags": ["attachments", agent_name]})
            if isinstance(ctx, str):
                attachment_context = ctx
        except Exception:
            attachment_context = attachment_context

    return history + [ai], attachment_context

# Utility function to convert legacy attachment format to new tool format
def convert_legacy_attachments_to_tool_format(attachments: List[Dict[str, Any]]) -> List[AttachmentData]:
    """
    Convert legacy attachment format to new AttachmentData format for tool usage.
    
    Args:
        attachments: List of legacy attachment dictionaries
        
    Returns:
        List of AttachmentData objects ready for tool processing
    """
    tool_attachments = []
    for att in attachments:
        data_bytes = att.get("data") or b""
        if isinstance(data_bytes, (bytes, bytearray)):
            # Encode to base64 for tool format
            data_base64 = base64.b64encode(data_bytes).decode('utf-8')
        else:
            data_base64 = ""
        
        tool_attachments.append(AttachmentData(
            name=att.get("name") or "attachment",
            mime_type=att.get("mime") or "application/octet-stream",
            data=data_base64,
            size_bytes=len(data_bytes) if isinstance(data_bytes, (bytes, bytearray)) else 0
        ))
    return tool_attachments

# Legacy compatibility functions (for backward compatibility)
def extract_text_from_attachment_legacy(attachment: Dict[str, Any]) -> str:
    """Legacy function for backward compatibility."""
    name = (attachment.get("name") or "").lower()
    mime = (attachment.get("mime") or "").lower()
    data = attachment.get("data") or b""
    if not isinstance(data, (bytes, bytearray)):
        return ""

    # Route by extension first
    _, ext = os.path.splitext(name)
    ext = ext.lower()

    try:
        if ext == ".pdf" or "pdf" in mime:
            return _extract_text_from_pdf_bytes(bytes(data))
        if ext in {".docx"} or "word" in mime:
            return _extract_text_from_docx_bytes(bytes(data))
        if ext in {".xlsx", ".xls"} or "excel" in mime:
            return _extract_text_from_xlsx_bytes(bytes(data), name)
        if ext in {".csv"} or "csv" in mime:
            return _extract_text_from_csv_bytes(bytes(data), name)
        if ext in {".json"} or "json" in mime:
            return _extract_text_from_json_bytes(bytes(data))
        if ext in {".txt", ".md", ".py", ".js", ".ts", ".java", ".go", ".rs", ".yaml", ".yml"}:
            return _safe_decode_bytes(bytes(data))[:20000]
        return ""
    except Exception:
        return ""

def build_attachment_context(attachments: List[Dict[str, Any]]) -> str:
    """Legacy function for backward compatibility."""
    if not attachments:
        return ""
    parts: List[str] = []
    for idx, att in enumerate(attachments, start=1):
        name = att.get("name") or "attachment"
        mime = att.get("mime") or ""
        size_bytes = len(att.get("data") or b"")
        header = f"Attachment {idx}: {name} ({mime or 'unknown type'}, {size_bytes} bytes)"
        text = extract_text_from_attachment_legacy(att)
        if text:
            truncated = text[:20000]
            parts.append(f"{header}\n---\n{truncated}\n")
        else:
            parts.append(f"{header}\n(Note: no text extracted. File will be used as context metadata.)\n")
    return "\n\n".join(parts).strip()

# ----------------------------------------
# Define State Schema
# ----------------------------------------

@dataclass
class DevAgentState:
    messages: List[HumanMessage | AIMessage]
    task: str = ""
    next_agent: str = ""
    output: str = ""
    # Tracks interactive routing confirmations
    awaiting_confirmation_for: str = ""  # values: '', 'manager_routing', 'manager_choice', 'post_research', 'researcher_subagent'
    recommended_route: str = ""  # values: '', 'coder', 'researcher', 'proposal_builder'
    # Research pagination/dedup tracking
    research_iteration: int = 0
    research_seen_urls: List[str] = field(default_factory=list)
    # Remember which agent last produced output to support "continue"
    last_agent: str = ""  # values: '', 'manager', 'coder', 'researcher', 'proposal_builder'
    # Researcher sub-agent tracking
    current_researcher_subagent: str = ""  # values: '', 'task_steps', 'timeline', 'related_work'
    researcher_outputs: dict = field(default_factory=dict)  # Store outputs from each sub-agent
    # Attachments provided by the user in this turn
    attachments: List[Dict[str, Any]] = field(default_factory=list)

# ----------------------------------------
# Manager Agent (Project Supervisor)
# ----------------------------------------

def create_manager_chain():
    prompt = ChatPromptTemplate.from_messages([
        ("system", """
You're a project manager for an AI team.

You manage:
- Coding Engineer (for programming tasks)
- Research Engineer (for research tasks)
- Proposal Builder (for job proposal creation tasks)

Based on the user input below, decide which agent should handle it.
Return ONLY ONE of:
- coding
- research
- proposal
- done
        """),
        ("human", "{task}")
    ])
    return prompt | llm

def manager_agent(state: DevAgentState) -> dict:
    # Get the last human input (if any)
    last_human = next((msg for msg in reversed(state.messages) if isinstance(msg, HumanMessage)), None)
    user_text = (last_human.content if last_human else state.task or "").strip().lower()

    # Helper mappers
    def normalize_choice(text: str) -> Optional[str]:
        text = text.strip().lower()
        if text in {"yes", "y", "sure", "ok", "okay"}:
            return "yes"
        if text in {"no", "n"}:
            return "no"
        if text == "continue" or text.startswith("continue:") or text.startswith("continue "):
            return "continue"
        if "coding" in text or text == "code" or text == "coder":
            return "coding"
        if "research" in text or text == "researcher":
            return "research"
        if "proposal" in text or text == "proposals":
            return "proposal"
        if text in {"task_steps", "task steps", "steps"}:
            return "task_steps"
        if text in {"timeline", "time line", "schedule"}:
            return "timeline"
        if text in {"related_work", "related work", "github", "repos"}:
            return "related_work"
        if text == "all":
            return "all"
        if text in {"end", "done", "finish", "stop"}:
            return "end"
        return None

    def route_label_to_node(label: str) -> str:
        if label == "coding" or label == "coder":
            return "coder"
        elif label == "research" or label == "researcher":
            return "researcher"
        elif label == "proposal":
            return "proposal_builder"
        else:
            return "end"

    # Global shortcut: allow direct researcher sub-agent commands at any time
    choice_global = normalize_choice(user_text)
    if choice_global in {"task_steps", "timeline", "related_work", "all"}:
        subagent_name = choice_global.replace('_', ' ') if choice_global != "all" else "all three sub-agents"
        message = f"📌 Manager: Routing to {subagent_name}."
        return {
            "messages": state.messages + [AIMessage(content=message)],
            "next_agent": "researcher",
            "output": message,
            "awaiting_confirmation_for": "",
            "current_researcher_subagent": choice_global,
            "recommended_route": "",
        }

    # If we're awaiting a post-research decision
    if state.awaiting_confirmation_for == "post_research":
        choice = normalize_choice(user_text)
        if choice == "continue":
            next_agent = state.last_agent or "manager"
            message = (
                f"📌 Manager: Continuing with {next_agent.replace('_', ' ')} based on prior context."
                if next_agent != "manager" else
                "❓ Manager: I don't know which agent to continue with. Reply 'coding', 'research', 'proposal', or 'end'."
            )
            return {
                "messages": state.messages + [AIMessage(content=message)],
                "next_agent": next_agent if next_agent != "manager" else "end",
                "output": message,
                "awaiting_confirmation_for": "" if next_agent != "manager" else "post_research",
            }
        if choice in {"coding", "research", "proposal", "end"}:
            if choice == "research":
                message = "📌 Manager: Research selected. Which sub-agent would you like?\n\nChoose:\n- 'task_steps' - Detailed step-by-step breakdown\n- 'timeline' - Project timeline and scheduling\n- 'related_work' - GitHub repos and related research\n- 'all' - Run all three sub-agents"
                return {
                    "messages": state.messages + [AIMessage(content=message)],
                    "next_agent": "end",
                    "output": message,
                    "awaiting_confirmation_for": "researcher_subagent",
                    "recommended_route": "",
                }
            else:
                next_agent = route_label_to_node(choice)
                message = f"📌 Manager: Received your choice '{choice}'. Routing now." if next_agent != "end" else "✅ Manager: Ending as requested."
                return {
                    "messages": state.messages + [AIMessage(content=message)],
                    "next_agent": next_agent,
                    "output": message,
                    "awaiting_confirmation_for": "",
                    "recommended_route": "",
                }
        else:
            message = "❓ Manager: After research, where should we go next? Reply with: 'coding', 'research', 'proposal', 'continue', or 'end'."
            return {
                "messages": state.messages + [AIMessage(content=message)],
                "next_agent": "end",
                "output": message,
            }

    # If we're awaiting researcher sub-agent selection
    if state.awaiting_confirmation_for == "researcher_subagent":
        choice = normalize_choice(user_text)
        if choice in {"task_steps", "timeline", "related_work", "all"}:
            subagent_name = choice.replace('_', ' ') if choice != "all" else "all three sub-agents"
            message = f"📌 Manager: Routing to {subagent_name}."
            return {
                "messages": state.messages + [AIMessage(content=message)],
                "next_agent": "researcher",
                "output": message,
                "awaiting_confirmation_for": "",
                "current_researcher_subagent": choice,
            }
        else:
            message = "❓ Manager: Please choose a researcher sub-agent: 'task_steps', 'timeline', 'related_work', or 'all'."
            return {
                "messages": state.messages + [AIMessage(content=message)],
                "next_agent": "end",
                "output": message,
            }

    # If we're awaiting confirmation for manager's initial routing
    if state.awaiting_confirmation_for in {"manager_routing", "manager_choice"}:
        choice = normalize_choice(user_text)
        # If yes, follow recommended route
        if state.awaiting_confirmation_for == "manager_routing" and choice == "yes":
            if state.recommended_route == "researcher":
                message = "📌 Manager: Research selected. Which sub-agent would you like?\n\nChoose:\n- 'task_steps' - Detailed step-by-step breakdown\n- 'timeline' - Project timeline and scheduling\n- 'related_work' - GitHub repos and related research\n- 'all' - Run all three sub-agents"
                return {
                    "messages": state.messages + [AIMessage(content=message)],
                    "next_agent": "end",
                    "output": message,
                    "awaiting_confirmation_for": "researcher_subagent",
                    "recommended_route": "",
                }
            else:
                next_agent = state.recommended_route or "end"
                message = "📌 Manager: Confirmed. Routing now."
                return {
                    "messages": state.messages + [AIMessage(content=message)],
                    "next_agent": next_agent,
                    "output": message,
                    "awaiting_confirmation_for": "",
                    "recommended_route": "",
                }
        # If no, ask explicit choice
        if state.awaiting_confirmation_for == "manager_routing" and choice == "no":
            message = "❓ Manager: Understood. Please reply with one of: 'coding', 'research', 'proposal', 'continue', or 'end'."
            return {
                "messages": state.messages + [AIMessage(content=message)],
                "next_agent": "end",
                "output": message,
                "awaiting_confirmation_for": "manager_choice",
            }
        # Continue with last agent
        if choice == "continue":
            next_agent = state.last_agent or "manager"
            message = (
                f"📌 Manager: Continuing with {next_agent.replace('_', ' ')} based on prior context."
                if next_agent != "manager" else
                "❓ Manager: I don't know which agent to continue with. Reply 'coding', 'research', or 'proposal'."
            )
            return {
                "messages": state.messages + [AIMessage(content=message)],
                "next_agent": next_agent if next_agent != "manager" else "end",
                "output": message,
                "awaiting_confirmation_for": "" if next_agent != "manager" else "manager_choice",
                "recommended_route": "",
            }
        # If explicit choice provided
        if choice in {"coding", "research", "proposal", "end"}:
            next_agent = route_label_to_node(choice)
            message = f"📌 Manager: Routing to {choice}." if next_agent != "end" else "✅ Manager: Ending as requested."
            return {
                "messages": state.messages + [AIMessage(content=message)],
                "next_agent": next_agent,
                "output": message,
                "awaiting_confirmation_for": "",
                "recommended_route": "",
            }
        # Fallback ask again
        message = "❓ Manager: Please reply with 'yes'/'no' or choose: 'coding', 'research', 'proposal', 'continue', or 'end'."
        return {
            "messages": state.messages + [AIMessage(content=message)],
            "next_agent": "end",
            "output": message,
        }

    # If the most recent message is an AI code block, consider the task done; otherwise allow new human prompts to continue
    last_message = state.messages[-1] if state.messages else None
    if isinstance(last_message, AIMessage) and ("```" in last_message.content):
        message = "✅ Manager: Task complete. Code delivered."
        return {
            "messages": state.messages + [AIMessage(content=message)],
            "next_agent": "end",
            "output": message,
        }

    # Fresh decision: ask LLM for recommendation
    chain = create_manager_chain()
    # Support standalone 'continue' outside of confirmation windows
    if normalize_choice(user_text) == "continue":
        next_agent = state.last_agent or "manager"
        message = (
            f"📌 Manager: Continuing with {next_agent.replace('_', ' ')} based on prior context."
            if next_agent != "manager" else
            "❓ Manager: I don't know which agent to continue with. Reply 'coding', 'research', 'proposal', or 'end'."
        )
        return {
            "messages": state.messages + [AIMessage(content=message)],
            "next_agent": next_agent if next_agent != "manager" else "end",
            "output": message,
            "awaiting_confirmation_for": "" if next_agent != "manager" else "manager_choice",
        }

    decision_raw = chain.invoke({"task": state.task or user_text}).content.strip().lower()
    if "coding" in decision_raw:
        recommended_route = "coder"
        ask = "Should I pass this to the Coding Engineer? Reply 'yes' or 'no'. You can also reply 'research', 'proposal', or 'end'."
    elif "research" in decision_raw:
        recommended_route = "researcher"
        ask = "Should I pass this to the Research Engineer? Reply 'yes' or 'no'. You can also reply 'coding', 'proposal', or 'end'."
    elif "proposal" in decision_raw:
        recommended_route = "proposal_builder"
        ask = "Should I pass this to the Proposal Builder? Reply 'yes' or 'no'. You can also reply 'coding', 'research', or 'end'."
    else:
        message = "✅ Manager: Task seems complete or unsupported. Reply 'coding', 'research', or 'proposal' to proceed, or 'end'."
        return {
            "messages": state.messages + [AIMessage(content=message)],
            "next_agent": "end",
            "output": message,
        }

    readable = "Coding" if recommended_route == "coder" else ("Research" if recommended_route == "researcher" else "Proposal Building")
    message = f"🤔 Manager Recommendation: {readable}\n{ask} You can also reply 'continue' to keep working with the last agent."
    return {
        "messages": state.messages + [AIMessage(content=message)],
        "task": state.task,
        "next_agent": "end",
        "output": message,
        "awaiting_confirmation_for": "manager_routing",
        "recommended_route": recommended_route,
    }

# ----------------------------------------
# Coding Engineer Agent
# ----------------------------------------

def coding_engineer_agent(state: DevAgentState) -> dict:
    task = state.task
    system_prompt = load_prompt_components()  # load from coding_engineer_prompts.txt

    # Include recent conversation history to enable follow-ups to refine prior outputs
    recent_history: List[HumanMessage | AIMessage] = []
    for msg in (state.messages or [])[-10:]:
        if isinstance(msg, (HumanMessage, AIMessage)):
            recent_history.append(msg)

    # Process attachments via LLM-bound tools so LangSmith groups traces
    attachment_messages: List[HumanMessage | SystemMessage] = []
    attachment_context = ""
    if state.attachments:
        try:
            tool_phase_messages = [SystemMessage(content="You can call tools to read attachments before coding.")]
            history_with_tools, attachment_context = run_attachment_tools_via_llm(state.attachments, tool_phase_messages, agent_name="coder")
            # Provide the built context (if any) to the coding pass
            if attachment_context:
                attachment_messages.append(HumanMessage(content=f"The user attached files. Use them as primary context if relevant.\n\n{attachment_context}"))
        except Exception:
            # Fallback to legacy method if tool processing fails
            attachment_context = build_attachment_context(state.attachments)
            if attachment_context:
                attachment_messages.append(HumanMessage(content=f"The user attached files. Use them as primary context if relevant.\n\n{attachment_context}"))

    messages = [SystemMessage(content=system_prompt)] + attachment_messages + recent_history

    response = llm.invoke(messages)
    output = response.content

    return {
        "messages": state.messages + [AIMessage(content=output)],
        "output": output,
        # Coding completes the flow by default
        "next_agent": "end",
        "last_agent": "coder",
    }

# ----------------------------------------
# Research Engineer Agent (with Sub-agents)
# ----------------------------------------

def task_steps_subagent(state: DevAgentState) -> dict:
    """Task Steps Sub-agent: Provides detailed step-by-step breakdown"""
    task_description = get_effective_task_description(state)
    system_prompt = load_task_steps_prompt()

    # Encourage tool use when uncertain
    guidance = (
        "When you are unsure, lack up-to-date knowledge, or the request depends on external facts, "
        "use the TavilySearch tool to search the web first, then synthesize a complete answer."
    )

    # Process attachments via LLM-bound tools so LangSmith groups traces
    attachment_messages: List[HumanMessage | SystemMessage] = []
    attachment_context = ""
    if state.attachments:
        try:
            tool_phase_messages = [SystemMessage(content="Before planning, call tools to summarize attachments.")]
            _, attachment_context = run_attachment_tools_via_llm(state.attachments, tool_phase_messages, agent_name="research.task_steps")
            if attachment_context:
                attachment_messages.append(HumanMessage(content=f"The user attached files. Use them to ground the plan.\n\n{attachment_context}"))
        except Exception:
            attachment_context = build_attachment_context(state.attachments)
            if attachment_context:
                attachment_messages.append(HumanMessage(content=f"The user attached files. Use them to ground the plan.\n\n{attachment_context}"))

    messages = [
        SystemMessage(content=system_prompt),
        SystemMessage(content=guidance),
        *attachment_messages,
        HumanMessage(content=task_description),
    ]

    # Bind Tavily as a tool and run a simple tool-use loop
    llm_with_tools = llm.bind_tools([tavily_tool])

    tool_used = False

    def _invoke_with_tools(history):
        nonlocal tool_used
        ai = llm_with_tools.invoke(history)
        # Up to 2 tool hops to avoid runaway loops
        hops = 0
        while getattr(ai, "tool_calls", None) and hops < 2:
            hops += 1
            # Execute each tool call and append results
            for tc in ai.tool_calls:
                tool_used = True
                name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
                args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})
                call_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)

                try:
                    # Best-effort arg normalization; default to using the user's task as query
                    if not isinstance(args, dict):
                        args = {}
                    if "query" not in args:
                        args["query"] = task_description
                    # Prefer richer results for planning
                    args.setdefault("max_results", 10)
                    result = tavily_tool.invoke(args)
                except Exception as _:
                    result = {"error": "tool_invoke_failed"}

                history = history + [
                    ai,
                    ToolMessage(content=(json.dumps(result) if not isinstance(result, str) else result), tool_call_id=call_id or ""),
                ]
                ai = llm_with_tools.invoke(history)

        return ai

    response = _invoke_with_tools(messages)
    output = response.content

    # If the model did not use tools and appears uncertain, trigger a web search fallback
    def _looks_low_confidence(text: str) -> bool:
        if not isinstance(text, str):
            return True
        lowered = text.strip().lower()
        if not lowered:
            return True
        uncertainty_markers = [
            "i don't know",
            "i am not sure",
            "uncertain",
            "cannot determine",
            "no sufficient information",
            "insufficient information",
            "no data",
            "as an ai",
        ]
        if any(marker in lowered for marker in uncertainty_markers):
            return True
        # Very short answers are also suspicious for a step-by-step plan
        return len(lowered) < 300

    if not tool_used and _looks_low_confidence(output):
        try:
            search_payload = {"query": task_description, "max_results": 10}
            search_results = tavily_tool.invoke(search_payload)
        except Exception:
            search_results = {"error": "fallback_search_failed"}

        synthesis_instructions = (
            "Using the web results above, produce a complete, specific, and actionable step-by-step plan. "
            "Include concrete commands/APIs, versions if relevant, and risks. "
            "Add a short 'Sources' section with bullet URLs at the end."
        )

        augmented_history = messages + [
            AIMessage(content=output),
            ToolMessage(content=(json.dumps(search_results) if not isinstance(search_results, str) else search_results), tool_call_id="manual_tavily"),
            HumanMessage(content=synthesis_instructions),
        ]

        try:
            final_ai = llm.invoke(augmented_history)
            output = final_ai.content
        except Exception:
            # If synthesis fails, fall back to original output
            output = output

    return {
        "messages": state.messages + [AIMessage(content=output)],
        "output": output,
        "researcher_outputs": {**state.researcher_outputs, "task_steps": output},
        "last_agent": "researcher",
        # Explicitly end after sub-agent completes and prompt for next step
        "next_agent": "end",
        "awaiting_confirmation_for": "post_research",
    }

def timeline_subagent(state: DevAgentState) -> dict:
    """Timeline Sub-agent: Creates project timelines based on task steps"""
    task_description = get_effective_task_description(state)
    system_prompt = load_timeline_prompt()

    # Include task steps if available
    context = task_description
    if "task_steps" in state.researcher_outputs:
        context += f"\n\nPrevious Task Steps Analysis:\n{state.researcher_outputs['task_steps']}"

    # Process attachments via LLM-bound tools so LangSmith groups traces
    attachment_messages: List[HumanMessage | SystemMessage] = []
    attachment_context = ""
    if state.attachments:
        try:
            tool_phase_messages = [SystemMessage(content="Before scheduling, call tools to summarize attachments.")]
            _, attachment_context = run_attachment_tools_via_llm(state.attachments, tool_phase_messages, agent_name="research.timeline")
            if attachment_context:
                attachment_messages.append(HumanMessage(content=f"Attached files to inform scheduling:\n\n{attachment_context}"))
        except Exception:
            attachment_context = build_attachment_context(state.attachments)
            if attachment_context:
                attachment_messages.append(HumanMessage(content=f"Attached files to inform scheduling:\n\n{attachment_context}"))

    messages = [SystemMessage(content=system_prompt), *attachment_messages, HumanMessage(content=context)]
    response = llm.invoke(messages)
    output = response.content

    return {
        "messages": state.messages + [AIMessage(content=output)],
        "output": output,
        "researcher_outputs": {**state.researcher_outputs, "timeline": output},
        "last_agent": "researcher",
        # Explicitly end after sub-agent completes and prompt for next step
        "next_agent": "end",
        "awaiting_confirmation_for": "post_research",
    }

def related_work_subagent(state: DevAgentState) -> dict:
    """Related Work Sub-agent: Finds GitHub repos and related research"""
    query = get_effective_task_description(state)
    system_prompt = load_related_work_prompt()

    # Search for GitHub repositories and related work
    try:
        search_results_raw = tavily_tool.invoke({
            "query": query,
            "max_results": 25,
            "search_depth": "advanced",
            "include_domains": ["github.com"]
        })
    except Exception:
        try:
            search_results_raw = tavily_tool.invoke(query)
        except Exception as _:
            search_results_raw = []

    # Normalize Tavily responses
    def normalize_results(obj):
        if not obj:
            return []
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            if "results" in obj and isinstance(obj["results"], list):
                return obj["results"]
            if "data" in obj and isinstance(obj["data"], list):
                return obj["data"]
            for v in obj.values():
                if isinstance(v, list):
                    return v
            return []
        return []

    results = normalize_results(search_results_raw)

    def get_field(item, key):
        try:
            return (item.get(key) if isinstance(item, dict) else getattr(item, key, "")) or ""
        except Exception:
            return ""

    # Format GitHub results
    github_repos = []
    for res in (results or []):
        url = get_field(res, 'url')
        if isinstance(url, str) and 'github.com' in url:
            github_repos.append({
                'title': get_field(res, 'title'),
                'url': url,
                'content': get_field(res, 'content')[:300] + "..."
            })

    # Create context with search results
    search_context = f"Task: {query}\n\n"
    if github_repos:
        search_context += "GitHub Repositories Found:\n"
        for repo in github_repos[:10]:  # Limit to top 10
            search_context += f"- {repo['title']}\n  {repo['url']}\n  {repo['content']}\n\n"

    # Process attachments via LLM-bound tools so LangSmith groups traces
    attachment_messages: List[HumanMessage | SystemMessage] = []
    attachment_context = ""
    if state.attachments:
        try:
            tool_phase_messages = [SystemMessage(content="Before searching GitHub, call tools to summarize attachments.")]
            _, attachment_context = run_attachment_tools_via_llm(state.attachments, tool_phase_messages, agent_name="research.related_work")
            if attachment_context:
                attachment_messages.append(HumanMessage(content=f"Attached files may describe the project. Use them to guide GitHub search:\n\n{attachment_context}"))
        except Exception:
            attachment_context = build_attachment_context(state.attachments)
            if attachment_context:
                attachment_messages.append(HumanMessage(content=f"Attached files may describe the project. Use them to guide GitHub search:\n\n{attachment_context}"))

    messages = [SystemMessage(content=system_prompt), *attachment_messages, HumanMessage(content=search_context)]
    response = llm.invoke(messages)
    output = response.content

    return {
        "messages": state.messages + [AIMessage(content=output)],
        "output": output,
        "researcher_outputs": {**state.researcher_outputs, "related_work": output},
        "last_agent": "researcher",
        # Explicitly end after sub-agent completes and prompt for next step
        "next_agent": "end",
        "awaiting_confirmation_for": "post_research",
    }

def research_engineer_agent(state: DevAgentState) -> dict:
    """Main Research Engineer Agent that routes to sub-agents"""
    current_subagent = state.current_researcher_subagent

    if current_subagent == "task_steps":
        return task_steps_subagent(state)
    elif current_subagent == "timeline":
        return timeline_subagent(state)
    elif current_subagent == "related_work":
        return related_work_subagent(state)
    elif current_subagent == "all":
        # Run all sub-agents in sequence
        outputs = []
        
        # Task Steps
        task_steps_result = task_steps_subagent(state)
        outputs.append("=== TASK STEPS ANALYSIS ===\n" + task_steps_result["output"])
        
        # Timeline
        timeline_state = DevAgentState(
            messages=task_steps_result["messages"],
            task=state.task,
            researcher_outputs=task_steps_result["researcher_outputs"]
        )
        timeline_result = timeline_subagent(timeline_state)
        outputs.append("\n\n=== TIMELINE ANALYSIS ===\n" + timeline_result["output"])
        
        # Related Work
        related_work_state = DevAgentState(
            messages=timeline_result["messages"],
            task=state.task,
            researcher_outputs=timeline_result["researcher_outputs"]
        )
        related_work_result = related_work_subagent(related_work_state)
        outputs.append("\n\n=== RELATED WORK ANALYSIS ===\n" + related_work_result["output"])
        
        combined_output = "\n".join(outputs)
        
        return {
            "messages": state.messages + [AIMessage(content=combined_output)],
            "output": combined_output,
            "next_agent": "end",
            "awaiting_confirmation_for": "post_research",
            "researcher_outputs": related_work_result["researcher_outputs"],
            "last_agent": "researcher",
        }
    else:
        # Default behavior - show sub-agent options
        message = """🔬 Research Engineer: I can help you with detailed project analysis. Choose a sub-agent:

1. **Task Steps** - Detailed step-by-step breakdown of your project
2. **Timeline** - Project timeline and scheduling analysis  
3. **Related Work** - GitHub repositories and related research
4. **All** - Run all three sub-agents in sequence

Reply with: 'task_steps', 'timeline', 'related_work', or 'all'"""
        
        return {
            "messages": state.messages + [AIMessage(content=message)],
            "next_agent": "end",
            "output": message,
            "awaiting_confirmation_for": "researcher_subagent",
            "last_agent": "researcher",
        }

# ----------------------------------------
# Proposal Builder Agent
# ----------------------------------------

def proposal_builder_agent(state: DevAgentState) -> dict:
    # Use latest human message to support follow-up refinements
    last_human = next((msg for msg in reversed(state.messages or []) if isinstance(msg, HumanMessage)), None)
    job_description = (last_human.content if last_human else state.task) or state.task
    system_prompt = load_proposal_builder_prompt()

    recent_history: List[HumanMessage | AIMessage] = []
    for msg in (state.messages or [])[-10:]:
        if isinstance(msg, (HumanMessage, AIMessage)):
            recent_history.append(msg)

    # Process attachments via LLM-bound tools so LangSmith groups traces
    attachment_messages: List[HumanMessage | SystemMessage] = []
    attachment_context = ""
    if state.attachments:
        try:
            tool_phase_messages = [SystemMessage(content="Before proposal writing, call tools to summarize attachments.")]
            _, attachment_context = run_attachment_tools_via_llm(state.attachments, tool_phase_messages, agent_name="proposal_builder")
            if attachment_context:
                attachment_messages.append(HumanMessage(content=f"Use the attached files as the job/source materials when creating the proposal.\n\n{attachment_context}"))
        except Exception:
            attachment_context = build_attachment_context(state.attachments)
            if attachment_context:
                attachment_messages.append(HumanMessage(content=f"Use the attached files as the job/source materials when creating the proposal.\n\n{attachment_context}"))

    messages = [SystemMessage(content=system_prompt)] + attachment_messages + recent_history + [
        HumanMessage(content=f"Update or create a professional proposal based on the latest instructions and prior context. Job details/instructions:\n\n{job_description}")
    ]

    response = llm.invoke(messages)
    output = response.content

    return {
        "messages": state.messages + [AIMessage(content=output)],
        "output": output,
        # Proposal building completes the flow by default
        "next_agent": "end",
        "last_agent": "proposal_builder",
    }

# ----------------------------------------
# Router Function
# ----------------------------------------

def router(state: DevAgentState) -> str:
    if state.next_agent == "end":
        return END
    return state.next_agent

# ----------------------------------------
# Build LangGraph
# ----------------------------------------

def build_graph():
    workflow = StateGraph(DevAgentState)

    workflow.add_node("manager", manager_agent)
    workflow.add_node("coder", coding_engineer_agent)
    workflow.add_node("researcher", research_engineer_agent)
    workflow.add_node("proposal_builder", proposal_builder_agent)

    workflow.set_entry_point("manager")

    for node in ["manager", "coder", "researcher", "proposal_builder"]:
        workflow.add_conditional_edges(
            node,
            router,
            {
                "manager": "manager",
                "coder": "coder",
                "researcher": "researcher",
                "proposal_builder": "proposal_builder",
                END: END
            }
        )

    return workflow.compile()

# ----------------------------------------
# Note: CLI entry-point moved to top-level main.py
# ----------------------------------------


