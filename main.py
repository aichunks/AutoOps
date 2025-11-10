import sys
from langchain_core.messages import HumanMessage, AIMessage

# Ensure relative imports work if running directly
try:
    from Agents.agent_system import build_graph
except ModuleNotFoundError:
    # Fallback for running from different CWDs
    import os
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from Agents.agent_system import build_graph
try:
    from Agents.chat_db import init_db, new_chat_id, ensure_chat, save_message
except ModuleNotFoundError:
    import os as _os
    _agents_dir = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "Agents")
    if _agents_dir not in sys.path:
        sys.path.append(_agents_dir)
    from Agents.chat_db import init_db, new_chat_id, ensure_chat, save_message


def is_routing_response(text: str) -> bool:
    t = (text or "").strip().lower()
    return t in {
        "yes",
        "y",
        "no",
        "n",
        "coding",
        "code",
        "coder",
        "research",
        "researcher",
        "proposal",
        "proposals",
        "task_steps",
        "timeline",
        "related_work",
        "all",
        "continue",
        "end",
        "done",
        "finish",
        "stop",
    } or t.startswith("continue:") or t.startswith("continue ")


def main() -> None:
    graph = build_graph()
    init_db()
    chat_id = new_chat_id()
    ensure_chat(chat_id)

    print("Welcome to the Agentic Dev System! Type 'exit' to stop.\n")
    print(
        "Tip: Start by describing your task. When asked follow-ups, reply with 'yes'/'no' or 'coding'/'research'/'proposal'/'end'.\n"
    )
    print(
        "🔬 Research Sub-Agents Available:\n"
        "- 'task_steps' - Detailed step-by-step breakdown\n"
        "- 'timeline' - Project timeline and scheduling\n"
        "- 'related_work' - GitHub repos and related research\n"
        "- 'all' - Run all three sub-agents\n"
    )
    state = {
        "messages": [],
        "task": "",
        "next_agent": "",
        "output": "",
        "awaiting_confirmation_for": "",
        "recommended_route": "",
        "last_agent": "",
        "current_researcher_subagent": "",
        "researcher_outputs": {},
        "research_iteration": 0,
        "research_seen_urls": [],
    }

    while True:
        try:
            task_input = input("Enter your task: ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            break

        if (task_input or "").strip().lower() in ["exit", "quit"]:
            break

        awaiting = state.get("awaiting_confirmation_for", "")
        if awaiting and is_routing_response(task_input):
            # Confirmation step: append message, keep prior task
            state["messages"] = (state.get("messages") or []) + [HumanMessage(content=task_input)]
            save_message(chat_id, "human", task_input)
        else:
            # New task: reset thread with new human message and update task
            state["messages"] = [HumanMessage(content=task_input)]
            save_message(chat_id, "human", task_input)
            t = (task_input or "").strip().lower()
            if t == "continue" or t.startswith("continue:") or t.startswith("continue "):
                # Do not reset task; treat as refinement
                pass
            else:
                state["task"] = task_input
                state["awaiting_confirmation_for"] = ""
                state["recommended_route"] = ""

        print("\n--- STATE DEBUG ---")
        msgs = state["messages"] or []
        show = msgs[-5:]
        if len(msgs) > 5:
            print("(showing last 5 messages)")
        for msg in show:
            print(f"{msg.type.upper()}: {msg.content}")
        print("-------------------\n")

        before_len = len(state["messages"] or [])
        state = graph.invoke(state)
        # Log any new AI messages added by the graph
        try:
            for m in (state.get("messages") or [])[before_len:]:
                if isinstance(m, AIMessage):
                    save_message(chat_id, "ai", m.content)
        except Exception:
            pass

        print("\n--- Output ---\n")
        print(state.get("output", "No output generated."))

        print()
        print("-----" * 83)
        print()
        print()
        print()
        print()


if __name__ == "__main__":
    main()
