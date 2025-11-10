## AutoOps AI – Agentic Dev System

An AI-powered agentic system for:
- 💻 Coding & Development
- 🔍 Research & Analysis (with web search)
- 📝 Proposal Building

The app provides both a Streamlit UI and a simple CLI. Conversations are stored locally in `chat_history.sqlite3`.

### Requirements
- Python 3.13+
- macOS/Linux/Windows

### Environment variables
Set these in your shell or a `.env` file at the repo root:
- `GROQ_API_KEY` (required) — for Groq models
- `GROQ_MODEL` (optional) — default: `qwen/qwen3-32b`  
  Allowed in UI: `qwen/qwen3-32b`, `deepseek-r1-distill-llama-70b`, `llama-3.1-8b-instant`
- `TAVILY_API_KEY` (recommended) — enables web search in research agents
- `LANGCHAIN_API_KEY` (optional) — enables LangSmith tracing

Example `.env`:
```
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
LANGCHAIN_API_KEY=your_langsmith_key
GROQ_MODEL=qwen/qwen3-32b
```

### Install
You can use either pip (from `pyproject.toml`) or the provided `requirements.txt`.

Using pip (recommended):
```
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install .
```

Or from `requirements.txt`:
```
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Conda users can adapt `environment.yml` (targets Python 3.13).

### Run the Streamlit UI
From the `Agents` folder:
```
cd Agents
streamlit run agentic_ui.py
```
Then open the displayed local URL. Use the sidebar to select a Groq model and start a new chat. You can upload files (PDF, DOCX, CSV/XLSX, JSON, images, audio) to ground agent responses.

### Run the CLI
From the project root:
```
python main.py
```
Type your task, then respond with `coding`, `research`, `proposal`, `yes`/`no`, `continue`, or `end` when prompted. Research sub-agents: `task_steps`, `timeline`, `related_work`, or `all`.

### Testing the research “all” flow
From the project root:
```
python test_all_subagents.py
```

### Data storage
Chat history is stored in a local SQLite database at the project root:
```
chat_history.sqlite3
```

### Project structure
```
AutoOps/
  Agents/
    agent_system.py        # Agent graph and sub-agents (coding, research, proposal)
    agentic_ui.py          # Streamlit UI
    chat_db.py             # SQLite chat storage
    prompts/               # Prompt files for each agent/sub-agent
  main.py                  # CLI entry point
  test_all_subagents.py    # Example test driving all research sub-agents
  pyproject.toml           # Package metadata and deps (Python 3.13+)
  requirements.txt         # Pinned dependencies (alternative install)
  environment.yml          # Conda environment (optional)
  README.md
```

### Notes
- Web search uses Tavily via `langchain_tavily`; set `TAVILY_API_KEY` for best results.
- LangSmith tracing is enabled if `LANGCHAIN_API_KEY` is present.
- The UI restricts model choices to a safe allowlist; you can change it in `Agents/agent_system.py`.