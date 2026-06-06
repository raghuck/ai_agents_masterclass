# 🤖 AI Agents Masterclass — Starter Code

**3-hour hands-on session | LangGraph + LangChain + OpenAI**

---

## Quick Start (do this BEFORE the session)

```bash
# 1. Clone this repo
git clone <repo-url>
cd masterclass-code

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate      # Mac/Linux
# venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install -r 01_setup/requirements.txt

# 4. Set up API keys
cp 01_setup/.env.example .env
# Edit .env and add your OPENAI_API_KEY

# 5. Verify everything works
python 01_setup/hello_llm.py
```

---

## Folder Structure

```
masterclass-code/
│
├── 01_setup/
│   ├── requirements.txt        # All Python dependencies
│   ├── .env.example            # Copy to .env and fill keys
│   ├── hello_llm.py            # ✅ Segment 02: First LLM call
│   └── prompt_templates.py     # ✅ Segment 02: Prompt templates
│
├── 02_langgraph_basics/
│   ├── 01_basic_graph.py       # ✅ Segment 03: 2-node graph + state
│   └── 02_conditional_routing.py  # ✅ Segment 03: Conditional edges
│
├── 03_multi_agent/
│   ├── blog_agents.py          # ✅ Segment 05: Writer + Reviewer agents
│   └── blog_agents_hitl.py    # ✅ Segment 05: With human-in-the-loop
│
└── 04_tools_memory/
    ├── tools_and_memory.py     # ✅ Segment 06: Web search + memory
    └── custom_tools.py         # ✅ Segment 06: Build your own tools
```

---

## API Keys You Need

| Key | Where to get | Cost |
|-----|-------------|------|
| `OPENAI_API_KEY` | platform.openai.com | ~$0.01 for full session on gpt-4o-mini |
| `TAVILY_API_KEY` | app.tavily.com | Free tier (1000 searches/month) |
| `LANGCHAIN_API_KEY` | smith.langchain.com | Free tier (observability) |

---

## Session Segments

| # | File(s) | What you build |
|---|---------|---------------|
| 02 | `01_setup/` | Hello LLM, prompt templates |
| 03 | `02_langgraph_basics/` | First graph, conditional routing |
| 05 | `03_multi_agent/` | Writer + Reviewer multi-agent system |
| 06 | `04_tools_memory/` | Web search tool, memory, custom tools |

---

## Common Errors

**`AuthenticationError`** → Check your `.env` file has the correct API key

**`ModuleNotFoundError`** → Run `pip install -r 01_setup/requirements.txt` in your venv

**`RateLimitError`** → You hit OpenAI's rate limit — wait 60 seconds and retry

**Graph runs but produces no output** → Check you're calling `graph.invoke()` not `graph.compile()`

---

## What to Build Next (after the session)

1. **Add a RAG pipeline** — give your agent a vector DB (ChromaDB) so it can answer questions about your own documents
2. **Deploy as an API** — wrap the graph in FastAPI, deploy to Railway (free tier)
3. **Add more agents** — SEO agent, social media post agent, email drafter
4. **Switch models** — replace `ChatOpenAI` with `ChatGoogleGenerativeAI` to use Gemini for free
