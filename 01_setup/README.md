# 01 — Setup

This folder covers the foundational setup for the AI Agents Masterclass: connecting to an LLM and building reusable prompt templates.

## Files

### `hello_llm.py`
Your first LLM call using [LangChain](https://python.langchain.com/) and [Groq](https://groq.com/).

- Creates a `ChatGroq` client with the `llama-3.3-70b-versatile` model
- Sends a `SystemMessage` (instructions) and a `HumanMessage` (user question) to the model
- Demonstrates two calling patterns:
  - **One-shot** (`llm.invoke`) — waits for the full response before printing
  - **Streaming** (`llm.stream`) — prints each token as it arrives, giving a better UX for long outputs

Run it:
```bash
python hello_llm.py
```

---

### `prompt_templates.py`
Reusable prompts with variable substitution using `ChatPromptTemplate`.

- Defines a template with `{role}` and `{topic}` placeholders
- Chains the template to the LLM using the `|` (pipe) operator — a LangChain Expression Language (LCEL) pattern
- Invokes the chain three times with different inputs (Python decorators, ML embeddings, Docker containers)

This pattern separates prompt structure from the data it receives, making prompts reusable and testable.

Run it:
```bash
python prompt_templates.py
```

---

### `requirements.txt`
Python dependencies for this module:

| Package | Purpose |
|---|---|
| `langchain` | Core LangChain framework |
| `langchain-groq` | Groq provider integration for LangChain |
| `langgraph` | Graph-based agent orchestration (used in later modules) |
| `langchain-community` | Community integrations and tools |
| `python-dotenv` | Loads environment variables from `.env` |
| `tavily-python` | Tavily search API client (used in later modules) |
| `pydantic` | Data validation and settings management |

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

### `.env.example`
Template for your environment variables. Copy it to `.env` and fill in your API keys:

```bash
cp .env.example .env
```

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Your Groq API key — get one free at [console.groq.com](https://console.groq.com) |
| `TAVILY_API_KEY` | Tavily search API key (used in later modules) |
| `LANGCHAIN_API_KEY` | LangSmith tracing key (optional) |
| `LANGCHAIN_TRACING_V2` | Enables LangSmith tracing when set to `true` |
| `LANGCHAIN_PROJECT` | LangSmith project name for grouping traces |

> **Never commit `.env` to Git.** It contains secrets.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up environment variables
cp .env.example .env
# Edit .env and add your GROQ_API_KEY

# 3. Run your first LLM call
python hello_llm.py

# 4. Run the prompt templates example
python prompt_templates.py
```
