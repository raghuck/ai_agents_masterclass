"""
Segment 02 — Your First LLM Call
Run: python hello_llm.py
"""
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

# ── 1. Create the LLM object ───────────────────────────────────────────────
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7,   # 0 = deterministic, 1 = creative
)

# ── 2. Build a message list ────────────────────────────────────────────────
messages = [
    SystemMessage(content="You are a helpful AI assistant. Be concise."),
    HumanMessage(content="What is an AI agent in ten sentences?"),
]

# ── 3. One-shot call ───────────────────────────────────────────────────────
print("--- Basic LLM Call ---")
response = llm.invoke(messages)
print(response.content)

# ── 4. Streaming response (better UX for long outputs) ────────────────────
print("\n--- Streaming Response ---")
for chunk in llm.stream(messages):
    print(chunk.content, end="", flush=True)
print()
