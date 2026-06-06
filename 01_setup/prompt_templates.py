"""
Segment 02 — Prompt Templates
Reusable prompts with variable substitution
"""
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

# ── ChatPromptTemplate with variables ─────────────────────────────────────
template = ChatPromptTemplate.from_messages([
    ("system", "You are an expert {role}. Give clear, beginner-friendly answers."),
    ("human", "Explain {topic} in simple terms. Keep it under 100 words."),
])

# ── Chain: template → llm  (the | operator connects them) ─────────────────
chain = template | llm

# ── Invoke with different inputs ──────────────────────────────────────────
topics = [
    {"role": "Python developer", "topic": "decorators"},
    {"role": "ML engineer",     "topic": "embeddings"},
    {"role": "DevOps engineer", "topic": "kubernetes"},
]

for t in topics:
    print(f"\n🔹 {t['topic'].upper()}")
    response = chain.invoke(t)
    print(response.content)
