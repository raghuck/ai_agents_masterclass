"""
Segment 05 — Multi-Agent Blog Writer + Reviewer
============================================================
Two agents collaborate in a loop:
  • Writer  → drafts a blog post from a topic
  • Reviewer → gives structured feedback OR approves

Flow:
  writer → reviewer → [approved?] → END
                    → [needs revision?] → writer (max 3 rounds)

Run: python blog_agents.py
"""
from typing import TypedDict, Literal
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from pydantic import BaseModel

load_dotenv()

# ── LLMs ──────────────────────────────────────────────────────────────────

writer_llm   = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.8)
reviewer_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)

# ── State schema ──────────────────────────────────────────────────────────

class BlogState(TypedDict):
    topic:          str    # user-supplied topic
    draft:          str    # current blog draft
    feedback:       str    # reviewer's latest feedback
    revision_count: int    # how many rewrites have happened
    status:         str    # "needs_revision" | "approved"
    final_post:     str    # populated when approved

# ── Structured output for reviewer ───────────────────────────────────────

class ReviewDecision(BaseModel):
    decision:   Literal["approved", "needs_revision"]
    feedback:   str
    strengths:  list[str]
    improvements: list[str]

# ── Writer node ───────────────────────────────────────────────────────────

WRITER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a skilled tech blogger writing for final-year college students.
Write engaging, practical blog posts with clear explanations and real examples.
Format: Title, 3-4 paragraphs, a practical takeaway at the end.
Target length: 300-350 words."""),
    ("human", """Write a blog post about: {topic}

{feedback_section}"""),
])

def writer_node(state: BlogState) -> dict:
    revision = state["revision_count"]
    print(f"\n✍️  Writer — Round {revision + 1}")

    feedback_section = ""
    if state["feedback"]:
        feedback_section = f"""Previous reviewer feedback to address:
{state['feedback']}

Please revise the draft addressing these points."""

    chain = WRITER_PROMPT | writer_llm
    response = chain.invoke({
        "topic": state["topic"],
        "feedback_section": feedback_section,
    })

    draft = response.content
    print(f"   Draft preview: {draft[:120]}...")
    return {"draft": draft, "revision_count": revision + 1}

# ── Reviewer node ─────────────────────────────────────────────────────────

REVIEWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a senior tech editor reviewing blog posts for quality.
Approve only if the post:
  ✓ Has a clear, engaging title
  ✓ Explains the concept clearly for beginners
  ✓ Includes at least one concrete example
  ✓ Has a practical takeaway
  ✓ Is well-structured (no walls of text)

Be a tough but fair reviewer. Don't approve mediocre work.
On the third review attempt, be generous and approve if the post is at least decent."""),
    ("human", """Review this blog post draft (revision #{revision_count}):

---
{draft}
---

Topic was: {topic}

Provide structured feedback."""),
])

def reviewer_node(state: BlogState) -> dict:
    print(f"\n🔍 Reviewer — Reviewing round {state['revision_count']} draft...")

    structured_llm = reviewer_llm.with_structured_output(ReviewDecision)
    chain = REVIEWER_PROMPT | structured_llm

    review: ReviewDecision = chain.invoke({
        "draft": state["draft"],
        "topic": state["topic"],
        "revision_count": state["revision_count"],
    })

    print(f"   Decision: {review.decision.upper()}")
    if review.improvements:
        print(f"   Improvements needed: {', '.join(review.improvements[:2])}")

    return {
        "status":   review.decision,
        "feedback": f"Strengths: {', '.join(review.strengths)}\n\nNeeded: {', '.join(review.improvements)}",
    }

# ── Finalise node ─────────────────────────────────────────────────────────

def finalise_node(state: BlogState) -> dict:
    print("\n✅ Post approved! Finalising...")
    return {"final_post": state["draft"]}

# ── Router ────────────────────────────────────────────────────────────────

def should_revise(state: BlogState) -> Literal["writer", "finalise"]:
    if state["status"] == "approved" or state["revision_count"] >= 3:
        return "finalise"
    return "writer"

# ── Build graph ───────────────────────────────────────────────────────────

g = StateGraph(BlogState)

g.add_node("writer",   writer_node)
g.add_node("reviewer", reviewer_node)
g.add_node("finalise", finalise_node)

g.set_entry_point("writer")
g.add_edge("writer", "reviewer")

g.add_conditional_edges(
    "reviewer",
    should_revise,
    {"writer": "writer", "finalise": "finalise"},
)

g.add_edge("finalise", END)

graph = g.compile()

# ── Run ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    topic = "Why every developer should understand LLM agents in 2026"

    print(f"🚀 Starting multi-agent blog writer")
    print(f"   Topic: {topic}")
    print("="*60)

    result = graph.invoke({
        "topic":          topic,
        "draft":          "",
        "feedback":       "",
        "revision_count": 0,
        "status":         "",
        "final_post":     "",
    })

    print("\n" + "="*60)
    print(f"📝 FINAL BLOG POST (after {result['revision_count']} round(s))")
    print("="*60)
    print(result["final_post"])
