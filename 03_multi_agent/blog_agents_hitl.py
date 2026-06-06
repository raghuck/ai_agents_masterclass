"""
Segment 05 (Step 7) — Human-in-the-Loop
=========================================
Same writer + reviewer graph, but pauses before publishing
and waits for explicit human approval.

Key concept: LangGraph's interrupt() lets you PAUSE a graph
mid-execution, show the human the draft, and resume only when
they say "yes". This is how production agents stay safe.

Run: python blog_agents_hitl.py
"""
from typing import TypedDict, Literal
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from pydantic import BaseModel

load_dotenv()

writer_llm   = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.8)
reviewer_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)

# ── State ──────────────────────────────────────────────────────────────────

class BlogState(TypedDict):
    topic:          str
    draft:          str
    feedback:       str
    revision_count: int
    status:         str
    final_post:     str
    human_approved: bool

# ── Structured reviewer output ────────────────────────────────────────────

class ReviewDecision(BaseModel):
    decision:    Literal["approved", "needs_revision"]
    feedback:    str
    strengths:   list[str]
    improvements: list[str]

# ── Nodes (same as before) ────────────────────────────────────────────────

WRITER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a skilled tech blogger writing for college students. "
               "Write engaging posts: Title, 3-4 paragraphs, practical takeaway. ~300 words."),
    ("human", "Write a blog post about: {topic}\n\n{feedback_section}"),
])

def writer_node(state: BlogState) -> dict:
    print(f"\n✍️  Writer — Round {state['revision_count'] + 1}")
    feedback_section = f"Address this feedback:\n{state['feedback']}" if state["feedback"] else ""
    chain = WRITER_PROMPT | writer_llm
    response = chain.invoke({"topic": state["topic"], "feedback_section": feedback_section})
    return {"draft": response.content, "revision_count": state["revision_count"] + 1}

REVIEWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a senior tech editor. Approve only quality posts with clear examples. "
               "After 3 revisions, approve if at least decent."),
    ("human", "Review draft #{revision_count}:\n---\n{draft}\n---\nTopic: {topic}"),
])

def reviewer_node(state: BlogState) -> dict:
    print(f"\n🔍 Reviewer — Round {state['revision_count']}")
    chain = REVIEWER_PROMPT | reviewer_llm.with_structured_output(ReviewDecision)
    review = chain.invoke(state)
    print(f"   AI review: {review.decision}")
    return {
        "status":   review.decision,
        "feedback": f"Strengths: {', '.join(review.strengths)}\nNeeded: {', '.join(review.improvements)}",
    }

# ── Human approval node — this is the new part! ───────────────────────────

def human_approval_node(state: BlogState) -> dict:
    """
    interrupt() PAUSES the graph here and surfaces a value to the caller.
    The graph only resumes when .invoke() is called again with a Command.
    """
    print("\n" + "="*60)
    print("📋 DRAFT READY FOR HUMAN REVIEW")
    print("="*60)
    print(state["draft"])
    print("="*60)

    # This line PAUSES execution — the graph suspends here
    human_decision = interrupt({
        "message": "Do you want to publish this blog post?",
        "draft_preview": state["draft"][:200] + "...",
    })

    approved = human_decision.get("approved", False)
    return {"human_approved": approved}

def finalise_node(state: BlogState) -> dict:
    if state.get("human_approved"):
        print("\n✅ Human approved! Publishing...")
        return {"final_post": state["draft"]}
    else:
        print("\n❌ Human rejected. Sending back to writer...")
        return {"feedback": state["feedback"] + "\nHuman reviewer also asked for changes."}

# ── Routing ───────────────────────────────────────────────────────────────

def ai_review_router(state: BlogState) -> Literal["writer", "human_approval"]:
    if state["status"] == "approved" or state["revision_count"] >= 3:
        return "human_approval"
    return "writer"

def human_review_router(state: BlogState) -> Literal["finalise", "writer"]:
    return "finalise" if state.get("human_approved") else "writer"

# ── Build graph ───────────────────────────────────────────────────────────

g = StateGraph(BlogState)
g.add_node("writer",         writer_node)
g.add_node("reviewer",       reviewer_node)
g.add_node("human_approval", human_approval_node)
g.add_node("finalise",       finalise_node)

g.set_entry_point("writer")
g.add_edge("writer", "reviewer")
g.add_conditional_edges("reviewer", ai_review_router, {"writer": "writer", "human_approval": "human_approval"})
g.add_conditional_edges("human_approval", human_review_router, {"finalise": "finalise", "writer": "writer"})
g.add_edge("finalise", END)

# MemorySaver lets the graph resume after interrupt
memory = MemorySaver()
graph = g.compile(checkpointer=memory)

# ── Run with HITL ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "blog-session-1"}}

    initial_state = {
        "topic": "How to get your first job as an AI engineer",
        "draft": "", "feedback": "", "revision_count": 0,
        "status": "", "final_post": "", "human_approved": False,
    }

    print("🚀 Running graph until human approval needed...")
    result = graph.invoke(initial_state, config=config)

    # At this point the graph is PAUSED at the interrupt
    # In a real app, you'd show the draft in a UI and wait for a button click
    print("\n⏸️  Graph paused. Simulating human review...")
    user_input = input("\nApprove this post? (yes/no): ").strip().lower()
    approved = user_input in ("yes", "y")

    # Resume the graph by sending a Command with the human's decision
    print("\n▶️  Resuming graph with human decision...")
    final_result = graph.invoke(
        Command(resume={"approved": approved}),
        config=config,
    )

    if final_result.get("final_post"):
        print("\n🎉 PUBLISHED!")
    else:
        print("\n🔄 Back to the writer for another round.")
