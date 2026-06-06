"""
Segment 03 — Conditional Edges
Route between nodes based on state value.
This is the core pattern used in ALL real agents.

Run: python 02_conditional_routing.py
"""
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# ── State ─────────────────────────────────────────────────────────────────

class ClassifyState(TypedDict):
    user_input: str
    category: str      # "question" | "task" | "other"
    response: str

# ── Nodes ─────────────────────────────────────────────────────────────────

def classify_node(state: ClassifyState) -> dict:
    """Classify the user input into a category"""
    prompt = f"""Classify this input into exactly one word: question, task, or other.
Input: {state['user_input']}
Reply with only the word."""
    result = llm.invoke([HumanMessage(content=prompt)])
    category = result.content.strip().lower()
    print(f"[classify] → {category}")
    return {"category": category}

def answer_question_node(state: ClassifyState) -> dict:
    print("[answer_question] handling a question...")
    result = llm.invoke([HumanMessage(content=state["user_input"])])
    return {"response": f"📖 Answer: {result.content}"}

def execute_task_node(state: ClassifyState) -> dict:
    print("[execute_task] handling a task...")
    result = llm.invoke([HumanMessage(
        content=f"Complete this task and return the result: {state['user_input']}"
    )])
    return {"response": f"✅ Task result: {result.content}"}

def fallback_node(state: ClassifyState) -> dict:
    print("[fallback] unrecognised input")
    return {"response": "🤷 I'm not sure how to handle that. Try asking a question or giving me a task!"}

# ── Router function ───────────────────────────────────────────────────────

def route_by_category(state: ClassifyState) -> Literal["answer_question", "execute_task", "fallback"]:
    """This function decides which node to go to next"""
    if state["category"] == "question":
        return "answer_question"
    elif state["category"] == "task":
        return "execute_task"
    else:
        return "fallback"

# ── Build graph ───────────────────────────────────────────────────────────

g = StateGraph(ClassifyState)

g.add_node("classify",        classify_node)
g.add_node("answer_question", answer_question_node)
g.add_node("execute_task",    execute_task_node)
g.add_node("fallback",        fallback_node)

g.set_entry_point("classify")

# Conditional edge: after classify, call route_by_category to pick next node
g.add_conditional_edges(
    "classify",
    route_by_category,
    {
        "answer_question": "answer_question",
        "execute_task":    "execute_task",
        "fallback":        "fallback",
    }
)

g.add_edge("answer_question", END)
g.add_edge("execute_task",    END)
g.add_edge("fallback",        END)

graph = g.compile()

# ── Test ──────────────────────────────────────────────────────────────────

inputs = [
    "What is the capital of France?",
    "Write me a Python function to reverse a string",
    "Purple monkey dishwasher",
]

for user_input in inputs:
    print(f"\n{'='*50}")
    print(f"Input: {user_input}")
    result = graph.invoke({"user_input": user_input, "category": "", "response": ""})
    print(result["response"])
