"""
Segment 03 — LangGraph Fundamentals
Build a trivial 2-node graph to understand state flow.

Run: python 01_basic_graph.py
"""
from typing import TypedDict
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

load_dotenv()

# ── 1. Define state schema ─────────────────────────────────────────────────
# State is a TypedDict — it's just a Python dict with type hints.
# Every node reads from state and returns a partial update.

class MyState(TypedDict):
    message: str
    processed: str

# ── 2. Define nodes (plain Python functions) ──────────────────────────────

def greet_node(state: MyState) -> dict:
    """Node 1: adds a greeting prefix to the message"""
    print(f"[greet_node] Input: {state['message']}")
    return {"processed": f"Hello! You said: {state['message']}"}

def capitalise_node(state: MyState) -> dict:
    """Node 2: capitalises the processed text"""
    print(f"[capitalise_node] Input: {state['processed']}")
    return {"processed": state["processed"].upper()}

# ── 3. Build the graph ────────────────────────────────────────────────────

graph_builder = StateGraph(MyState)

graph_builder.add_node("greet",      greet_node)
graph_builder.add_node("capitalise", capitalise_node)

graph_builder.set_entry_point("greet")           # where execution starts
graph_builder.add_edge("greet", "capitalise")    # greet → capitalise
graph_builder.add_edge("capitalise", END)         # capitalise → done

graph = graph_builder.compile()

# ── 4. Run it ─────────────────────────────────────────────────────────────

result = graph.invoke({"message": "langgraph is cool", "processed": ""})
print(f"\nFinal state: {result}")

# ── 5. Visualise (works in Jupyter/Colab) ────────────────────────────────
# from IPython.display import Image, display
# display(Image(graph.get_graph().draw_mermaid_png()))
