"""
Segment 06 — Tools + Memory
=================================
Extend the writer agent with:
  1. Web search tool (Tavily) so it can research before writing
  2. Conversation memory (MemorySaver) so it remembers past sessions

Run: python tools_and_memory.py
"""
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ── Tools ─────────────────────────────────────────────────────────────────

search_tool = TavilySearchResults(max_results=3)
tools = [search_tool]

# ── LLM with tools bound ──────────────────────────────────────────────────
# .bind_tools() tells the LLM it CAN call these tools
llm_with_tools = ChatGroq(
    model="llama-3.3-70b-versatile", temperature=0
).bind_tools(tools)

# ── State with message history ────────────────────────────────────────────
# Annotated[list, add_messages] = auto-append to message list
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# ── Agent node ────────────────────────────────────────────────────────────

def agent_node(state: AgentState) -> dict:
    """Call the LLM. It may request a tool call or give a final answer."""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# ── Router: should we call a tool or stop? ────────────────────────────────

def should_use_tool(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END

# ── Build the ReAct graph ─────────────────────────────────────────────────
# ReAct = Reason → Act → Observe loop
# agent → [needs tool?] → tools → agent (loop) OR → END

g = StateGraph(AgentState)

g.add_node("agent", agent_node)
g.add_node("tools", ToolNode(tools))   # ToolNode handles tool call execution

g.set_entry_point("agent")
g.add_conditional_edges("agent", should_use_tool, {"tools": "tools", END: END})
g.add_edge("tools", "agent")           # after tool → back to agent

memory = MemorySaver()
graph = g.compile(checkpointer=memory)

# ── Run with memory ───────────────────────────────────────────────────────

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "research-session-1"}}

    print("🔍 Research Agent with Memory + Web Search")
    print("Type 'quit' to exit\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        result = graph.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )

        # The last message is the final AI response
        ai_response = result["messages"][-1]
        print(f"\nAgent: {ai_response.content}\n")
