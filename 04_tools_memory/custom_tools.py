"""
Segment 06 — Custom Tools with @tool decorator
================================================
Students build their own tools and give them to an agent.

Run: python custom_tools.py
"""
import random
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

load_dotenv()

# ── Define custom tools ───────────────────────────────────────────────────
# The docstring is the tool description the LLM reads to decide when to use it.

@tool
def get_word_count(text: str) -> int:
    """Count the number of words in a given text string."""
    return len(text.split())

@tool
def get_reading_time(word_count: int) -> str:
    """Estimate reading time for an article given its word count.
    Assumes average adult reading speed of 238 words per minute."""
    minutes = round(word_count / 238, 1)
    if minutes < 1:
        return "Less than 1 minute"
    return f"About {minutes} minutes"

@tool
def generate_seo_keywords(topic: str) -> list[str]:
    """Generate a list of 5 SEO-friendly keywords for a given blog topic."""
    # In real life this would call an API — here we simulate it
    base = topic.lower().replace(" ", "-")
    keywords = [
        f"what-is-{base}",
        f"{base}-tutorial",
        f"{base}-for-beginners",
        f"learn-{base}",
        f"{base}-2025",
    ]
    return keywords

# ── Create a ReAct agent with these tools ────────────────────────────────

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
tools = [get_word_count, get_reading_time, generate_seo_keywords]

# create_react_agent is a shortcut for the ReAct graph pattern
agent = create_react_agent(model=llm, tools=tools)

# ── Test ──────────────────────────────────────────────────────────────────

sample_post = """
LangGraph makes it easy to build multi-agent AI systems. 
Unlike simple LLM calls, agents can loop, use tools, and 
collaborate with other agents to complete complex tasks.
"""

queries = [
    f"Analyse this blog post draft and tell me: word count, estimated reading time, and good SEO keywords for the topic 'LangGraph agents'.\n\nPost: {sample_post}",
    "If a blog post has 500 words, how long will it take to read?",
]

for query in queries:
    print(f"\n{'='*60}")
    print(f"Query: {query[:80]}...")
    result = agent.invoke({"messages": [("human", query)]})
    print(f"Agent: {result['messages'][-1].content}")
