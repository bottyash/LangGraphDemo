import os, json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.prebuilt import tool_node

load_dotenv()

# Tools

llm = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model="llama-3.1-8b-instant")
load_dotenv()


class AgentState(TypedDict):
    goal: str
    tasks: List[str]
    results: List[str]
    critique: str
    approved: bool
    iterations: int

search = DuckDuckGoSearchRun()

def planner(state: AgentState):
    system = """
    You are a planning agent. Break down the user's goal into smaller at most 5 concrete, actionable tasks. Respond only with a valid JSON array of strings. No preamble, no markdown.
    """
    messages = [
        SystemMessage(content=system),
        HumanMessage(content=f"Goal: {state['goal']}")
    ]
    response = llm.invoke(messages).content.strip()

    try:
        clean = response.replace('```json', '').replace('```', '').strip()
        tasks = json.loads(clean)
    except json.JSONDecodeError:
        tasks = [response]

    print(f"\n[Planner] Generated {len(tasks)} tasks:")
    for i, t in enumerate(tasks):
        print(f"  {i+1}. {t}")

    return{**state, "tasks": tasks}
    