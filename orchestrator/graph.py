import os
import json
import asyncio
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END, START
from langchain_google_vertexai import ChatVertexAI
from langchain_mcp_adapters.client import MultiServerMCPClient

from state import State

load_dotenv()

# LLM
llm = ChatVertexAI(
    model_name=os.getenv('MODEL_NAME'), temperature=0
)

# MCP Tools loader
async def _init_tools():
    client = MultiServerMCPClient(
        {
            "ats_tools": {
                "transport": "http",
                "url": os.getenv('MCP_URL')
            }
        }
    )
    tools = await client.get_tools()
    return { t.name: t for t in tools }


TOOLS = asyncio.run(_init_tools())

def _tool(name:str):
    if name not in TOOLS:
        raise RuntimeError(f"MCP tool not found: {name}. Available tools {list(TOOLS)}")
    return TOOLS[name]

# Node 1: Resume parse
def parse_resume_node(state: State) -> State:
    state["profile"] = _tool("parse_resume").invoke({"resume_text": state["resume_text"]})
    return state


# Node 2 JD Parse
def parse_jd_node(state:State) -> State:
    state["jd_profile"] = _tool("parse_jd").invoke({"job_description": state["job_description"]})
    return state

