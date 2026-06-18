"""
Simple LangChain agent.

This agent uses Groq's Llama model and two local tools:
1. calculator: solves simple math expressions
2. text_statistics: counts characters and words
"""

import ast
import operator
import os
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langchain_groq import ChatGroq


GROQ_MODEL = "llama-3.3-70b-versatile"

ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def load_groq_key():
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if api_key.startswith("gsk_"):
        return api_key

    key_file = Path("api_key.txt")
    if key_file.exists():
        api_key = key_file.read_text(encoding="utf-8").strip()
        if api_key.startswith("gsk_"):
            return api_key

    parent_key_file = Path("..") / "api_key.txt"
    if parent_key_file.exists():
        api_key = parent_key_file.read_text(encoding="utf-8").strip()
        if api_key.startswith("gsk_"):
            return api_key

    raise ValueError("Missing Groq API key. Set GROQ_API_KEY or put a gsk_ key in api_key.txt.")


def safe_eval_math(expression):
    node = ast.parse(expression, mode="eval").body
    return evaluate_node(node)


def evaluate_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_OPERATORS:
        left = evaluate_node(node.left)
        right = evaluate_node(node.right)
        return ALLOWED_OPERATORS[type(node.op)](left, right)

    if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_OPERATORS:
        value = evaluate_node(node.operand)
        return ALLOWED_OPERATORS[type(node.op)](value)

    raise ValueError("Only simple arithmetic is allowed.")


@tool
def calculator(expression: str) -> str:
    """Calculate a simple arithmetic expression, such as 25 * 4 + 10."""
    try:
        return str(safe_eval_math(expression))
    except Exception as exc:
        return f"Calculator error: {exc}"


@tool
def text_statistics(text: str) -> str:
    """Count the words and characters in a piece of text."""
    words = text.split()
    return f"Words: {len(words)}. Characters: {len(text)}."


os.environ.setdefault("GROQ_API_KEY", load_groq_key())

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0.1,
)

tools = [calculator, text_statistics]

agent_graph = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a helpful LangChain agent. Use tools when they are useful. "
        "Answer clearly and keep the final response concise."
    ),
)


def invoke_agent(data):
    user_input = data.get("input", "")
    result = agent_graph.invoke(
        {"messages": [{"role": "user", "content": user_input}]}
    )
    final_message = result["messages"][-1]
    return {"output": final_message.content}


agent = RunnableLambda(invoke_agent)
