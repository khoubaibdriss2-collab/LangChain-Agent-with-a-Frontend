"""
LangChain Agent with a Frontend

This single file contains:
1. A LangChain agent
2. A LangServe REST API backend
3. A Gradio frontend connected to the backend

Run:
    python "LangChain Agent with a Frontend.py"

Backend:
    http://localhost:8000/agent/invoke

Frontend:
    http://localhost:7860
"""

import argparse
import ast
import operator
import os
import threading
import time
from pathlib import Path

import gradio as gr
import requests
import uvicorn
from fastapi import FastAPI
from langchain.agents import create_agent
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langserve import add_routes


GROQ_MODEL = "llama-3.3-70b-versatile"
API_URL = "http://localhost:8000/agent/invoke"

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


def safe_eval_math(expression):
    node = ast.parse(expression, mode="eval").body
    return evaluate_node(node)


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


def create_langchain_agent():
    os.environ.setdefault("GROQ_API_KEY", load_groq_key())

    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0.1,
    )

    tools = [calculator, text_statistics]

    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are a helpful LangChain agent. Use tools when they are useful. "
            "Answer clearly and keep the final response concise."
        ),
    )


agent_graph = create_langchain_agent()


def invoke_agent(data):
    user_input = data.get("input", "")
    result = agent_graph.invoke(
        {"messages": [{"role": "user", "content": user_input}]}
    )
    final_message = result["messages"][-1]
    return {"output": final_message.content}


agent_api = RunnableLambda(invoke_agent)

api_app = FastAPI(
    title="LangChain Agent API",
    version="1.0",
    description="A LangChain agent served with LangServe.",
)

add_routes(api_app, agent_api, path="/agent")


def chat_with_agent(user_input):
    if not user_input.strip():
        return "Please enter a question."

    payload = {"input": {"input": user_input}}

    try:
        response = requests.post(API_URL, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        output = data.get("output", {})

        if isinstance(output, dict):
            return output.get("output", "No output returned.")

        return str(output)
    except requests.RequestException as exc:
        return f"Could not reach the LangServe backend: {exc}"


def create_frontend():
    return gr.Interface(
        fn=chat_with_agent,
        inputs=gr.Textbox(lines=3, placeholder="Ask the LangChain agent anything..."),
        outputs=gr.Textbox(label="Agent response"),
        title="LangChain Agent with a Frontend",
        description="A Gradio UI connected to a LangChain agent served by LangServe.",
    )


def run_backend():
    uvicorn.run(api_app, host="0.0.0.0", port=8000)


def run_frontend():
    demo = create_frontend()
    demo.launch(server_name="0.0.0.0", server_port=7860)


def run_full_app():
    backend_thread = threading.Thread(target=run_backend, daemon=True)
    backend_thread.start()
    time.sleep(2)
    run_frontend()


def parse_args():
    parser = argparse.ArgumentParser(description="LangChain agent with LangServe and Gradio.")
    parser.add_argument(
        "--mode",
        choices=["full", "backend", "frontend"],
        default="full",
        help="Run backend only, frontend only, or both together.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "backend":
        run_backend()
    elif args.mode == "frontend":
        run_frontend()
    else:
        run_full_app()
