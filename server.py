"""
Serve the LangChain agent with LangServe.

Run:
    python server.py

Backend URL:
    http://localhost:8000/agent/invoke
"""

import uvicorn
from fastapi import FastAPI
from langserve import add_routes

from agent import agent


app = FastAPI(
    title="LangChain Agent API",
    version="1.0",
    description="A LangChain agent served with LangServe.",
)

add_routes(app, agent, path="/agent")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
