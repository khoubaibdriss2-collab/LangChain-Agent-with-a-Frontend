"""
Gradio frontend for the LangServe agent.

Run the backend first:
    python server.py

Then run this frontend:
    python app.py
"""

import requests
import gradio as gr


API_URL = "http://localhost:8000/agent/invoke"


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


demo = gr.Interface(
    fn=chat_with_agent,
    inputs=gr.Textbox(lines=3, placeholder="Ask the LangChain agent anything..."),
    outputs=gr.Textbox(label="Agent response"),
    title="LangChain Agent with a Frontend",
    description="A Gradio UI connected to a LangChain agent served by LangServe.",
)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
