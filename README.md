# LangChain Agent with a Frontend

This project packages a simple LangChain agent, serves it with LangServe, and connects it to a Gradio frontend.

## Files

- `LangChain Agent with a Frontend.py` contains the full project in one file: agent, backend, and frontend.
- `agent.py` creates the LangChain agent using Groq's `llama-3.3-70b-versatile` model.
- `server.py` serves the agent as a REST API with LangServe.
- `app.py` creates a Gradio frontend that calls the LangServe API.
- `requirements.txt` lists the dependencies.
- `Dockerfile` provides an optional containerized deployment.

## Setup

Install the dependencies:

```bash
pip install -r requirements.txt
```

Set your Groq API key:

```bash
set GROQ_API_KEY=your_groq_key_here
```

On PowerShell:

```powershell
$env:GROQ_API_KEY="your_groq_key_here"
```

You can also place the key in `api_key.txt`.

## Run Everything From One File

```bash
python "LangChain Agent with a Frontend.py"
```

This starts both:

```text
Backend:  http://localhost:8000/agent/invoke
Frontend: http://localhost:7860
```

## Run the Backend

```bash
python server.py
```

The LangServe backend will be available at:

```text
http://localhost:8000/agent/invoke
```

## Run the Frontend

Open a second terminal and run:

```bash
python app.py
```

The Gradio frontend will be available at:

```text
http://localhost:7860
```

## Example Prompts

- `What is 25 * 4 + 10?`
- `Count the words in: LangChain agents can use tools.`
- `Explain what a LangChain agent is in simple terms.`

## Docker

Build the image:

```bash
docker build -t langchain-agent-frontend .
```

Run the backend container:

```bash
docker run -p 8000:8000 -e GROQ_API_KEY=your_groq_key_here langchain-agent-frontend
```

Then run `app.py` locally, or extend the Docker setup to run both services together.
