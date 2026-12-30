import json
import os
from flask import Flask, Response, render_template, request, stream_with_context
from groq import Groq

app = Flask(__name__)

MODEL_NAME = "openai/gpt-oss-20b"
SYSTEM_PROMPT = {
    "role": "system",
    "content": "You are Gouri's GPT, a helpful, friendly, and concise AI assistant.",
}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    raw_messages = data.get("messages", [])

    clean_messages = [SYSTEM_PROMPT]
    for msg in raw_messages:
        role = msg.get("role")
        content = msg.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            clean_messages.append({"role": role, "content": content})

    if len(clean_messages) == 1:
        return {"error": "No valid messages provided."}, 400

    api_key = os.environ.get("GROQ_API_KEY")

    def generate():
        if not api_key:
            error_chunk = json.dumps({"error": "GROQ_API_KEY environment variable is not set."})
            yield f"data: {error_chunk}\n\n"
            yield "data: [DONE]\n\n"
            return

        client = Groq(api_key=api_key)

        try:
            completion_stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=clean_messages,
                stream=True,
            )

            for part in completion_stream:
                if part.choices:
                    delta = part.choices[0].delta
                    if delta and delta.content:
                        chunk = json.dumps({"content": delta.content})
                        yield f"data: {chunk}\n\n"

        except Exception as exc:
            error_chunk = json.dumps({"error": f"Error: {str(exc)}"})
            yield f"data: {error_chunk}\n\n"

        yield "data: [DONE]\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
