import json
import os
from flask import Flask, Response, render_template, request, stream_with_context
from groq import Groq

app = Flask(__name__)

MODEL_NAME = "openai/gpt-oss-20b"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return {"error": "GROQ_API_KEY environment variable is not set."}, 500

    data = request.get_json(silent=True) or {}
    messages = data.get("messages", [])
    if not messages or not isinstance(messages, list):
        return {"error": "Please provide a valid list of messages."}, 400

    def generate():
        client = Groq(api_key=api_key)
        conversation = [
            {"role": "system", "content": "You are a helpful, friendly AI assistant."}
        ] + messages

        try:
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=conversation,
                stream=True,
            )

            for chunk in stream:
                content = chunk.choices[0].delta.content
                if content:
                    yield f"data: {json.dumps({'content': content})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        finally:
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
    app.run(host="0.0.0.0", port=port, debug=False)