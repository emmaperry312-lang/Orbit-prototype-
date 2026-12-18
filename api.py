
import os
from flask import request, jsonify
from openai import OpenAI
from main import app

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

@app.route("/api/chat", methods=["POST"])
def api_chat():
    try:
        data = request.get_json(silent=True) or {}
        message = data.get("message", "").strip()
        history = data.get("history", [])

        if not message:
            return jsonify({"error": "Message is required"}), 400

        conversation = []

        for item in history[-10:]:
            if item.get("role") in ["user", "assistant"]:
                conversation.append({
                    "role": item["role"],
                    "content": str(item.get("content", ""))
                })

        conversation.append({
            "role": "user",
            "content": message
        })

        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            input=conversation
        )

        return jsonify({"reply": response.output_text})

    except Exception:
        return jsonify({
            "error": "Something went wrong. Please try again."
        }), 500
