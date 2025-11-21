# app.py
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
import os
import re
from google import genai

load_dotenv()

GEMINI_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_KEY:
    raise RuntimeError("GEMINI_API_KEY missing in environment (.env)")

# Create client (explicitly pass API key for clarity)
client = genai.Client(api_key=GEMINI_KEY)

app = Flask(__name__, static_folder="static", template_folder="templates")


def preprocess(text: str) -> dict:
    text_clean = text.lower().strip()
    text_clean = re.sub(r"[^\w\s]", "", text_clean)
    tokens = text_clean.split()
    return {"processed": text_clean, "tokens": tokens}


def build_prompt(processed_text: str) -> str:
    prompt = (
        "You are an assistant that answers questions clearly and concisely.\n\n"
        f"User question (preprocessed): {processed_text}\n\n"
        "Provide a helpful and short answer."
    )
    return prompt


def ask_gemini(prompt: str, model: str = "gemini-2.5-flash") -> str:
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text or ""


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = data.get("question", "")
    if not question or not question.strip():
        return jsonify({"processed_question": "", "answer": "Please provide a question."}), 400

    pre = preprocess(question)
    processed_question = pre["processed"]
    prompt = build_prompt(processed_question)

    try:
        answer = ask_gemini(prompt)
        return jsonify({"processed_question": processed_question, "answer": answer})
    except Exception as e:
        # return a helpful error to the frontend
        return jsonify({"processed_question": processed_question, "answer": f"Gemini API Error: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=int(os.getenv("PORT", "5000")))
