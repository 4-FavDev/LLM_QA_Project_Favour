# LLM_QA_CLI.py
"""
Python CLI for the LLM Q&A Project.
Usage: python LLM_QA_CLI.py
"""

import re
import os
from dotenv import load_dotenv

# Google GenAI SDK
from google import genai

load_dotenv()  # loads .env in project root

GEMINI_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_KEY:
    print("ERROR: GEMINI_API_KEY not found in environment. Put it in a .env file.")
    exit(1)

# Create a client (the client picks up key from env if you don't pass it,
# but we pass it explicitly for clarity)
client = genai.Client(api_key=GEMINI_KEY)


def preprocess(text: str) -> dict:
    """Lowercase, remove punctuation, and tokenize (simple whitespace split)."""
    text_clean = text.lower().strip()
    # remove punctuation (keep simple letters and numbers and spaces)
    text_clean = re.sub(r"[^\w\s]", "", text_clean)
    tokens = text_clean.split()
    return {"processed": text_clean, "tokens": tokens}


def build_prompt(processed_text: str) -> str:
    """Construct a prompt to send to the LLM"""
    prompt = (
        "You are an assistant that answers technical questions clearly and concisely.\n\n"
        f"User question (preprocessed): {processed_text}\n\n"
        "Provide a helpful, well-structured answer. If the question is ambiguous, ask for a clarification."
    )
    return prompt


def ask_gemini(prompt: str, model: str = "gemini-2.5-flash") -> str:
    """Call Gemini (via google-genai) and return plain text."""
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text or ""


def main():
    print("LLM_QA_CLI — Ask a question (type 'exit' to quit)\n")
    while True:
        user_q = input("Question: ").strip()
        if not user_q:
            print("Please enter a question (or 'exit').")
            continue
        if user_q.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        pre = preprocess(user_q)
        processed_text = pre["processed"]
        print(f"\nProcessed question: {processed_text}")
        print(f"Tokens ({len(pre['tokens'])}): {pre['tokens']}\n")

        prompt = build_prompt(processed_text)
        print("Sending to Gemini... (may take a moment)\n")

        try:
            answer = ask_gemini(prompt)
            print("=== AI ANSWER ===\n")
            print(answer)
            print("\n=================\n")
        except Exception as e:
            print("Error calling Gemini API:", str(e))


if __name__ == "__main__":
    main()
