"""Run once (or after adding new HDB docs) to pre-warm the policy-answer
cache with common FAQ-style questions, so the first real user to ask one of
these gets a cache hit instead of waiting for organic traffic to warm it.

Each question costs one LLM request (Gemini, falling back to Groq then
DeepSeek per app.llm.client), same as a live /ask-policy call, so this
counts against whichever provider's quota answers it - don't run it more
than needed.

Usage (from backend/):
    .venv\\Scripts\\python.exe scripts\\seed_cache.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from app.rag.answering import answer_policy_question  # noqa: E402

# One or two per local doc, phrased the way a user would actually type them.
FAQ_QUESTIONS = [
    "When do I need an HFE letter before buying a resale flat?",
    "What is the CPF housing grant for singles buying a resale flat?",
    "What conditions apply after buying a new flat?",
    "What grants and schemes are available for couples and families buying a resale flat?",
    "What is the income ceiling for couples buying a resale flat?",
    "Should I take a bank loan or an HDB loan for my resale flat?",
    "What are the steps in the resale flat purchase process?",
    "What are the financing options for a resale flat?",
    "What is the process for buying a resale flat?",
    "What are the eligibility conditions for singles buying a resale flat?",
]

if __name__ == "__main__":
    for question in FAQ_QUESTIONS:
        result = answer_policy_question(question)
        status = "cached" if result["source"] == "hdb" else "web fallback (NOT cached)"
        print(f"[{status}] {question}")
