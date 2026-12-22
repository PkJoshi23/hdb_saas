"""Run this whenever files in app/data/hdb_docs/ change.

Usage (from backend/):
    .venv\\Scripts\\python.exe scripts\\build_index.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.pipeline import build_index  # noqa: E402

if __name__ == "__main__":
    n_chunks = build_index()
    print(f"Indexed {n_chunks} chunks.")
