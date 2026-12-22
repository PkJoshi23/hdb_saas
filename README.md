# HDB SaaS — Resale Price Estimator + Policy Q&A

A hybrid ML + RAG platform for HDB resale flats, asked as one free-text question:
- **ML**: predicts a resale price estimate from a trained model (your `.pkl`, from Databricks).
- **RAG**: answers questions about HDB policies (grants, eligibility, procedures) grounded in official HDB documents, with a free DuckDuckGo web-search fallback (clearly labeled, not presented as official HDB info) for anything the local docs don't cover.
- **Orchestration**: a LangGraph graph classifies each question, routes it to either or both
  tools, and - if the price estimator is missing a field (e.g. flat type) - pauses with
  LangGraph's `interrupt()` and asks for just that field before finishing.
- **Chat**: a multi-turn chat UI, not a one-shot search box - the backend sees the whole
  conversation on each question, so a follow-up like "what about Yishun instead?" reuses
  details already given (flat type, size, lease) without re-asking for them.

## Architecture

```
frontend/   Next.js (App Router) — "Flat Check" UI, calls the backend API
  src/app/            page + layout, fonts, theme tokens
  src/components/     Chat - multi-turn chat log, missing-field prompts, results
  src/lib/            api client
backend/    Python FastAPI — ML inference + RAG + orchestration, single service
  app/ml/             wraps the trained .pkl price model; options.py has dropdown values
  app/rag/            Docling ingestion -> local embeddings -> Groq generation
  app/orchestration/  LangGraph graph: classify (history-aware) -> gather missing fields
                       (interrupt) -> predict price -> answer policy
  app/data/
    model/        hdb_price_model.pkl - the trained price model
    hdb_docs/     put downloaded HDB policy HTML files here
    index/        generated vector index (build_index output)
  scripts/build_index.py   rebuild the index after changing hdb_docs/
```

No database - the vector index and model file are local, loaded at startup. The
orchestration graph's in-progress state (for the pause/resume flow) lives in an
in-memory LangGraph checkpointer, so it resets whenever the backend restarts.
The conversation itself isn't stored server-side either: the frontend keeps the
chat log in memory and resends it (as plain role/content text) with each question,
so the backend stays stateless across turns and a page reload starts a fresh chat.

- Embeddings: `BAAI/bge-small-en-v1.5` (local, free, via sentence-transformers)
- Generation: Groq, `openai/gpt-oss-120b` (Groq's Llama models now require an Enterprise plan; this is the current free-tier default — see `backend/app/rag/pipeline.py`)
- Web fallback: the RAG step asks the model to say, via structured JSON, whether the retrieved
  HDB context actually answers the question (a plain similarity-score cutoff wasn't reliable -
  unrelated questions still scored high on shared "Singapore housing" vocabulary). If not, it
  falls back to a free, no-signup DuckDuckGo search (`ddgs` package) and answers from that
  instead, clearly flagged in the UI as not from HDB directly.
- Orchestration: LangGraph, `app/orchestration/graph.py` — uses the same Groq model to classify
  intent and extract any ML fields already stated in the question, given the conversation so
  far, and to rewrite the latest message into a standalone question for the policy search (so
  "what grants could I claim?" after a Tampines question resolves to a self-contained question
  rather than being searched for literally)

## Backend setup

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-orchestration.txt
uvicorn app.main:app --reload --port 8000
```

Put `GROQ_API_KEY=...` in `backend/.env` (never committed - already in `.gitignore`).
Also put `ONEMAP_EMAIL=...` / `ONEMAP_PASSWORD=...` there (a free account at
https://www.onemap.gov.sg/apidocs/) - the price estimator uses it to geocode a postal
code our sales data doesn't have, so it can still find the nearest priced block
(see `app/ml/onemap.py`). Without it, pricing an unrecognized postal code fails
with a clear error instead of guessing.
If port 8000 is already in use on your machine, run on another port (e.g. `--port 8010`)
and update `NEXT_PUBLIC_API_URL` below to match - the backend's CORS is open to any
`localhost` port, so this is the only place the port needs to be kept in sync.

## Frontend setup

```powershell
cd frontend
npm install
npm run dev
```

Set the backend URL in `frontend/.env.local`:

```
NEXT_PUBLIC_API_URL=http://localhost:8000
```

## Status

- [x] Repo scaffold (frontend + backend skeleton)
- [x] ML serving: `app/ml/predictor.py` wraps the real `hdb_price_model.pkl` (LightGBM,
      trained in Databricks) - takes `postal_code` + `flat_type` + `storey`, looks up the
      block from the model's own postal-code table, fills in any missing optional fields
      (`floor_area_sqm`, `remaining_lease`, `flat_model`) from that block, and falls back to
      the nearest block (<=500m) with a warning when the postal code wasn't in the training
      data - geocoding that postal code itself via OneMap's Search API (`app/ml/onemap.py`)
      unless lat/long were already given. See the standalone reference script at
      `predict_price.py` (repo root) for the same logic with more usage examples.
- [x] RAG ingestion: Docling -> whitespace-normalized chunks -> embeddings -> local FAISS index (run `backend/scripts/build_index.py` after changing `app/data/hdb_docs/`)
- [x] RAG query: retrieval + Groq (`openai/gpt-oss-120b`) generation, verified against real HDB docs
- [x] Web-search fallback: DuckDuckGo (`ddgs`, free/no-signup) used when the model's own
      structured self-assessment says the HDB docs don't answer the question; labeled
      distinctly in the UI. If `ddgs` turns out unreliable in practice, swap in Tavily's
      free tier instead.
- [x] Frontend UI ("Flat Check"): multi-turn chat, verified end-to-end in-browser against the real backend
- [x] Hybrid orchestration: LangGraph routes one question to either or both tools and pauses
      (via `interrupt()`) to collect any missing price-estimator fields, verified for
      policy-only, price-only (complete and missing-fields), and hybrid questions
- [x] Conversational memory: classify step reads the chat history, so follow-ups ("what about
      Yishun instead?") reuse fields already given instead of re-asking for them, verified
      end-to-end in-browser across multi-turn conversations
