# HDB SaaS — Resale Price Estimator + Policy Q&A

A chat app for anyone buying an HDB resale flat in Singapore. Just type a plain question —
"what's a 4-room in Yishun worth?" or "what grants can I claim?" — and it answers right there,
in the chat. You can even ask both in the same message.

## What it does, in plain words

- **Tells you what a flat is probably worth.** Give it the postal code, flat type, and floor,
  and it gives you a price range. Missing a detail like the floor size or lease left? It fills
  that in using typical numbers for that block, so you don't need every field to get an answer.
- **Answers questions about HDB grants and rules.** Ask about eligibility, grants, or the
  buying process, and it answers from HDB's own official pages — and shows you which page the
  answer came from. If HDB's pages genuinely don't cover your question, it says so honestly and
  does a quick web search instead, clearly marked as "not official HDB information."
- **Remembers what you already told it.** It's a real conversation, not a form. Ask about one
  flat, then say "what about Yishun instead?" and it reuses the flat type, size, and lease you
  already gave — you don't have to repeat yourself.
- **Only asks for what it's missing.** If it needs one more detail to give you a price, it asks
  for just that one thing instead of making you fill out a whole form from scratch.

*(Everything below this point is the technical write-up, for developers building or reviewing
the code.)*

## Demo
https://github.com/user-attachments/assets/20dd7684-b08c-4eb3-80d1-c1341a2268f4

*(33s walkthrough: a natural-language question, the missing-field interrupt, the pre-filled
confirmation step, the price + source-cited policy answer, and the architecture behind it.)*

## Project description

### What it does

- **ML price estimate** — predicts a resale price from a LightGBM model trained in Databricks
  (`app/ml/predictor.py`), given a postal code, flat type and storey. Missing optional fields
  (floor area, remaining lease, flat model) are filled in from the training data's own
  postal-code table; an unrecognized postal code is geocoded on the fly via OneMap and matched
  to the nearest known block instead of failing outright.
- **RAG policy Q&A** — answers questions about HDB grants, eligibility and procedures, grounded
  in official HDB documents that are ingested, chunked and embedded into a local vector index
  (`app/rag/ingest.py` + `app/rag/index.py`). A question the local docs genuinely don't cover falls back to a free,
  no-signup web search, clearly labeled in the UI as not official HDB information.
- **Orchestration** — a LangGraph graph (`app/orchestration/graph.py`) reads the question *and*
  the conversation so far, classifies it, routes it to the price tool, the policy tool, or both,
  and — if the price estimator is missing a required field — pauses mid-graph with LangGraph's
  `interrupt()` to ask for just that one field before finishing, instead of re-asking everything.
- **Multi-turn chat, not a search box** — the backend sees the whole conversation on every
  question, so a follow-up like "what about Yishun instead?" reuses the flat type, size and
  lease already given rather than starting over.

### Why these technologies

- **FastAPI + Next.js (App Router)**, one page, no database. There are no user accounts and
  nothing that needs to survive a restart — the price model and vector index are files loaded
  once at startup, and the chat history lives in the browser and is resent with each request, so
  the backend stays stateless and simple on purpose.
- **LangGraph for orchestration**, rather than a bigger agent framework, because the actual
  control flow needed is small and specific: classify → maybe pause for one missing field →
  call one or two tools → answer. `interrupt()` gives a clean pause/resume primitive for the
  "I need one more field" case without hand-rolling a state machine.
- **Local embeddings (`BAAI/bge-small-en-v1.5`) + FAISS/BM25**, not a managed vector DB, because
  the corpus is a fixed set of downloaded HDB policy pages, not a live/growing dataset — a local
  index rebuilt by `scripts/build_index.py` is simpler to run and free to host.
- **Three LLM providers with a priority fallback (Gemini → Groq → DeepSeek)**
  (`app/llm/client.py`), not one. Every free tier has a cap — Groq's is 100 requests/day, hit
  repeatedly in testing — so the app tries the next provider instead of failing the request when
  one is exhausted or down.
- **DuckDuckGo web search (`ddgs`) as the RAG fallback**, not a paid search API, to keep the
  whole stack free to run. It's a known trade-off: free and no-signup, but less reliable than a
  paid option like Tavily, which the code is structured to swap in if that turns out to matter.
- **OneMap for geocoding**, Singapore's own free government geocoding API, instead of a general
  paid geocoder — it's free, accurate for Singapore addresses specifically, and needs only an
  email/password, not a billed API key.

### Challenges faced

- **Deciding when retrieved context actually answers the question.** A plain similarity-score
  cutoff on the retrieved chunks wasn't reliable — unrelated questions still scored high just by
  sharing "Singapore housing" vocabulary with the corpus. The fix was to have the generation LLM
  return a structured, explicit "did the context answer this?" judgment and branch on *that*,
  rather than trusting a distance threshold.
- **A single-process, no-database deployment still needed real safety rails.** With no accounts
  and no DB, protecting LLM/geocoding quota from abuse had to work without either: a shared API
  key gates the paid-quota endpoints (not real auth — a client-side secret is visible to anyone
  inspecting the deployed site's network tab, which is an accepted, explicitly-documented limit,
  not an oversight), and a per-IP rate limiter catches a traffic spike before it burns a whole
  day's free-tier quota. Both are explicitly scoped to "good enough for a single-process app with
  no logins," not "secure against a determined attacker."
- **Cold-start latency.** Importing `sentence_transformers` alone measured ~40s on this machine
  before the embedding model even loads, because it pulls in `torch`. Paying that on a user's
  first request would make the first real question in a session look like the app had hung, so
  it's paid once, synchronously, at server startup instead — the server doesn't report itself
  "up" until it's actually warm.
- **Keeping conversational memory cheap.** Reusing fields from earlier turns ("what about Yishun
  instead?") needed the classifier to see history, but passing the whole raw chat transcript to
  every tool call would re-litigate every follow-up through an LLM. Instead only the classify
  step reads history, extracts any ML fields already stated, and rewrites the latest message into
  a standalone question for policy search — downstream tools stay oblivious to multi-turn state.
- **No git history, no CI, when the eval harness needed one.** The RAG eval harness's
  regression check was meant to run in CI "on pipeline/doc changes," but at the time this project
  had no `.git` directory and no CI runner at all. It shipped instead as a manual
  `--check-regression` command a developer runs before/after touching the pipeline or the docs —
  the same hook a CI step would call later, once there's a CI to call it from.

## Architecture

![Architecture diagram](docs/media/architecture.svg)

<sub>Source: [`docs/media/architecture.mmd`](docs/media/architecture.mmd) (Mermaid) — rebuild the image after editing it with
`npx @mermaid-js/mermaid-cli -i docs/media/architecture.mmd -o docs/media/architecture.svg -b white --scale 2`.</sub>

```
frontend/   Next.js (App Router) — "Flat Check" UI, calls the backend API
  src/app/            page + layout, fonts, theme tokens
  src/components/     Chat - multi-turn chat log, missing-field prompts, results
  src/lib/            api client
backend/    Python FastAPI — ML inference + RAG + orchestration, single service
  app/ml/             wraps the trained .pkl price model; options.py has dropdown values
  app/rag/            Docling ingestion -> local embeddings -> LLM generation
  app/llm/            multi-provider chat-completion client (Gemini -> Groq -> DeepSeek)
  app/orchestration/  LangGraph graph: classify (history-aware) -> gather missing fields
                       (interrupt) -> predict price -> answer policy
  app/data/
    model/        hdb_price_model.pkl - the trained price model
    hdb_docs/     put downloaded HDB policy HTML files here
    index/        generated vector index (build_index output)
  scripts/build_index.py   rebuild the index after changing hdb_docs/
```

No database - the vector index and model file are local, loaded at startup. The
orchestration graph's in-progress state (for the pause/resume flow) lives in a
SQLite-backed LangGraph checkpointer (`app/data/sessions/orchestration_checkpoints.sqlite`),
so a paused thread survives a backend restart instead of being lost.
The conversation itself isn't stored server-side either: the frontend keeps the
chat log in memory and resends it (as plain role/content text) with each question,
so the backend stays stateless across turns and a page reload starts a fresh chat.

- Embeddings: `BAAI/bge-small-en-v1.5` (local, free, via sentence-transformers)
- Generation: multi-provider with priority fallback — Gemini, then Groq
  (`openai/gpt-oss-120b` — Groq's Llama models now require an Enterprise plan), then DeepSeek —
  see `backend/app/llm/client.py`. Each provider's SDK client is built once per process and
  reused, not rebuilt per request.
- Web fallback: the RAG step asks the model to say, via structured JSON, whether the retrieved
  HDB context actually answers the question (a plain similarity-score cutoff wasn't reliable -
  unrelated questions still scored high on shared "Singapore housing" vocabulary). If not, it
  falls back to a free, no-signup DuckDuckGo search (`ddgs` package) and answers from that
  instead, clearly flagged in the UI as not from HDB directly.
- Orchestration: LangGraph, `app/orchestration/graph.py` — uses the same LLM client to classify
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

