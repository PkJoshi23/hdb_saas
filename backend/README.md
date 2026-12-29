---
title: HDB SaaS Backend
emoji: 🏠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

FastAPI backend for the HDB SaaS app: price prediction + policy RAG. Not a UI - call its JSON endpoints directly (see `app/main.py`).

## Deploying to Google Cloud Run

The Dockerfile above runs as-is on Cloud Run. From this `backend/` folder, with the
[gcloud CLI](https://cloud.google.com/sdk/docs/install) installed and logged in:

```powershell
gcloud run deploy hdb-saas-backend `
  --source . `
  --region asia-southeast1 `
  --memory 2Gi `
  --cpu 1 `
  --min-instances 0 `
  --max-instances 1 `
  --allow-unauthenticated `
  --set-env-vars "ALLOWED_ORIGIN_REGEX=https://your-app\.vercel\.app" `
  --set-env-vars "API_SHARED_KEY=your-shared-secret" `
  --set-env-vars "GEMINI_API_KEY=...,GROQ_API_KEY=...,DEEPSEEK_API_KEY=...,ONEMAP_EMAIL=...,ONEMAP_PASSWORD=..."
```

Notes:

- `--memory 2Gi`: the image bundles `sentence-transformers` (torch) + `faiss` + `lightgbm`
  + `langgraph`, which together exceed Cloud Run's 512MiB default - and even 1GiB, measured
  at ~1033MiB used once a real `/ask` request runs all of them together - without an
  out-of-memory kill.
- The base image needs `libgomp1` installed (see the Dockerfile) for `lightgbm` to import at
  all - without it, loading the price model crashes with
  `OSError: libgomp.so.1: cannot open shared object file`.
- `--min-instances 0` keeps this on Cloud Run's always-free tier (the service scales to
  zero and costs nothing while idle), at the cost of a slow (15-30s) first request after
  any idle period while the embedding model and indexes reload - see `_warm_up_blocking()`
  in `app/main.py`. Set `--min-instances 1` instead (a small monthly cost) if that
  first-request lag is a problem.
- `ALLOWED_ORIGIN_REGEX` must match your deployed Vercel URL (escape the dot as `\.`), or
  the browser will block the frontend's requests as a CORS failure. Update it again if you
  later attach a custom domain in Vercel.
- `API_SHARED_KEY` is optional (see `app/main.py`'s `require_api_key`) but strongly
  recommended once the backend is public - set the same value as `NEXT_PUBLIC_API_KEY` in
  the frontend's Vercel project settings.
- After deploying, `gcloud run deploy` prints a `*.run.app` URL - set that as
  `NEXT_PUBLIC_API_URL` in the frontend's Vercel project settings.
