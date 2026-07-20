# Nimbus — a fully local RAG chatbot

A retrieval-augmented chatbot that answers questions using only the documents
you give it. No API keys, no external AI service — embeddings and text
generation both run locally with open-source models.

**Stack**
- Backend: FastAPI + sentence-transformers (`all-MiniLM-L6-v2`) for retrieval,
  `google/flan-t5-small` for generation, all CPU-only.
- Frontend: single static HTML page (Tailwind via CDN), pastel-glassmorphism UI.
- Storage: in-memory vector store (resets on restart — see "Notes" below).

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000 — upload a PDF/TXT file or paste text on the left,
then ask questions in the chat panel.

The first request that touches the models will take a little longer while
they download from Hugging Face (~200–400MB total) and load into memory.

## Deploy on Render

1. Push this folder to a GitHub repo.
2. In Render: **New → Blueprint**, point it at the repo — `render.yaml` is
   already set up (Python env, build/start commands, health check).
   - Or manually: **New → Web Service**, build command
     `pip install -r requirements.txt`, start command
     `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
3. Use at least the **Starter** plan. The embedding + generation models need
   roughly 600MB–1GB of RAM once loaded; Render's free 512MB tier will likely
   OOM.
4. Deploy — first boot downloads the models, so the initial health check may
   take a couple of minutes.

No environment variables or API keys are required.

## Notes & limitations

- **Ephemeral storage**: documents live in memory for the life of the
  process. A redeploy or restart clears the knowledge base. For persistence,
  swap the in-memory store in `app/rag_engine.py` for something like
  Postgres + pgvector, Chroma, or Render Disks.
- **Single shared knowledge base**: this is a demo-scale app — all users see
  the same document set. Add auth/session scoping for multi-tenant use.
- **Model quality**: `flan-t5-small` is small and fast so it runs happily on
  a CPU-only web dyno, but it's not as fluent as a hosted LLM. Swap
  `GEN_MODEL_NAME` in `app/rag_engine.py` for a larger local model (e.g.
  `google/flan-t5-base`) if your instance has the RAM, or point the pipeline
  at a hosted API if you'd rather trade "free" for better answers.

## Project structure

```
rag-chatbot/
├── app/
│   ├── main.py          # FastAPI routes
│   ├── rag_engine.py     # chunking, embeddings, retrieval, generation
│   └── static/
│       └── index.html    # frontend (Tailwind CDN, vanilla JS)
├── requirements.txt
├── render.yaml
└── README.md
```
