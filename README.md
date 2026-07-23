# Document Q&A Bot

[![tests](https://github.com/YOUR_USERNAME/rag-document-qa-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/YOUR_USERNAME/rag-document-qa-bot/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)

A retrieval-augmented Q&A system over your own documents — hybrid search (dense +
keyword), cross-encoder reranking, conversational follow-ups, streaming answers with
citations, and three ways to use it (CLI, Streamlit chat UI, or a FastAPI backend).

Answers are grounded strictly in the documents you put in `/data` — the bot is told to
say so when it can't find something, rather than making things up, and every answer
cites which source(s) it drew from.

> Replace `YOUR_USERNAME` in the badge URL above with your GitHub username once this is
> pushed, so the tests badge actually links to your Actions runs.
>
> 🔗 **Live demo:** not deployed yet — see [DEPLOY.md](DEPLOY.md) for a 5-minute free
> deployment guide, then swap this line for your actual link.

![Architecture diagram](docs/architecture.svg)

## Why this exists

Most "RAG chatbot" portfolio projects stop at naive top-k vector search. This one is
built the way a production RAG system actually works: hybrid retrieval instead of
vector-search-only, reranking instead of trusting raw similarity scores, multi-turn
memory instead of stateless Q&A, and a real API layer instead of only a notebook demo.

## Highlights

- 🔀 **Hybrid retrieval** — dense (Chroma) + keyword (BM25) search fused with
  Reciprocal Rank Fusion, then reranked with a cross-encoder for precision
- 💬 **Multi-turn memory** — follow-up questions are rewritten into standalone
  queries using conversation history before retrieval
- ⚡ **Token-by-token streaming** — across CLI, Streamlit, and a FastAPI SSE endpoint
- 📎 **Grounded citations** — only sources the model actually cited are shown, not
  everything that was retrieved
- 📴 **Runs fully offline** — Ollama is checked first automatically; falls back to
  Groq/Anthropic/OpenAI/Gemini if it's not running
- 📤 **Upload your own documents** — drag-and-drop a file into the Streamlit UI (or
  `POST /upload`) and it's indexed and searchable immediately
- 📊 **Measured, not just claimed** — `eval/` benchmarks dense-only vs BM25-only vs
  hybrid vs hybrid+rerank on a hand-labeled QA set, with real Hit@k/MRR numbers
- 🔒 **API hardening** — optional API key auth, per-IP rate limiting, and request
  logging on the FastAPI backend
- 🔌 **Provider-agnostic LLM layer** — Groq, Anthropic, OpenAI, or Gemini, picked
  automatically from whichever API key is configured
- 🧪 **Tested** — 20 pytest tests + GitHub Actions CI, runs without needing an API key
- 🐳 **Deployable** — Dockerfile + FastAPI backend + a [deployment guide](DEPLOY.md)
  for a free live demo, not just a local script


## What's new in this version

- **Hybrid retrieval** — dense vector search (Chroma) + BM25 keyword search, fused with
  Reciprocal Rank Fusion, then reranked with a cross-encoder for better top-k precision.
  All local, no extra API calls.
- **Conversational memory** — follow-up questions like *"what about its downsides?"* get
  rewritten into standalone queries using recent chat history before retrieval.
- **Streaming answers** — token-by-token output in the CLI, Streamlit, and the API's
  `/ask/stream` SSE endpoint.
- **Precise citations** — only sources the model actually cited in its answer are shown,
  not just whatever was retrieved.
- **FastAPI backend** (`src/api.py`) — `/ask`, `/ask/stream`, `/reindex`, `/health` — for
  building your own frontend or deploying this as a service. Dockerfile included.
- **Configurable via `.env`** — chunk size/overlap, embedding model, top-k, model IDs per
  provider — nothing is hardcoded.
- **Modernized dependencies** — `langchain-chroma` / `langchain-huggingface` instead of
  the deprecated `langchain_community` equivalents; current model defaults per provider.
- **Test suite** — `pytest` tests for chunking, RRF fusion, and citation filtering that
  run without needing any API key or GPU.

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌────────────────────┐
│  data/*.txt  │────▶│   ingest.py  │────▶│   ChromaDB (local)  │
│  .pdf .docx  │     │  chunk+embed │     │   vectorstore/       │
└─────────────┘     └──────────────┘     └──────────┬──────────┘
                                                       │
                                            ┌──────────▼──────────┐
                     BM25 (in-memory) ◀─────┤   retrieval.py       │
                                            │  hybrid + rerank     │
                                            └──────────┬──────────┘
                                                       │ top-k chunks
                                            ┌──────────▼──────────┐
              memory.py (follow-ups) ──────▶│     query.py         │
                                            │  prompt + LLM call    │
                                            └──────────┬──────────┘
                                                       │
                                  ┌────────────────────┼────────────────────┐
                                  ▼                    ▼                    ▼
                             main.py (CLI)       app.py (Streamlit)    api.py (FastAPI)
```

**LLM backend priority:** Ollama (local, if running) → Groq → Anthropic → OpenAI →
Google Gemini. Ollama is checked first automatically — if you have it running, the
whole pipeline works offline with zero API key. Otherwise, whichever cloud key you
set in `.env` first in that order is used automatically.

## Running fully offline

Retrieval (embeddings + BM25 + reranking) already runs 100% locally once the models
are cached from their first download. The only piece that normally needs the internet
is the LLM call itself — Groq/Anthropic/OpenAI/Gemini are all cloud APIs.

To close that gap, run the LLM locally too with [Ollama](https://ollama.com):

```bash
# one-time setup (needs internet once, to download the model)
ollama pull llama3.2

# leave Ollama running (the desktop app does this automatically,
# or run `ollama serve` in a terminal)
```

That's it — no `.env` changes needed. `query.py` checks for a running Ollama server
first, before any cloud provider, so as long as it's up, the bot answers questions
with no network access at all. Swap `llama3.2` for any other Ollama model by setting
`OLLAMA_MODEL` in `.env`.

If you've previously run this online, the embedding and reranker models are already
cached in `~/.cache/huggingface`, so nothing further needs to download.

## Evaluation

`eval/` benchmarks the retrieval layer against a small hand-labeled QA set
(`eval/qa_dataset.json` — 20 questions, 4 per sample document), comparing four
configurations: dense-only, BM25-only, hybrid (RRF fusion), and hybrid+reranked.
Metrics are Hit@1, Hit@3, and MRR@5. It's retrieval-only — no LLM call, no API key
needed, fully reproducible.

```bash
python eval/run_eval.py
```

This prints a results table and writes it to `eval/results.md`. Run it after any
change to chunking, embeddings, or the retrieval pipeline to see the actual effect,
not a guess — and paste the resulting table into this README or your resume/LinkedIn
post as real numbers instead of just claiming "hybrid retrieval improves accuracy."

## Setup

```bash
cd rag_bot
python -m venv venv && source venv/bin/activate   # (venv\Scripts\activate on Windows)
pip install -r requirements.txt
cp .env.example .env
# edit .env and add ONE API key (GROQ_API_KEY is free and fastest to get started with)
```

Drop your own `.txt`, `.md`, `.pdf`, or `.docx` files into `data/` (five sample files are
included so you can try it immediately).

## Usage

**CLI** (streaming, chat-style, with memory):
```bash
python src/main.py
python src/main.py --reindex          # force a fresh index after changing data/
python src/main.py --no-rerank        # skip the cross-encoder step (faster)
python src/main.py --no-memory        # treat every question independently
python src/main.py --k 6              # retrieve more chunks per question
```

**Streamlit chat UI:**
```bash
streamlit run src/app.py
```
Toggle reranking, memory, top-k, and a "show retrieved chunks" debug view from the
sidebar. Drag your own `.txt`/`.md`/`.pdf`/`.docx` into the "Add your own document"
uploader in the sidebar to index it on the spot — no restart needed.

**FastAPI backend:**
```bash
uvicorn src.api:app --reload --port 8000
# interactive docs at http://localhost:8000/docs
```
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is retrieval-augmented generation?"}'
```

Upload a document via the API the same way the Streamlit UI does:
```bash
curl -X POST http://localhost:8000/upload -F "file=@your_doc.pdf"
```

If you set `API_KEY` in `.env`, `/ask`, `/ask/stream`, `/reindex`, and `/upload` all
require it (`/health` stays open for uptime monitors):
```bash
curl -X POST http://localhost:8000/ask \
  -H "X-API-Key: your-key-here" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is retrieval-augmented generation?"}'
```
Requests are also rate-limited per IP (`RATE_LIMIT_PER_MINUTE`, default 30/min),
and every request is logged with method, path, status, and latency.
Pass the returned `session_id` on subsequent calls to keep conversational memory across
requests. `/ask/stream` returns the same answer as a server-sent-events stream.

**Docker:**
```bash
docker build -t doc-qa-bot .
docker run -p 8000:8000 --env-file .env doc-qa-bot
```

## Tests

```bash
pip install pytest rank-bm25 langchain-core langchain-text-splitters python-dotenv fastapi httpx python-multipart
pytest tests/ -v
```
20 tests covering chunking, hybrid-search fusion, citation filtering, eval scoring
logic, and API auth/rate-limiting — all without needing an LLM API key, a GPU, or a
built vector index.

## Configuration reference (`.env`)

| Variable | Default | Notes |
|---|---|---|
| `GROQ_API_KEY` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GOOGLE_API_KEY` | — | Set one; checked after Ollama, in that priority order |
| `OLLAMA_HOST` | `http://localhost:11434` | Checked first, automatically, for fully offline use |
| `OLLAMA_MODEL` | `llama3.2` | Any model you've pulled with `ollama pull` |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | |
| `ANTHROPIC_MODEL` | `claude-haiku-4-5-20251001` | |
| `OPENAI_MODEL` | `gpt-4o-mini` | |
| `GOOGLE_MODEL` | `gemini-2.0-flash` | |
| `CHUNK_SIZE` | `500` | characters |
| `CHUNK_OVERLAP` | `100` | characters |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | any sentence-transformers model |
| `TOP_K` | `4` | chunks retrieved per question |
| `MAX_CONTEXT_CHARS` | `3000` | cap on total context sent to the LLM |
| `API_KEY` | — | if set, required as `X-API-Key` header on `/ask`, `/ask/stream`, `/reindex`, `/upload` |
| `RATE_LIMIT_PER_MINUTE` | `30` | per-IP request limit on the FastAPI backend |

## Project structure

```
rag_bot/
├── .github/workflows/
│   └── tests.yml         # CI: runs pytest on every push/PR
├── data/               # your source documents (.txt, .md, .pdf, .docx)
├── docs/
│   └── architecture.svg  # diagram used above
├── eval/
│   ├── qa_dataset.json    # 20 hand-labeled questions for retrieval eval
│   └── run_eval.py         # dense vs BM25 vs hybrid vs hybrid+rerank benchmark
├── src/
│   ├── ingest.py        # load → chunk → embed → store (Chroma)
│   ├── retrieval.py      # hybrid BM25 + dense search, RRF fusion, reranking
│   ├── memory.py          # conversational memory + follow-up query rewriting
│   ├── query.py            # prompting, multi-provider LLM calls, streaming
│   ├── main.py              # CLI
│   ├── app.py                # Streamlit chat UI (with document upload)
│   └── api.py                  # FastAPI backend (auth, rate limiting, logging)
├── tests/               # pytest suite (no API key / GPU required)
├── requirements.txt
├── .env.example
├── Dockerfile
├── DEPLOY.md            # how to get a free live demo link
├── LICENSE
└── README.md
```

## Résumé / LinkedIn bullets

Ready-to-adapt lines if you want to describe this project elsewhere:

- Built a hybrid-retrieval RAG system (dense + BM25, RRF fusion, cross-encoder
  reranking) with conversational memory, streaming responses, and a FastAPI backend,
  achieving grounded, citation-backed answers over arbitrary document sets.
- Designed a provider-agnostic LLM layer supporting Groq, Anthropic, OpenAI, and
  Gemini with automatic failover, plus a fully local fallback via Ollama for
  offline use.
- Built an evaluation harness comparing dense, BM25, hybrid, and hybrid+reranked
  retrieval on a hand-labeled QA set (Hit@k, MRR) to quantify the impact of each
  retrieval technique rather than assuming it.
- Hardened the API layer with key-based auth, per-IP rate limiting, and request
  logging; added drag-and-drop document upload with on-the-fly re-indexing.
- Shipped with a 20-test pytest suite and GitHub Actions CI, plus Docker packaging
  and a documented path to a free live deployment.

## Known limitations

- The vector store is a single local Chroma collection — fine for a portfolio project
  or small personal doc set, not built for multi-tenant or very large corpora.
- Conversation memory is in-process (CLI/Streamlit) or per-`session_id` in an in-memory
  dict (API) — it resets when the process restarts. Swap in Redis if you need it to
  survive restarts or scale across workers.
- Cross-encoder reranking adds a few hundred ms of latency; disable it with
  `--no-rerank` / the Streamlit toggle if you need faster responses over accuracy.
