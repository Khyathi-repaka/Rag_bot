"""
api.py - FastAPI backend for the Document Q&A Bot.

Exposes the same hybrid-retrieval + multi-LLM pipeline used by the CLI and
Streamlit app as a small HTTP API, with server-sent-event streaming — useful if
you want to put a custom frontend on top, or deploy this as a standalone service.

Includes basic production hardening:
- Optional API key auth (set API_KEY in .env to require it; unset = open, for local dev)
- Per-IP rate limiting (in-memory sliding window; fine for a single-instance
  deployment - swap for Redis-backed limiting if you scale to multiple workers)
- Request logging with latency, for every call

Run with: uvicorn src.api:app --reload --port 8000
Docs at:  http://localhost:8000/docs
"""

import json
import logging
import os
import sys
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")
sys.path.insert(0, str(Path(__file__).parent))

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from ingest import run_indexing, load_all_chunks, DATA_DIR
from retrieval import HybridRetriever
from query import answer_question, filter_cited_sources, TOP_K, _active_backend
from memory import ConversationMemory

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger("api")

API_KEY = os.getenv("API_KEY", "").strip()
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
ALLOWED_UPLOAD_EXTS = {".txt", ".md", ".pdf", ".docx"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

app = FastAPI(title="Document Q&A Bot API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_state: Dict[str, object] = {"retriever": None}
_sessions: Dict[str, ConversationMemory] = {}
_request_log: Dict[str, deque] = defaultdict(deque)


# ── Middleware: request logging + latency ───────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.monotonic()
    response = await call_next(request)
    duration_ms = (time.monotonic() - start) * 1000
    log.info(f'{request.client.host if request.client else "-"} '
             f'"{request.method} {request.url.path}" {response.status_code} '
             f'{duration_ms:.1f}ms')
    return response


# ── Middleware: simple per-IP rate limiting ─────────────────────────────────

@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if request.url.path in ("/health", "/docs", "/openapi.json", "/redoc"):
        return await call_next(request)

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = _request_log[client_ip]

    while window and now - window[0] > 60:
        window.popleft()

    if len(window) >= RATE_LIMIT_PER_MINUTE:
        return JSONResponse(
            status_code=429,
            content={"detail": f"Rate limit exceeded ({RATE_LIMIT_PER_MINUTE} requests/minute). Try again shortly."},
        )

    window.append(now)
    return await call_next(request)


# ── Auth dependency ───────────────────────────────────────────────────────────

def verify_api_key(request: Request):
    """No-op if API_KEY isn't set in .env (open for local dev). Otherwise requires
    a matching X-API-Key header."""
    if not API_KEY:
        return
    provided = request.headers.get("X-API-Key", "")
    if provided != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header.")


def _get_retriever() -> HybridRetriever:
    if _state["retriever"] is None:
        vectorstore = run_indexing(force=False)
        all_chunks = load_all_chunks(vectorstore)
        _state["retriever"] = HybridRetriever(vectorstore, all_chunks, rerank=True)
    return _state["retriever"]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(default=TOP_K, ge=1, le=15)
    session_id: Optional[str] = Field(default=None, description="Reuse to keep conversation memory across calls")
    use_memory: bool = True
    use_web: bool = Field(default=False, description="Supplement documents with live web search + page scraping")


class AskResponse(BaseModel):
    answer: str
    citations: list
    standalone_query: str
    session_id: str
    web_used: bool = False


@app.get("/health")
def health():
    """Left unauthenticated and unrate-limited on purpose, so load balancers /
    uptime monitors can hit it freely."""
    return {
        "status": "ok",
        "llm_backend": _active_backend() or "none configured",
        "indexed": _state["retriever"] is not None,
        "auth_required": bool(API_KEY),
    }


@app.post("/reindex", dependencies=[Depends(verify_api_key)])
def reindex():
    vectorstore = run_indexing(force=True)
    all_chunks = load_all_chunks(vectorstore)
    _state["retriever"] = HybridRetriever(vectorstore, all_chunks, rerank=True)
    return {"status": "reindexed", "chunks": len(all_chunks)}


@app.post("/upload", dependencies=[Depends(verify_api_key)])
async def upload_document(file: UploadFile = File(...)):
    """Adds a document to data/ and re-indexes so it's immediately searchable."""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024*1024)}MB limit.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_DIR / file.filename
    dest.write_bytes(contents)

    vectorstore = run_indexing(force=True)
    all_chunks = load_all_chunks(vectorstore)
    _state["retriever"] = HybridRetriever(vectorstore, all_chunks, rerank=True)

    return {"status": "uploaded_and_indexed", "filename": file.filename, "total_chunks": len(all_chunks)}


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(verify_api_key)])
def ask(req: AskRequest):
    if _active_backend() is None:
        raise HTTPException(status_code=503, detail="No LLM backend available (no Ollama server, no API key).")

    retriever = _get_retriever()
    session_id = req.session_id or str(uuid.uuid4())
    memory = None
    if req.use_memory:
        memory = _sessions.setdefault(session_id, ConversationMemory())

    result = answer_question(retriever, req.question, k=req.k, memory=memory, stream=False, use_web=req.use_web)
    return AskResponse(
        answer=result["answer"],
        citations=result["citations"],
        standalone_query=result["standalone_query"],
        session_id=session_id,
        web_used=result.get("web_used", False),
    )


@app.post("/ask/stream", dependencies=[Depends(verify_api_key)])
def ask_stream(req: AskRequest):
    """Server-sent-events stream: a sequence of `data: {...}` lines, ending with `data: [DONE]`."""
    if _active_backend() is None:
        raise HTTPException(status_code=503, detail="No LLM backend available (no Ollama server, no API key).")

    retriever = _get_retriever()
    session_id = req.session_id or str(uuid.uuid4())
    memory = None
    if req.use_memory:
        memory = _sessions.setdefault(session_id, ConversationMemory())

    result = answer_question(retriever, req.question, k=req.k, memory=memory, stream=True, use_web=req.use_web)

    def event_generator():
        full_answer = ""
        yield f"data: {json.dumps({'type': 'session', 'session_id': session_id})}\n\n"
        for piece in result["stream"]:
            full_answer += piece
            yield f"data: {json.dumps({'type': 'token', 'text': piece})}\n\n"

        citations = filter_cited_sources(full_answer, result["citations"])
        if memory is not None:
            memory.add(req.question, full_answer)

        yield f"data: {json.dumps({'type': 'citations', 'citations': citations})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.delete("/session/{session_id}", dependencies=[Depends(verify_api_key)])
def clear_session(session_id: str):
    _sessions.pop(session_id, None)
    return {"status": "cleared"}