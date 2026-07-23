"""
query.py - Retrieval and answer generation.

LLM priority: Ollama (local, if running) -> Groq (free) -> Anthropic -> OpenAI ->
Google Gemini. Ollama is checked first so that if you have it running locally, the
whole pipeline (retrieval + generation) works with zero internet access. If Ollama
isn't running, it falls through to whichever cloud API key is configured.
Model IDs are overridable via .env so this doesn't go stale as providers ship new
models.
"""

import json
import os
import re
import urllib.request
from typing import Callable, Dict, Generator, List, Optional, Tuple, Union

from langchain_core.documents import Document

from memory import ConversationMemory

TOP_K = int(os.getenv("TOP_K", "4"))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "3000"))

GROQ_MODEL      = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
OPENAI_MODEL    = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GOOGLE_MODEL    = os.getenv("GOOGLE_MODEL", "gemini-2.0-flash")

OLLAMA_HOST  = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")


# ── Context formatting ───────────────────────────────────────────────────────

def format_context(chunks: List[Document]) -> Tuple[str, List[str]]:
    context_parts = []
    citations = []
    total_chars = 0

    for i, doc in enumerate(chunks):
        source   = doc.metadata.get("source_file", "unknown")
        page     = doc.metadata.get("page", "")
        page_str = f", page {int(page) + 1}" if page != "" else ""
        citations.append(f"[{i + 1}] {source}{page_str}")

        snippet = doc.page_content.strip()
        if total_chars + len(snippet) > MAX_CONTEXT_CHARS:
            snippet = snippet[:MAX_CONTEXT_CHARS - total_chars]
        context_parts.append(f"--- Source {i + 1}: {source}{page_str} ---\n{snippet}")
        total_chars += len(snippet)
        if total_chars >= MAX_CONTEXT_CHARS:
            break

    return "\n\n".join(context_parts), citations


def format_web_context(web_results: List[Dict[str, str]], start_index: int = 1) -> Tuple[str, List[str]]:
    """Same shape as format_context, but for web search results - continues the
    citation numbering from start_index so doc and web sources share one sequence
    the model can cite with a single [Source N] format."""
    context_parts = []
    citations = []
    for i, r in enumerate(web_results, start=start_index):
        citations.append(f"[{i}] {r['title']} (web) \u2014 {r['url']}")
        context_parts.append(f"--- Source {i} (web): {r['title']} ---\n{r['text'].strip()}")
    return "\n\n".join(context_parts), citations


def filter_cited_sources(answer: str, citations: List[str]) -> List[str]:
    """Only show sources the model actually referenced (e.g. '[Source 2:'), so the
    Sources list doesn't include chunks that were retrieved but never used."""
    cited_nums = {int(n) for n in re.findall(r"\[Source (\d+)", answer)}
    if not cited_nums:
        return citations
    return [c for i, c in enumerate(citations, start=1) if i in cited_nums]


def build_prompt(query: str, context: str, memory: Optional[ConversationMemory] = None, has_web: bool = False) -> str:
    history_block = ""
    if memory is not None and memory.turns:
        history_block = (
            "\nRECENT CONVERSATION (for context only - answer just the new question below):\n"
            f"{memory.history_text()}\n"
        )

    web_rule = (
        "\n5. Some sources are marked \"(web)\" - live web results, supplementing the documents. "
        "Prefer the documents when they answer the question; use web sources when the documents don't cover it."
        if has_web else ""
    )

    return f"""You are a precise document Q&A assistant. Answer ONLY using the context below.

RULES:
1. Answer strictly from the provided context. Do NOT use outside knowledge.
2. If the answer is not in the context, say: "I could not find a direct answer in the provided documents."
3. Cite sources inline using [Source N] format, matching the source numbers in the context.
4. Be concise but complete.{web_rule}
{history_block}
CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""


# ── LLM backends ──────────────────────────────────────────────────────────────

def _ollama_available() -> bool:
    """Quick, short-timeout check for a locally running Ollama server."""
    try:
        req = urllib.request.Request(f"{OLLAMA_HOST}/api/tags")
        with urllib.request.urlopen(req, timeout=0.5):
            return True
    except Exception:
        return False


def _active_backend() -> Optional[str]:
    if _ollama_available():
        return "ollama"
    if os.getenv("GROQ_API_KEY", "").strip():
        return "groq"
    if os.getenv("ANTHROPIC_API_KEY", "").strip():
        return "anthropic"
    if os.getenv("OPENAI_API_KEY", "").strip():
        return "openai"
    if os.getenv("GOOGLE_API_KEY", "").strip():
        return "google"
    return None


def _stream_ollama(prompt: str) -> Generator[str, None, None]:
    """Streams from a local Ollama server - no API key, no internet required."""
    data = json.dumps({
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            chunk = json.loads(line)
            piece = chunk.get("response", "")
            if piece:
                yield piece
            if chunk.get("done"):
                break


def _stream_groq(prompt: str) -> Generator[str, None, None]:
    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    stream = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024,
        temperature=0,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def _stream_anthropic(prompt: str) -> Generator[str, None, None]:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    with client.messages.stream(
        model=ANTHROPIC_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            yield text


def _stream_openai(prompt: str) -> Generator[str, None, None]:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    stream = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024,
        temperature=0,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def _stream_google(prompt: str) -> Generator[str, None, None]:
    import google.generativeai as genai
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel(GOOGLE_MODEL)
    for chunk in model.generate_content(prompt, stream=True):
        if chunk.text:
            yield chunk.text


_STREAMERS: Dict[str, Callable[[str], Generator[str, None, None]]] = {
    "ollama": _stream_ollama,
    "groq": _stream_groq,
    "anthropic": _stream_anthropic,
    "openai": _stream_openai,
    "google": _stream_google,
}

_NO_KEY_MESSAGE = (
    "ERROR: No LLM available.\n"
    "For fully offline use: install Ollama (https://ollama.com), run `ollama pull llama3.2`, "
    "then `ollama serve` (or just have the Ollama app running) - no API key needed.\n"
    "Otherwise add GROQ_API_KEY to your .env file (free at https://console.groq.com), "
    "or ANTHROPIC_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY."
)


def generate_answer(prompt: str, stream: bool = False) -> Union[str, Generator[str, None, None]]:
    """
    Generate a completion from the first available backend (Ollama if running
    locally -> Groq -> Anthropic -> OpenAI -> Gemini). If stream=True, returns a
    generator yielding text chunks as they arrive; otherwise returns the full
    answer as a string.
    """
    backend = _active_backend()

    if backend is None:
        return iter([_NO_KEY_MESSAGE]) if stream else _NO_KEY_MESSAGE

    def _run():
        try:
            yield from _STREAMERS[backend](prompt)
        except Exception as e:
            yield f"{backend.capitalize()} error: {e}"

    if stream:
        return _run()
    return "".join(_run())


# ── End-to-end pipeline ────────────────────────────────────────────────────────

def answer_question(
    retriever,
    query: str,
    k: int = TOP_K,
    memory: Optional[ConversationMemory] = None,
    stream: bool = False,
    use_web: bool = False,
    web_results_count: Optional[int] = None,
) -> dict:
    """
    retriever: a retrieval.HybridRetriever (or anything exposing .retrieve(query, k)).
    memory: optional ConversationMemory - if provided and non-empty, the query is
    first condensed into a standalone question, and prior turns are included in the
    prompt for context.
    use_web: if True, supplements the document context with live web search results
    (DuckDuckGo + page scraping - see websearch.py). Always needs internet; fails
    open (silently skips web results) if the network is unavailable, so it's safe
    to leave on even when offline.
    """
    standalone_query = query
    if memory is not None and memory.turns:
        standalone_query = memory.condense_query(
            query, lambda p: generate_answer(p, stream=False)
        )

    chunks = retriever.retrieve(standalone_query, k=k)
    context, citations = format_context(chunks)

    web_used = False
    if use_web:
        from websearch import gather_web_context, DEFAULT_MAX_RESULTS
        web_results = gather_web_context(standalone_query, max_results=web_results_count or DEFAULT_MAX_RESULTS)
        if web_results:
            web_context, web_citations = format_web_context(web_results, start_index=len(chunks) + 1)
            context = f"{context}\n\n{web_context}" if context else web_context
            citations = citations + web_citations
            web_used = True

    prompt = build_prompt(standalone_query, context, memory=memory, has_web=web_used)

    result = {
        "query": query,
        "standalone_query": standalone_query,
        "citations": citations,
        "chunks": chunks,
        "web_used": web_used,
    }

    if stream:
        result["stream"] = generate_answer(prompt, stream=True)
        return result

    answer = generate_answer(prompt, stream=False)
    result["answer"] = answer
    result["citations"] = filter_cited_sources(answer, citations)
    if memory is not None:
        memory.add(query, answer)
    return result