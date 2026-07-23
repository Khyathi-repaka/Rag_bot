"""
app.py - Streamlit chat UI for the Document Q&A Bot.

Run with: streamlit run src/app.py
"""

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")
sys.path.insert(0, str(Path(__file__).parent))

from ingest import run_indexing, load_all_chunks, DATA_DIR
from retrieval import HybridRetriever
from query import answer_question, filter_cited_sources, TOP_K, _active_backend
from memory import ConversationMemory

ALLOWED_UPLOAD_TYPES = ["txt", "md", "pdf", "docx"]
MAX_UPLOAD_MB = 15

st.set_page_config(page_title="Document Q&A Bot", page_icon="📚", layout="centered")


@st.cache_resource(show_spinner="Indexing documents (first run only)...")
def get_retriever(rerank: bool):
    vectorstore = run_indexing(force=False)
    all_chunks = load_all_chunks(vectorstore)
    return HybridRetriever(vectorstore, all_chunks, rerank=rerank)


def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []  # list of {"role", "content", "citations"}
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationMemory()


def handle_uploads(uploaded_files):
    """Saves newly-uploaded files into data/ and triggers a re-index. Tracks what's
    already been processed this session so re-running the script doesn't loop."""
    if "uploaded_names" not in st.session_state:
        st.session_state.uploaded_names = set()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    new_files = []
    for f in uploaded_files:
        if f.name in st.session_state.uploaded_names:
            continue
        if f.size > MAX_UPLOAD_MB * 1024 * 1024:
            st.sidebar.error(f"{f.name} is over {MAX_UPLOAD_MB}MB - skipped.")
            continue
        dest = DATA_DIR / f.name
        dest.write_bytes(f.getbuffer())
        st.session_state.uploaded_names.add(f.name)
        new_files.append(f.name)

    if new_files:
        st.sidebar.success(f"Added: {', '.join(new_files)}. Re-indexing...")
        get_retriever.clear()
        st.rerun()


def sidebar():
    st.sidebar.title("📚 Document Q&A Bot")
    backend = _active_backend()
    if backend:
        st.sidebar.success(f"LLM backend: **{backend}**")
    else:
        st.sidebar.error("No LLM API key found — add one to your .env file.")

    st.sidebar.divider()
    top_k = st.sidebar.slider("Chunks to retrieve (top-k)", min_value=2, max_value=10, value=TOP_K)
    rerank = st.sidebar.toggle("Cross-encoder reranking", value=True,
                                help="Reranks the fused dense+BM25 results for better precision. Slightly slower.")
    memory_on = st.sidebar.toggle("Conversation memory", value=True,
                                   help="Lets follow-up questions like 'what about its downsides?' work.")
    show_chunks = st.sidebar.toggle("Show retrieved chunks", value=False)
    web_on = st.sidebar.toggle("🌐 Web search augmentation", value=False,
                                help="Supplements the documents with live web search + page scraping. "
                                     "Always needs internet - leave off for offline use.")

    st.sidebar.divider()
    st.sidebar.subheader("📄 Add your own document")
    uploaded_files = st.sidebar.file_uploader(
        "Drop a .txt, .md, .pdf, or .docx file",
        type=ALLOWED_UPLOAD_TYPES,
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if uploaded_files:
        handle_uploads(uploaded_files)

    st.sidebar.divider()
    if st.sidebar.button("🔄 Re-index documents"):
        get_retriever.clear()
        st.session_state.pop("retriever_cache_key", None)
        st.rerun()
    if st.sidebar.button("🧹 Clear conversation"):
        st.session_state.messages = []
        st.session_state.memory.clear()
        st.rerun()

    with st.sidebar.expander("About"):
        st.markdown(
            "Hybrid retrieval (dense vector search + BM25) fused with Reciprocal "
            "Rank Fusion, optionally reranked with a cross-encoder, then answered "
            "by whichever LLM backend has a key configured — with citations back "
            "to the source document."
        )

    return top_k, rerank, memory_on, show_chunks, web_on


def render_history(show_chunks: bool):
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("citations"):
                with st.expander("Sources"):
                    for c in msg["citations"]:
                        st.markdown(f"- {c}")
            if msg["role"] == "assistant" and show_chunks and msg.get("chunks"):
                with st.expander("Retrieved chunks"):
                    for i, chunk in enumerate(msg["chunks"]):
                        src = chunk.metadata.get("source_file", "unknown")
                        st.markdown(f"**[{i + 1}] {src}**")
                        st.caption(chunk.page_content[:300] + "...")


def main():
    init_state()
    top_k, rerank, memory_on, show_chunks, web_on = sidebar()
    retriever = get_retriever(rerank)
    retriever.rerank_enabled = rerank  # allow toggling without re-caching

    st.title("Ask your documents")
    caption = "Answers are grounded strictly in the documents in `/data`"
    caption += " (plus live web results)" if web_on else ""
    caption += " — with citations."
    st.caption(caption)

    render_history(show_chunks)

    query = st.chat_input("Ask a question about your documents...")
    if not query:
        return

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    memory = st.session_state.memory if memory_on else None

    with st.chat_message("assistant"):
        placeholder = st.empty()
        if web_on:
            placeholder.markdown("_Searching the web..._")
        result = answer_question(retriever, query, k=top_k, memory=memory, stream=True, use_web=web_on)

        full_answer = ""
        for piece in result["stream"]:
            full_answer += piece
            placeholder.markdown(full_answer + "▌")
        placeholder.markdown(full_answer)

        citations = filter_cited_sources(full_answer, result["citations"])
        if memory is not None:
            memory.add(query, full_answer)

        if citations:
            label = "Sources (incl. web)" if result.get("web_used") else "Sources"
            with st.expander(label):
                for c in citations:
                    st.markdown(f"- {c}")
        if show_chunks:
            with st.expander("Retrieved chunks"):
                for i, chunk in enumerate(result["chunks"]):
                    src = chunk.metadata.get("source_file", "unknown")
                    st.markdown(f"**[{i + 1}] {src}**")
                    st.caption(chunk.page_content[:300] + "...")

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_answer,
        "citations": citations,
        "chunks": result["chunks"],
    })


if __name__ == "__main__":
    main()