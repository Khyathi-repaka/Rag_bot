"""
ingest.py - Document ingestion, chunking, embedding, and vector store indexing.

Chunking strategy: RecursiveCharacterTextSplitter (configurable via .env, default
500-char chunks / 100-char overlap).
Embeddings: sentence-transformers all-MiniLM-L6-v2 via langchain_huggingface (local,
no API key needed).
Vector store: ChromaDB (persisted to disk).
"""

import os
import sys
import hashlib
import json
import logging
from pathlib import Path
from typing import List

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from langchain_core.documents import Document

# langchain_text_splitters, embeddings (langchain_huggingface -> sentence-transformers
# -> torch/transformers), and Chroma are intentionally NOT imported at module level:
# they're heavy - transformers in particular has a slow first import (it scans a large
# internal module registry), which gets much worse on Windows if antivirus is scanning
# the freshly-installed site-packages files. Importing them lazily means (a) chunking/
# hashing logic stays unit-testable without needing them installed at all, and (b) the
# slow import happens only when actually needed, AFTER our own log messages have had a
# chance to print - so it's clear the program is working, not frozen.

logging.basicConfig(level=logging.INFO, format="  %(message)s")
log = logging.getLogger("ingest")

# ── Configuration (overridable via .env) ────────────────────────────────────
DATA_DIR        = Path(__file__).parent.parent / "data"
VECTORSTORE_DIR = Path(__file__).parent.parent / "vectorstore"
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP", "100"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
COLLECTION_NAME = "rag_documents"
HASH_FILE       = VECTORSTORE_DIR / "index_hash.json"
SUPPORTED_EXTS  = {".txt", ".md", ".pdf", ".docx"}


def get_embeddings():
    """Local sentence-transformer embeddings — no API key required."""
    log.info("Loading embedding model (first run only - can take up to a minute)...")
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:  # pragma: no cover - fallback for older environments
        from langchain_community.embeddings import HuggingFaceEmbeddings
    log.info(f"Embedding backend: {EMBEDDING_MODEL} (local, no API key needed)")
    try:
        return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    except Exception as e:
        # No internet (or Hugging Face Hub unreachable) - if the model was already
        # downloaded on a previous run, it's sitting in the local cache. Force
        # offline mode and retry instead of crashing, so the app still works with
        # no network access once models have been cached once.
        log.warning(f"Could not reach Hugging Face Hub ({e}); retrying from local cache only...")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def get_documents_hash(data_dir: Path) -> str:
    """Hash of file names + mtimes + chunking config, used to detect when re-indexing is needed."""
    h = hashlib.md5()
    if not data_dir.exists():
        return h.hexdigest()
    for f in sorted(data_dir.iterdir()):
        if f.suffix.lower() in SUPPORTED_EXTS:
            h.update(f.name.encode())
            h.update(str(f.stat().st_mtime).encode())
    h.update(f"{CHUNK_SIZE}:{CHUNK_OVERLAP}:{EMBEDDING_MODEL}".encode())
    return h.hexdigest()


def load_documents(data_dir: Path) -> List[Document]:
    """Load .txt, .md, .pdf, and .docx files from data_dir."""
    from langchain_community.document_loaders import TextLoader, PyPDFLoader

    docs: List[Document] = []
    supported = {".txt": TextLoader, ".md": TextLoader, ".pdf": PyPDFLoader}

    try:
        from langchain_community.document_loaders import Docx2txtLoader
        supported[".docx"] = Docx2txtLoader
    except ImportError:
        pass

    if not data_dir.exists():
        return docs

    for filepath in sorted(data_dir.iterdir()):
        suffix = filepath.suffix.lower()
        if suffix not in supported:
            continue
        try:
            loader = supported[suffix](str(filepath))
            loaded = loader.load()
            for doc in loaded:
                doc.metadata["source_file"] = filepath.name
                doc.metadata.setdefault("page", doc.metadata.get("page", 0))
            docs.extend(loaded)
            log.info(f"Loaded: {filepath.name}  ({len(loaded)} section(s))")
        except Exception as e:
            log.warning(f"Could not load {filepath.name}: {e}")

    return docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    """
    Recursive character text splitting.
    - chunk_size / chunk_overlap: configurable via .env (CHUNK_SIZE, CHUNK_OVERLAP).
    - Separator order: paragraphs > lines > sentences > words > characters.
    Each resulting chunk gets a stable chunk_id (source_file + running index) so it
    can be referenced consistently across the vector store and the BM25 index used
    for hybrid retrieval.
    """
    log.info("Loading text splitter (first run only - can take up to a minute, "
             "it pulls in the transformers library)...")
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)

    counters = {}
    for chunk in chunks:
        src = chunk.metadata.get("source_file", "unknown")
        counters[src] = counters.get(src, -1) + 1
        chunk.metadata["chunk_id"] = f"{src}#{counters[src]}"

    log.info(f"Chunked {len(docs)} sections -> {len(chunks)} chunks "
             f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks



def build_vectorstore(chunks: List[Document], embeddings):
    """Embed all chunks and persist to ChromaDB."""
    try:
        from langchain_chroma import Chroma
    except ImportError:  # pragma: no cover - fallback for older environments
        from langchain_community.vectorstores import Chroma

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    texts     = [c.page_content for c in chunks]
    metadatas = [c.metadata     for c in chunks]
    log.info(f"Embedding {len(texts)} chunks...")
    vectorstore = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTORSTORE_DIR),
    )
    log.info(f"Vector store saved -> {VECTORSTORE_DIR}")
    return vectorstore


def load_all_chunks(vectorstore) -> List[Document]:
    """
    Pull every stored chunk back out of Chroma as Document objects.
    Used to build the in-memory BM25 index for hybrid retrieval without
    keeping a separate copy of the corpus on disk.
    """
    raw = vectorstore.get(include=["documents", "metadatas"])
    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or [{}] * len(docs)
    return [Document(page_content=d, metadata=m) for d, m in zip(docs, metas)]


def run_indexing(force: bool = False):
    """
    Full pipeline: load -> chunk -> embed -> store.
    Skips re-indexing if documents/config are unchanged (unless force=True).
    """
    try:
        from langchain_chroma import Chroma
    except ImportError:  # pragma: no cover - fallback for older environments
        from langchain_community.vectorstores import Chroma

    log.info("=== INDEXING STEP ===")
    embeddings   = get_embeddings()
    current_hash = get_documents_hash(DATA_DIR)

    db_path = VECTORSTORE_DIR / "chroma.sqlite3"
    if not force and HASH_FILE.exists() and db_path.exists():
        saved = json.loads(HASH_FILE.read_text())
        if saved.get("hash") == current_hash:
            log.info("Documents unchanged - loading existing vector store.")
            return Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=embeddings,
                persist_directory=str(VECTORSTORE_DIR),
            )

    log.info(f"Data directory: {DATA_DIR}")
    docs = load_documents(DATA_DIR)
    if not docs:
        sys.exit(
            f"ERROR: No supported documents found in {DATA_DIR}.\n"
            f"Add .txt, .md, .pdf, or .docx files there and try again."
        )

    chunks      = chunk_documents(docs)
    vectorstore = build_vectorstore(chunks, embeddings)
    HASH_FILE.write_text(json.dumps({"hash": current_hash}))
    log.info("Indexing complete.")
    return vectorstore


if __name__ == "__main__":
    force = "--force" in sys.argv or "--reindex" in sys.argv
    run_indexing(force=force)
    print("Done.")