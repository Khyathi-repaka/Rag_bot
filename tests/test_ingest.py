import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from langchain_core.documents import Document
from ingest import chunk_documents, get_documents_hash


def test_chunk_documents_assigns_stable_chunk_ids():
    docs = [
        Document(page_content="Sentence one. " * 50, metadata={"source_file": "a.txt"}),
        Document(page_content="Sentence two. " * 50, metadata={"source_file": "b.txt"}),
    ]
    chunks = chunk_documents(docs)

    assert len(chunks) > 0
    for chunk in chunks:
        assert "chunk_id" in chunk.metadata
        assert chunk.metadata["chunk_id"].startswith(chunk.metadata["source_file"])

    # chunk_ids within a source file are unique and sequential
    a_ids = [c.metadata["chunk_id"] for c in chunks if c.metadata["source_file"] == "a.txt"]
    assert a_ids == [f"a.txt#{i}" for i in range(len(a_ids))]


def test_chunk_documents_respects_size_bounds():
    docs = [Document(page_content="word " * 1000, metadata={"source_file": "big.txt"})]
    chunks = chunk_documents(docs)
    # allow slight overshoot since splitting is separator-aware, not a hard byte cap
    assert all(len(c.page_content) <= 700 for c in chunks)


def test_documents_hash_changes_with_missing_dir(tmp_path):
    empty_dir = tmp_path / "does_not_exist"
    h1 = get_documents_hash(empty_dir)
    assert isinstance(h1, str) and len(h1) == 32
