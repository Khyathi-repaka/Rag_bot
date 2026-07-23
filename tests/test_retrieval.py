import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from langchain_core.documents import Document
from retrieval import reciprocal_rank_fusion, _tokenize


def _doc(text, source="s.txt", chunk_id=None):
    meta = {"source_file": source}
    if chunk_id:
        meta["chunk_id"] = chunk_id
    return Document(page_content=text, metadata=meta)


def test_tokenize_lowercases_and_strips_punctuation():
    assert _tokenize("Hello, World! GPT-4") == ["hello", "world", "gpt", "4"]


def test_rrf_favors_docs_ranked_well_in_both_lists():
    a = _doc("doc a", chunk_id="a")
    b = _doc("doc b", chunk_id="b")
    c = _doc("doc c", chunk_id="c")

    dense = [a, b, c]   # a ranks 1st in dense
    bm25 = [b, a, c]    # a ranks 2nd in bm25, b ranks 1st

    fused = reciprocal_rank_fusion([dense, bm25])
    fused_ids = [d.metadata["chunk_id"] for d in fused]

    # a and b both appear near the top of both lists, so they should outrank c,
    # which only appears (last) in both lists.
    assert fused_ids[-1] == "c"
    assert set(fused_ids[:2]) == {"a", "b"}


def test_rrf_handles_empty_lists():
    assert reciprocal_rank_fusion([[], []]) == []
    only_dense = reciprocal_rank_fusion([[_doc("x", chunk_id="x")], []])
    assert len(only_dense) == 1
