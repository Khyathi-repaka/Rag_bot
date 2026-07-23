import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))

from langchain_core.documents import Document
from run_eval import evaluate


class StubRetriever:
    """Returns a fixed, pre-scripted ranking per question - lets us test the
    Hit@1 / Hit@3 / MRR@5 math without needing embeddings or a vector store."""

    def __init__(self, rankings):
        # rankings: dict[question] -> list of source_file strings, in rank order
        self.rankings = rankings

    def retrieve(self, question, k=5, mode="hybrid", rerank=False):
        sources = self.rankings.get(question, [])
        return [Document(page_content="x", metadata={"source_file": s}) for s in sources[:k]]


def test_evaluate_perfect_retrieval_scores_max():
    dataset = [{"question": "q1", "expected_source": "a.txt"}]
    retriever = StubRetriever({"q1": ["a.txt", "b.txt", "c.txt"]})
    metrics = evaluate(retriever, dataset, mode="hybrid", rerank=True)
    assert metrics["hit@1"] == 1.0
    assert metrics["hit@3"] == 1.0
    assert metrics["mrr@5"] == 1.0


def test_evaluate_correct_but_not_first_scores_partial_credit():
    dataset = [{"question": "q1", "expected_source": "a.txt"}]
    # correct source shows up 2nd -> hit@1 should fail, hit@3 should pass, mrr = 1/2
    retriever = StubRetriever({"q1": ["b.txt", "a.txt", "c.txt"]})
    metrics = evaluate(retriever, dataset, mode="hybrid", rerank=True)
    assert metrics["hit@1"] == 0.0
    assert metrics["hit@3"] == 1.0
    assert metrics["mrr@5"] == 0.5


def test_evaluate_miss_scores_zero():
    dataset = [{"question": "q1", "expected_source": "a.txt"}]
    retriever = StubRetriever({"q1": ["b.txt", "c.txt", "d.txt"]})
    metrics = evaluate(retriever, dataset, mode="dense", rerank=False)
    assert metrics["hit@1"] == 0.0
    assert metrics["hit@3"] == 0.0
    assert metrics["mrr@5"] == 0.0


def test_evaluate_averages_across_multiple_questions():
    dataset = [
        {"question": "q1", "expected_source": "a.txt"},  # hit@1
        {"question": "q2", "expected_source": "a.txt"},  # miss entirely
    ]
    retriever = StubRetriever({
        "q1": ["a.txt", "b.txt"],
        "q2": ["b.txt", "c.txt"],
    })
    metrics = evaluate(retriever, dataset, mode="hybrid", rerank=True)
    assert metrics["hit@1"] == 0.5
    assert metrics["mrr@5"] == 0.5
