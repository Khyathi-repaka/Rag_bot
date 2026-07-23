"""
eval/run_eval.py - Chunk-level retrieval evaluation.

Compares dense-only, BM25-only, hybrid (RRF fusion), and hybrid+reranked retrieval
on a hand-labeled QA set (eval/qa_dataset.json), using Hit Rate@1, Hit Rate@3, and
MRR@5. Unlike a document-level eval (does the top-k include the right *file*?),
this scores at the CHUNK level: each question has a short expected_substring drawn
from the exact sentence that answers it, and a "hit" means a retrieved chunk
actually contains that text - not just that it came from the right file. With
~14 chunks per document, this is a meaningfully harder bar than file-level
matching, and it's what the LLM's prompt actually receives, so it's the metric
that matters.

Questions are also tagged by type:
- factual:    straightforward fact lookup
- exact_term: relies on a specific acronym/number/proper noun (BM25's strength)
- paraphrase: describes the concept without using the source's exact wording
              (dense embeddings' strength)
This lets the results show *where* each retrieval method wins or loses, not just
an aggregate score.

This only exercises the retrieval layer, not the LLM - no API key or internet
needed beyond the local embedding/reranker models (which download once, same as
normal app usage).

Usage:
    python eval/run_eval.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingest import run_indexing, load_all_chunks
from retrieval import HybridRetriever

DATASET_PATH = Path(__file__).parent / "qa_dataset.json"
RESULTS_PATH = Path(__file__).parent / "results.md"
K_EVAL = 5


def load_dataset():
    return json.loads(DATASET_PATH.read_text())


def _is_hit(chunk, expected_substring: str) -> bool:
    return expected_substring.lower() in chunk.page_content.lower()


def evaluate(retriever: HybridRetriever, dataset, mode: str, rerank: bool) -> dict:
    hits_at_1 = 0
    hits_at_3 = 0
    reciprocal_ranks = []
    by_type = defaultdict(lambda: {"n": 0, "hit@1": 0})

    for item in dataset:
        results = retriever.retrieve(item["question"], k=K_EVAL, mode=mode, rerank=rerank)

        rank = None
        for i, chunk in enumerate(results, start=1):
            if _is_hit(chunk, item["expected_substring"]):
                rank = i
                break

        if rank == 1:
            hits_at_1 += 1
        if rank is not None and rank <= 3:
            hits_at_3 += 1
        reciprocal_ranks.append(1 / rank if rank else 0.0)

        qtype = item.get("type", "factual")
        by_type[qtype]["n"] += 1
        if rank == 1:
            by_type[qtype]["hit@1"] += 1

    n = len(dataset)
    return {
        "hit@1": hits_at_1 / n,
        "hit@3": hits_at_3 / n,
        "mrr@5": sum(reciprocal_ranks) / n,
        "by_type": {t: v["hit@1"] / v["n"] for t, v in by_type.items()},
    }


def main():
    dataset = load_dataset()
    print(f"Loaded {len(dataset)} eval questions (chunk-level scoring).\n")

    vectorstore = run_indexing(force=False)
    all_chunks = load_all_chunks(vectorstore)
    retriever = HybridRetriever(vectorstore, all_chunks, rerank=True)

    configs = [
        ("Dense only",      "dense",  False),
        ("BM25 only",       "bm25",   False),
        ("Hybrid (RRF)",    "hybrid", False),
        ("Hybrid + rerank", "hybrid", True),
    ]

    rows = []
    for label, mode, rerank in configs:
        print(f"Evaluating: {label}...")
        rows.append((label, evaluate(retriever, dataset, mode, rerank)))

    header = f"| {'Method':<18} | Hit@1 | Hit@3 | MRR@5 |"
    sep    = f"|{'-' * 20}|-------|-------|-------|"
    lines = [header, sep]
    for label, m in rows:
        lines.append(f"| {label:<18} | {m['hit@1']:.0%}   | {m['hit@3']:.0%}   | {m['mrr@5']:.2f}  |")
    table = "\n".join(lines)
    print("\n" + table)

    types = sorted({t for _, m in rows for t in m["by_type"]})
    type_header = f"| {'Method':<18} | " + " | ".join(f"{t:<12}" for t in types) + " |"
    type_sep    = f"|{'-' * 20}|" + "|".join("-" * 14 for _ in types) + "|"
    type_lines = [type_header, type_sep]
    for label, m in rows:
        cells = " | ".join(f"{m['by_type'].get(t, 0):<12.0%}" for t in types)
        type_lines.append(f"| {label:<18} | {cells} |")
    type_table = "\n".join(type_lines)
    print("\nHit@1 by question type (where each method actually wins/loses):\n")
    print(type_table)

    RESULTS_PATH.write_text(
        "# Retrieval evaluation results\n\n"
        f"{len(dataset)} hand-labeled questions (`eval/qa_dataset.json`), scored at the "
        "**chunk level**: a hit means a retrieved chunk contains the exact sentence "
        "that answers the question, not just that it came from the right document "
        "(each source document has ~14 chunks, so this is a meaningfully harder bar "
        "than file-level matching). Retrieval-only - no LLM call involved.\n\n"
        "## Overall\n\n"
        f"{table}\n\n"
        "## Hit@1 by question type\n\n"
        "`exact_term` questions hinge on a specific acronym/number/proper noun "
        "(BM25's strength). `paraphrase` questions describe the concept without "
        "the source's exact wording (dense embeddings' strength). `factual` is a "
        "straightforward lookup.\n\n"
        f"{type_table}\n\n"
        "Regenerate with `python eval/run_eval.py`.\n"
    )
    print(f"\nResults written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()