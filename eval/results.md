# Retrieval evaluation results

25 hand-labeled questions (`eval/qa_dataset.json`), scored at the **chunk level**: a hit means a retrieved chunk contains the exact sentence that answers the question, not just that it came from the right document (each source document has ~14 chunks, so this is a meaningfully harder bar than file-level matching). Retrieval-only - no LLM call involved.

## Overall

| Method             | Hit@1 | Hit@3 | MRR@5 |
|--------------------|-------|-------|-------|
| Dense only         | 84%   | 92%   | 0.89  |
| BM25 only          | 80%   | 96%   | 0.87  |
| Hybrid (RRF)       | 88%   | 96%   | 0.92  |
| Hybrid + rerank    | 96%   | 96%   | 0.96  |

## Hit@1 by question type

`exact_term` questions hinge on a specific acronym/number/proper noun (BM25's strength). `paraphrase` questions describe the concept without the source's exact wording (dense embeddings' strength). `factual` is a straightforward lookup.

| Method             | exact_term   | factual      | paraphrase   |
|--------------------|--------------|--------------|--------------|
| Dense only         | 100%         | 83%          | 60%          |
| BM25 only          | 75%          | 83%          | 80%          |
| Hybrid (RRF)       | 100%         | 83%          | 80%          |
| Hybrid + rerank    | 100%         | 92%          | 100%         |

Regenerate with `python eval/run_eval.py`.
