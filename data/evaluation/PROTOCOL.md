# Retrieval evaluation protocol — candidate development set

This folder separates a small search smoke test from scientific evaluation.

## Datasets

- `seed_queries.jsonl`: Six source-labeled smoke questions. These were
  intentionally easy and must not be presented as general accuracy.
- `dev_queries.jsonl`: 24 manually drafted questions linked to NASA documents
  inspected when creating them. Positive labels are **not exhaustive**:
  several documents may correctly answer the same question. Use this set
  to identify obvious regression failures, not as a final performance claim.
- `negative_queries.jsonl`: Five provisional requests for which this
  fixed corpus is not intended to provide answers. These require manual
  assessment of abstention, not retrieval Recall@k.

## How to develop a defensible test set

1. Add 40–60 natural-language questions across all five categories.
2. Include exact-name, paraphrase, multi-document and unanswerable cases.
3. Have two reviewers independently inspect source passages and mark all
   relevant article paths (preferably relevant passage IDs). Reconcile
   disagreements and document the adjudication.
4. Keep a held-out test set untouched while tuning parameters and prompts.
5. Compare BM25, semantic retrieval and hybrid using the same fixed set.
6. Report Recall@5, MRR@5, and failure examples. Do not choose a winner
   based only on a few easy questions or the current incomplete labels.
7. Separately evaluate generated answers for factual support, citations,
   abstention, latency and API cost.

## Examples

```powershell
python scripts/evaluate_retrieval.py --seed data/evaluation/dev_queries.jsonl --method bm25 --top 5
python scripts/evaluate_retrieval.py --seed data/evaluation/dev_queries.jsonl --method semantic --top 5
python scripts/evaluate_retrieval.py --seed data/evaluation/dev_queries.jsonl --method hybrid --top 5
```

Semantic and hybrid evaluation require the optional embedding dependencies and a
one-time model download. The default BM25 check works offline.
