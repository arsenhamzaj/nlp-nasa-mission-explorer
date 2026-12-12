# NASA Mission Explorer — Practical validation record

_12 December 2026 · Source-linked NASA Science snapshot collected 21 November 2026_

## What was actually tested

- Corpus integrity: 150 original documents verified against their metadata SHA-256 values.
- Search preparation: 628 source-linked passages after removing 105 recognized
  navigation footers from derived text; original NASA files were not changed.
- Corpus quality review: 106 flags remain for manual investigation.
- Local BM25 search: query ranking, source links and a provisional labeled set.
- Streamlit headless interaction: user enters a Ceres question, receives
  NASA evidence; a FIFA World Cup question is rejected as unsupported;
  example prompt and clear-chat actions work.
- Offline API logic: mocked answer generation, invalid citation rejection,
  insufficient-evidence behavior and no real API calls.
- Real model: Sentence Transformers 5.x with all-MiniLM-L6-v2 was downloaded
  and used to embed the full passage index on a GitHub Actions runner.

## Retrieval comparison

All methods used the same 24 manually drafted, provisional source-linked
NASA questions and the same 628 passages.

| Retriever | Recall@5 | MRR@5 |
|---|---:|---:|
| BM25 | 95.83% | 90.42% |
| Semantic (real MiniLM model) | 91.67% | 80.56% |
| Hybrid (BM25 + MiniLM, RRF) | 95.83% | 82.99% |

Results were recorded by GitHub Actions:

- [Real model comparison](https://github.com/arsenhamzaj/nlp-nasa-mission-explorer/actions/runs/48975849409)
- [Headless app validation after bug fixes](https://github.com/arsenhamzaj/nlp-nasa-mission-explorer/actions/runs/48976008020)

**Do not describe these numbers as production accuracy.** Source labels are
incomplete, the test set is small and not independent of development, and
answer correctness was not measured. BM25 is currently the more defensible
default for this provisional set; semantic and hybrid remain selectable.

## Known limitations

1. The text is a fixed NASA Science snapshot, not live mission news.
2. Some pages contain related-content fragments and may have imperfect category labels.
3. Evidence-overlap abstention is an intentionally conservative heuristic. It can
   accept coincidences or refuse correct paraphrases.
4. Semantic and hybrid ranking have been exercised with an actual downloaded
   model, but the app's user-facing semantic flow hasn't undergone a full
   external browser acceptance test.
5. Generated answers require the user's own API key. A mocked test proves
   API plumbing and citation-number checks, not the factual truthfulness of
   a live generated answer.
6. The chatbot is not a replacement for NASA's original pages and should
   expose its sources on every evidence-backed response.

## Run on Windows PowerShell

```powershell
git pull --ff-only origin main
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Use BM25 with NASA evidence excerpts first (works without an API key).
Try Ceres, Pluto, Cassini and the A-Train; then try an unrelated question
such as "Who won the FIFA World Cup?" to verify refusal behavior.
