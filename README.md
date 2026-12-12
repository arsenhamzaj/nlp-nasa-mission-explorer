# NASA Mission Explorer

## Project Overview

NASA Mission Explorer is an NLP project focused on building a question-answering chatbot that provides information about NASA missions, planets, spacecraft, and scientific discoveries.

**Application area:** Information Retrieval and Question-Answering Chatbot.

The planned system will allow users to ask questions and retrieve relevant information from a collection of NASA documents.

## Phase 1 — Corpus Collection and NLP Preprocessing

### Corpus Collection

We collected 150 text documents from NASA Science, divided into five categories:

- Missions: 60 documents
- Destinations: 30 documents
- Discoveries: 25 documents
- Spacecraft: 20 documents
- Education: 15 documents

The corpus contains 90,083 words. All documents are saved as UTF-8 text files in the `corpus/` folder.

The `data/corpus_metadata.csv` file contains document titles, categories, source URLs, and other metadata.


### Selected Preprocessing Techniques

We explored and compared several NLP techniques, including different tokenizers, sentence segmentation, stemming, lemmatization, POS tagging, named entity recognition, n-grams, BERT WordPiece tokenization, and Zipf's Law.

For our final preprocessing pipeline, we selected text cleaning, tokenization, POS tagging, stopword and punctuation filtering, lowercasing, and lemmatization. These techniques help normalize NASA documents and prepare them for future keyword-based information retrieval.

The selected pipeline was applied to all 150 NASA documents. The other techniques were used for analysis and comparison rather than included in the final processing pipeline.
## Repository Structure

- `corpus/` — Original NASA documents
- `data/` — Corpus metadata and collection statistics
- `scripts/collect_nasa_corpus.py` — NASA corpus collection script
- `tests/` — Collection script tests
- `NASA_NLP_notebook.ipynb` — NLP preprocessing notebook
- `requirements.txt` — Dependencies for corpus collection

## Future Work

The next phase will focus on building the NASA Mission Explorer search and question-answering system.

The goal is to retrieve relevant NASA documents based on user questions and use those sources to generate informative answers.

The chatbot and search functionality have not been implemented in Phase 1.


## Phase 2 — Validated, source-linked passage preparation

The original Phase 1 notebook and its preprocessing results are preserved as a research record.
For retrieval development, we use a separate conservative preparation module because
aggressive stopword removal and lemmatization can damage NASA names, identifiers and meaning.

The new process:
- Verifies every article against the UTF-8 corpus metadata and its SHA-256 hash.
- Flags possible webpage boilerplate and repeated titles for review; never deletes originals.
- Preserves text, scientific terms and negation while preparing passages.
- Attaches the document title, category and original NASA URL to every passage.
- Produces reproducible JSON Lines passages and a quality report.

Run from the repository root with Python 3.11 or later:

```powershell
python scripts/prepare_corpus.py --root .
python -m unittest discover -s tests -v
```

Generated outputs (not committed) are `data/derived/passages.jsonl`
and `data/derived/audit_report.json`.
No network requests or model downloads are needed for this step.
The passages are preparation data, not a search engine or chatbot.

**Next milestone:** review flagged source text and build a BM25 retrieval baseline
with test questions and source-linked results. NER remains experimental and optional.


## Phase 3 — BM25 passage search baseline

The repository now includes a minimal **working search engine** (not a chatbot).
It reads the 653 or so prepared, source-linked passages and ranks matching passages
with BM25, giving NASA article titles extra weight. It uses conservative lexical
tokens that preserve names such as Mars, Ceres, JWST, 3D and A-Train.

From the repository root:

```powershell
python scripts/prepare_corpus.py --root .
python scripts/search_corpus.py "Which spacecraft explored Ceres?" --top 5
python scripts/evaluate_retrieval.py --top 5
```

`data/evaluation/seed_queries.jsonl` contains six provisional source-labeled
smoke questions. Their metrics are **not a validated measure of real user performance**.
Next, review corpus quality flags and build a larger, independently labeled question
set before comparing BM25, semantic embeddings and hybrid retrieval.

## Phase 4–5 — Search and chat application

### Local installation and launch (Python 3.11 recommended)

From a PowerShell terminal in the repository folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
python scripts/prepare_corpus.py --root .
python -m streamlit run app.py
```

The browser opens the NASA Mission Explorer chat interface. Choose:

- **BM25** for offline keyword search (no model download).
- **Semantic** for embedding similarity, or **Hybrid** to combine both rankings.
  These modes need an initial Sentence Transformers model download.
- **NASA evidence excerpts** for a fully offline, non-generative response:
  the app displays exact source sentences and NASA article links.
- **AI-generated answer** for optional text generation using an OpenAI API key.
  This costs API usage and responses can still be mistaken or unsupported.
  Set `OPENAI_API_KEY` and optionally `OPENAI_MODEL`
  in your environment (see `.env.example`). The application never
  commits your API key and does not call the API in offline evidence mode.

The current collection is a fixed NASA snapshot, not a live NASA feed.
The derived index trims only a precisely known standalone
`Discover More Topics From NASA` footer, without changing the originals.
All other quality flags remain for manual review.

Semantic embeddings are cached in `data/derived/`; cached
vectors are invalidated when passage text or model name changes. The model
is only downloaded if you select Semantic or Hybrid search.

### Evaluation and limitations

```powershell
python -m unittest discover -s tests -v
python scripts/evaluate_retrieval.py --top 5
```

The evaluation seed set has only six source-labeled questions. It cannot
establish reliable answer accuracy. We still need human-verified test questions,
relevance judgments, negative examples, and a BM25/semantic/hybrid comparison.
The NER experiment remains separate from the working retrieval system.

The original Phase 1 notebook, original NASA corpus and source metadata remain intact.

## Usability checks and semantic compatibility

The chat interface now includes example questions and a dark blue theme.
The automated Streamlit tests exercise searching, insufficient-evidence
behavior, source links, example questions and clearing the conversation.

The embedding dependency must be **Sentence Transformers 5.x**, since
`encode_query()` and `encode_document()` are used for retrieval.
The `Real embedding model validation` GitHub Actions workflow attempts an
actual MiniLM model download and compares BM25, semantic and hybrid on the
24-question **provisional** development set. A model download or successful
run is not a guarantee of reliable answer accuracy.

For unrelated questions the answer layer uses a conservative lexical
overlap check and may abstain, even if the retriever returns passages.
This is a heuristic, not a trained answerability classifier; questions
phrased using different vocabulary may be rejected. Source citations
from AI-generated answers are checked for valid reference numbers,
but citation presence alone **does not verify the factual claim**.

## Verified NASA facts and dates (December 2026 improvement)

The original 150-document NASA corpus is unchanged. NASA Mission Explorer now
includes a small, separate `data/curated/verified_facts.jsonl` source-linked
addition for topics missing from the original snapshot. Each note records
its source URL and review date, and is clearly marked as curated.

The first such entry covers Pioneer 1, NASA's first spacecraft mission,
launched 11 October 1958, with a NASA Science link. The offline answerer now
requires a sentence with an actual date linked to the event for `when` /
`what year` questions. It displays that source sentence directly, or
declines to answer if the retrieved passages do not substantiate the date.
This deliberately conservative check is not a general-purpose QA guarantee.

To update locally, stop Streamlit (Ctrl+C), run `git pull --ff-only origin main`,
then relaunch the existing virtual environment; no dependencies are changed.

## Historical first-research questions and follow-ups

The earlier offline pipeline incorrectly treated a 1991 UARS launch date on the
ATLAS page as the date of NASA's first research. A separate NASA History source
now establishes NASA's October 1, 1958 start and its inherited NACA research
(founded in 1915), without pretending to identify a unique first project.
The original 150 source documents remain untouched.

The chat now recognizes questions about 'first NASA research' and explains
what the verified history does and does not establish. Follow-ups such as
'is this the first research?' can refer to the earlier source, including
correcting a previously displayed ATLAS/UARS date. Other ambiguous 'this/that'
follow-ups ask for the named event rather than producing random excerpts.
This is a limited safeguard, not general multi-turn reasoning or a guarantee
of factual question answering.

## Optional local extractive question answering

The Streamlit response mode **Local extractive answers (AI model)** uses the
SQuAD2-tuned `deepset/minilm-uncased-squad2` reader to extract
short spans from original NASA source passages. It is loaded locally and only
downloaded when the user selects this mode. Initial download requires internet;
subsequent runs use the local model cache. This mode does not need an OpenAI key.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-reader.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

An exact extracted phrase is **not proof** the model answered correctly.
The system checks that the phrase occurs in the cited article and uses
additional guards for dates and numbered NASA research questions. If
confidence is too low, it displays source passages instead. Model scores
are not calibrated factual confidence, and results require human evaluation.

## Safe NASA corpus expansion

Additional NASA articles can be collected into a **review-only GitHub Actions artifact**, without modifying the original 150 or publishing unreviewed pages. Use Actions > Expand NASA corpus (review only); see `docs/CORPUS_EXPANSION.md`. The manual job targets 200, 250 or 300 total articles, validates integrity and produces an audit. Review the data and its rights flags before merging it. It does **not** run automatically.
