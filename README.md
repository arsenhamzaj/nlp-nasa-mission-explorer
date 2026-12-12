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
