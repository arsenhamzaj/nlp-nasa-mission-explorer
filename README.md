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

### NLP Preprocessing

We created a Jupyter notebook to apply and demonstrate different NLP preprocessing techniques:

- Text cleaning and lowercasing
- Word tokenization using Python, NLTK, and spaCy
- Sentence segmentation
- Word frequencies, bigrams, and trigrams
- Stopword removal
- Stemming and lemmatization
- Part-of-speech tagging
- Named entity recognition

The notebook also applies the selected preprocessing pipeline to all 150 documents. The processed versions are saved separately under `data/processed/` when the notebook runs.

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
