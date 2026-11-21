# NASA Mission Explorer — Corpus Collection

**Project application:** A source-grounded NASA mission search and question-answering system (planned).  
**Current phase:** Collect real NASA Science articles, track sources, and prepare for NLP preprocessing.  
**Initial target:** 150 genuine NASA-hosted text documents (not a professor-assigned minimum).

## Collect the corpus

Install Python 3.10+ and run from this repository's root:

```bash
python -m pip install -r requirements.txt
python scripts/collect_nasa_corpus.py --target 150
```

Requires internet access. For Google Colab, upload or clone the repository, install requirements, and execute the script from its root directory. **Do not claim the collection has completed until the script reports `"complete": true`.**

The script discovers pages through [NASA Science's public missions directory](https://science.nasa.gov/science-missions/?content_list=true) and [official sitemap](https://science.nasa.gov/wp-sitemap.xml). It downloads readable article paragraphs, respects robots.txt, spaces requests out, retries temporary failures, and stores no generated or synthetic text. If 150 pages cannot be validated, it reports the shortfall instead of making up documents.

Collection is incremental: rerunning the script skips previously collected URLs, checks duplicates by normalized content hash, and continues. The default minimum is 180 words per page; pages that fail are not counted.

## GitHub Actions option (no local Python needed)

Once these starter files have been added to your **renamed** GitHub repository:

1. Open the **Actions** tab and select **Collect NASA corpus**.
2. Choose **Run workflow** on the `main` branch.
3. After it finishes, open `data/collection_summary.json` in the repository.
4. If fewer than 150 valid pages are collected, check `data/collection_errors.json`, improve the selection, and rerun. Incomplete runs are intentionally marked as failed **but still commit any genuinely retrieved documents**.

This workflow needs permission to write repository contents, enabled through the repository's Actions settings when necessary. The script is not executed by simply downloading this starter ZIP.

## Outputs

- `corpus/missions/` — mission profiles
- `corpus/destinations/` — planets, moons, and other science destinations
- `corpus/discoveries/` — scientific stories and discoveries
- `corpus/spacecraft/` — instruments and spacecraft descriptions
- `corpus/education/` — educational explanations
- `data/corpus_metadata.csv` — filename, category, title, source URL, publication date (when available), collection date, word count, and content hashes
- `data/collection_summary.json` — actual collected count, per-category counts, and completeness status
- `data/collection_errors.json` — failed requests to inspect

**Note:** The five-category balance is an initial target, not a guarantee: some NASA content categories may have fewer accessible long-form pages. Review the actual counts and topic coverage after collection.

## Quality checks before committing

1. Check `collection_summary.json` and confirm `complete: true`.
2. Review a sample of text files for missing content, menus, captions, or boilerplate.
3. Review sources flagged by `rights_review_required=True`. NASA-hosted pages can contain third-party material. Follow [NASA's official content/media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/).
4. Verify source URL and document count via `data/corpus_metadata.csv`.
5. Commit genuine new source documents and metadata with meaningful Git commit messages.

**The raw source documents are preserved separately from any later NLP-normalized variants.** This repository does not yet implement preprocessing, embeddings, a search index, or a chatbot.

## Push to GitHub (after your repository has been renamed)

```bash
git add scripts requirements.txt README.md corpus data
git commit -m "Collect and document NASA Science corpus"
git push origin main
```

Only commit files once collection and spot checks have actually succeeded. Keep credentials out of the repository.
