# NASA corpus expansion: review before merging

The collected corpus of 150 NASA Science documents and Phase 1 notebook are
preserved in Git history. This manual workflow prepares candidate additions
without committing them to main.

1. On GitHub, open Actions > Expand NASA corpus (review only).
2. Select Run workflow with a target of 200, 250 or 300 TOTAL documents.
3. The job checks NASA Science robots.txt, respects a minimum request delay
   and records source links, content hashes and article categories.
4. Download the candidate artifact from the completed workflow. The artifact
   includes the original corpus plus new candidates and an audit report.
5. Review source provenance, webpage navigation fragments, near-duplicates,
   wrong categories and content flagged for rights review.
6. Import only approved additions and updated metadata in a separate branch.
   Keep the original 150 articles unchanged.
7. Verify source hashes, run all tests and compare retrieval accuracy before
   merging any changes. Do not publish credentials or model caches.

The workflow is intentionally manual. A failed or incomplete collection does
not automatically modify the main repository. It is not a promise of a
particular number of suitable articles.
