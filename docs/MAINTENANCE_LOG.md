**Maintenance log**

Earlier baseline and maintenance: [review](IMPROVEMENT_PLAN.md), [initial fixes](INITIAL_MAINTENANCE.md).

**24 December 2026 — Zotero sources and coordinator reporting**

- Starting commit: `560f750`. Confirmed existing hub registration `paperqa-ui`; collection is disabled. Read-only inspection found no accepted producer report. No registration or collection settings were changed.
- Added concise producer instructions and an atomic publisher that delegates schema/revision/retention validation to the hub's existing validator.
- Owner confirmed this is a personal-library export. Added `zotero_sources.py` and `tools/prepare_zotero.py`: retain item/attachment identities, match copies by SHA-256, and generate a private registry/manifest under ignored `data/`. The source namespace `personal` is local, not an asserted Zotero account ID.
- Prepared **116 items, 105 PDF attachment records, and 117 corpus files: 115 uniquely mapped files, 2 ambiguous, 0 unmatched**. Ambiguous identities are retained without choosing a Zotero target. No source PDF, CSV, database, or old index was rewritten.
- Chat uses the trusted manifest in a separate index namespace; external metadata enrichment is disabled in this mode. Exact citation names navigate to evidence cards with physical PDF pages, separate raw/generated text, native Zotero links, and verified local downloads. Changed corpus files block querying until preparation is repeated.
- Verification: `.\venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v` — **30 tests passed**, including the pinned PaperQA reader and mocked-answer Streamlit rendering. App/reader tests block network connections. No paid model or embedding calls were made.
- A prepared-source preflight verified every corpus hash. Existing CSV, JSON metadata, and SQLite hashes match the original audit baseline. Documentation links, syntax, and whitespace were checked.
- Zotero's local API at `127.0.0.1:23119` refused the read-only request; no local listener was found. Live identity refresh and native desktop click-through remain unverified. This pass implements the export-based workflow, not live sync or answer-quality evaluation.
- Reporting: root `progress.json` moves from revision 1 (in progress) to revision 2 (ready for review), retaining its original event. Both candidates are checked using the hub's existing validator before atomic replacement. No hub collection or registration changes were made.
