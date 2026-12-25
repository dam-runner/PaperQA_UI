**Maintenance log**

Earlier baseline and maintenance: [review](IMPROVEMENT_PLAN.md), [initial fixes](INITIAL_MAINTENANCE.md).

**25 December 2026 — Windows query startup and cache repair**

- Starting commit: `9d4e5dc`. Diagnosed the supplied trace against installed PaperQA 5.21.0: its CSV manifest loader uses the Windows locale and suppresses read errors; the reported home-cache `files.zip` was zero bytes. Its save routine can also reproducibly truncate an empty cache on a second save by opening the file before rereading it.
- Added version-checked repository compatibility fixes for explicit UTF-8 manifest reads (fail closed) and atomic cache-map replacement. Kept the pinned environment unchanged. Expanded reader integration to exercise the actual manifest loader with Unicode citations; tested repeated empty saves and failed replacement preserving the previous cache.
- Chat now defaults to ignored `data/paperqa_indexes`, with an optional `PQA_INDEX_DIRECTORY` override and visible resolved paths. Old home indexes are preserved and bypassed. No source PDF, CSV, database, prepared registry, or `.env` was changed.
- Added `tools/check_setup.py` and documented each environment variable, UTF-8 launch commands, restart steps and cache recovery. The prior README launch command omitted UTF-8 mode while tests used it; the corrected tests now cover the original locale condition too.
- Verification: the full offline suite passed **34 tests**; the four compatibility regressions also passed under `-X utf8=0`. The local setup checker passed: the configured OneDrive corpus contains **117 PDFs**, its registry/manifest/corpus hashes agree, and the API key is configured (value hidden). Existing paths require no correction. No network/model requests were made; paid API access and end-to-end research answers remain unverified.
- Published report revision 3 using the authorized hub validator, preserving both previous activity events. Hub collection and registration were not changed. The next step is to stop/restart Streamlit and submit one focused question using the `fast` preset; first-use indexing may process the full corpus and incur charges.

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
