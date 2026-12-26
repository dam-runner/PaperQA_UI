**Project file map**

The root contains the README, configuration templates, dependencies, coordinator instructions/report and two small compatibility entry points. Use `app.py` to launch chat and `tools/` for commands. Root `load_json_to_sqlite.py` remains a compatibility command for older instructions; the implementation is now `paperqa_ui/legacy_import.py`.

| Change you want | Files to start with |
| --- | --- |
| Chat interface/settings/evidence rendering | `paperqa_ui/chat.py` |
| Paths, catalog and CLI/app configuration | `paperqa_ui/config.py` |
| Zotero reads, combined corpus, duplicate preview | `paperqa_ui/zotero.py`, `tools/refresh_zotero.py` |
| Source identities, manifests and citation links | `paperqa_ui/sources.py` |
| Index status, batch building, cache migration | `paperqa_ui/indexing.py`, `tools/index_papers.py` |
| Pinned-library fixes | `paperqa_ui/compatibility.py`, `paperqa_ui/embedding_compat.py` |
| Saved warnings/failures | `paperqa_ui/runtime.py`; output: `data/logs/runtime.log` |
| Legacy metadata dashboard | `papers_dashboard/app.py`; data: `papers_dashboard/asr_papers.db` |
| Checks and regression tests | `tools/check_setup.py`, `tests/` |
| Coordinator reporting | `progress.json`, `tools/update_progress.py`, `AGENTS.md` |

The old root `zotero_sources.py`, `zotero_local.py` and `paperqa_compat.py` moved to their corresponding package files above. Old enrichment/extraction scripts moved to `legacy/scripts/`. Root CSV/JSON exports, backups and historical reports moved to `legacy/data/`. The dashboard notebook, checkpoint and supporting mapping/export moved to `legacy/dashboard/`. See [legacy notes](../legacy/README.md).

Archived files preserve their original contents. Git can trace moves by content; no history was rewritten. `data/maintenance/reorganization.json` records old/new paths and original SHA-256 values locally. Historical audits/evidence locators retain their original paths and commits; they describe the earlier layout. The working SQLite database, `.env`, virtual environment, original Zotero files and existing caches were not relocated.

Working data stay under ignored `data/`: `zotero/combined/` is the current deduplicated corpus/manifest/snapshot; `paperqa_indexes/` holds reusable engine state; `logs/` holds rotating diagnostics. Old separate collection caches are retained for migration and rollback. Do not manually move or rename managed PDF copies; filenames are part of incremental indexing.

Routine workflow:

```powershell
.\venv\Scripts\python.exe -X utf8 tools/refresh_zotero.py --apply --report data/zotero/preview.json
.\venv\Scripts\python.exe -X utf8 tools/index_papers.py --preset fast --build
.\venv\Scripts\python.exe -X utf8 -m streamlit run app.py
```

Select the same preset in chat. Index building can incur API charges; the refresh command does not make model requests. The discovery inbox is still planned, pending the owner's search queries.
