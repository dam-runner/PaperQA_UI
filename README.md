**PaperQA_UI**

A local research prototype with two Streamlit interfaces: a paper metadata dashboard and a PaperQA PDF chat. See the [review and improvement plan](docs/IMPROVEMENT_PLAN.md) for the longer-term Zotero workflow.

Run these PowerShell commands from the project root using the existing Python 3.13 environment:

```powershell
# Browse the existing library; no model API key is needed.
.\venv\Scripts\python.exe -m streamlit run papers_dashboard/app.py

# Query the configured PDF folder; requires OPENAI_API_KEY and PAPERS_PATH in .env.
.\venv\Scripts\python.exe -m streamlit run app.py
```

For a first-time setup, use [.env.example](.env.example) as the template for `.env`; keep credentials in that ignored file. Relative `PAPERS_PATH` values are resolved from the project root. Sending a question can invoke paid model/embedding services.

The reviewed environment uses PaperQA 5.21.0 and Streamlit 1.45.1. `requirements.txt` records the app's direct dependencies, with setuptools aligned to the tested environment. It is not a full transitive lock file. The existing environment imports both apps' dependencies and passes `pip check`; installation into a fresh environment has not yet been verified. For a separate new environment, use `.venv/` rather than replacing `venv/`:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use `.\.venv\Scripts\python.exe` in place of `.\venv\Scripts\python.exe` in the other commands when using that environment.

**Legacy metadata import**

The loader's default input is `metadata_trimmed.json`; its default target is `papers_dashboard/asr_papers.db`. These defaults are independent of the current working directory. Preview first:

```powershell
.\venv\Scripts\python.exe load_json_to_sqlite.py --dry-run
```

A dry run imports into an in-memory copy and leaves the target file untouched. To append new records after reviewing the preview, back up the target database and run:

```powershell
.\venv\Scripts\python.exe load_json_to_sqlite.py
```

The loader reports actual inserted and skipped counts. It skips records whose stored fields match after normalization, including records without DOIs. Conflicting metadata or ambiguous matches abort the paper changes in that import. Explicit `--input` and `--database` paths are also supported.

This remains a conservative append importer for legacy exports: it does not refresh existing metadata, remove records, repair old duplicates, or synchronize Zotero. The dashboard opens its database read-only and reports missing, invalid, or empty databases clearly. Graph-building scripts remain experimental and require API contract repairs before use.

**Zotero source identities and citation links**

Prepare sources from this project's personal-library export:

```powershell
.\venv\Scripts\python.exe -X utf8 tools/prepare_zotero.py --library-type user --library-id personal
```

This reads `zotero.csv`, its referenced PDF attachments, and the configured corpus. It writes the ignored `data/zotero_sources.json` and its paired manifest; source files and Zotero are read-only. `personal` is an explicit local namespace, not a Zotero account ID. For group exports, supply `--library-type group --library-id GROUP_ID` instead. `--csv`, `--papers`, and `--output` can select other inputs; the default output follows `ZOTERO_SOURCES_PATH` if configured.

Item keys come from the export. Stored attachment keys come from Zotero's `storage/KEY/filename` layout; linked files without such a key get an item link without a guessed attachment link. Corpus files are matched by SHA-256 content, preserving duplicate titles and flagging ambiguous matches.

Chat automatically uses the prepared manifest, trusted export citations, and a separate index namespace derived from the registry and parsing/embedding settings. In this mode, external metadata enrichment is disabled (`use_doc_details=False`) to preserve the supplied identities and citations. Old indexes are preserved. The first question using the new namespace may build a new index and incur embedding costs; preparation itself makes no model calls.

Inline citations navigate to evidence cards. Cards distinguish source text from generated evidence summaries and offer attachment-page/item links in Zotero plus a verified local-copy download. Page numbers are **physical PDF pages**, not printed article page labels. Native links require Zotero and browser protocol handling; a copyable URI and download fallback are provided. The supported link formats are documented by the [Zotero team](https://forums.zotero.org/discussion/86980/quickly-create-a-open-pdf-link).

Changed or added corpus files block querying until preparation is repeated. An attachment that changes after preparation loses its page link; the verified corpus copy remains downloadable. Unmapped/ambiguous sources have no automatically selected Zotero link. Without prepared sources, the legacy chat can still run, but it does not fabricate local-file citation links.

This is a CSV snapshot workflow, not live synchronization. The dashboard's legacy 115-row database remains separate from the source registry. Refresh the export and repeat preparation to incorporate Zotero edits. Live API identity verification and native click-through on the user's desktop remain to be checked.

**Coordinator reporting**

[AGENTS.md](AGENTS.md) defines project `paperqa-ui` and writer `paperqa-ui-coordinator`. One root [progress.json](progress.json) supplies concise contract-2.0 snapshots and cumulative event IDs; technical history stays in [the maintenance log](docs/MAINTENANCE_LOG.md).

`tools/update_progress.py` reads proposed UTF-8 report JSON from stdin. With `--validator PATH_TO_HUB/tools/validate_report.py`, it validates a temporary candidate against the current report, checks for intervening changes, and atomically replaces `progress.json`. It performs no registration or collection. The hub's existing registration remains disabled; enabling collection is a separate coordinator operation under the contract.

**Checks**

```powershell
.\venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
.\venv\Scripts\python.exe -m pip check
```

Tests exercise import repeatability and rollback, Streamlit filters/settings, Zotero content matching and page links, the pinned PaperQA reader, and atomic reporting. App tests use synthetic sources with network connections blocked; the citation-rendering test supplies a mocked answer. Tests do not submit real questions or evaluate research-answer quality. Streamlit and legacy dependency deprecation warnings can appear during testing.

The [maintenance log](docs/MAINTENANCE_LOG.md) and [initial maintenance record](docs/INITIAL_MAINTENANCE.md) list completed work. The original [audit baseline](docs/review-baseline.json) remains a historical snapshot.
