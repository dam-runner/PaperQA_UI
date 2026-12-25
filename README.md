**PaperQA_UI**

A local research prototype with two Streamlit interfaces: a paper metadata dashboard and a PaperQA PDF chat. See the [review and improvement plan](docs/IMPROVEMENT_PLAN.md) for the longer-term Zotero workflow.

Run these PowerShell commands from the project root using the existing Python 3.13 environment:

```powershell
# Browse the existing library; no model API key is needed.
.\venv\Scripts\python.exe -m streamlit run papers_dashboard/app.py

# Query the configured PDF folder; requires OPENAI_API_KEY and PAPERS_PATH in .env.
.\venv\Scripts\python.exe -m streamlit run app.py
```

For a first-time setup, use [.env.example](.env.example) as the template for `.env`; keep credentials in that ignored file. Relative `PAPERS_PATH` values are resolved from the project root. Opening chat reads existing metadata or uses filenames as fallback; metadata enrichment is performed separately by the existing scripts. Sending a question can invoke paid model/embedding services.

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

This remains a conservative append importer for legacy exports: it does not refresh existing metadata, remove records, repair old duplicates, or synchronize Zotero. Stable Zotero item/attachment identities remain a separate next step. The dashboard opens its database read-only and reports missing, invalid, or empty databases clearly. Graph-building scripts remain experimental and require API contract repairs before use.

**Checks**

```powershell
.\venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
.\venv\Scripts\python.exe -m pip check
```

Tests exercise import repeatability and rollback, dry runs, Streamlit filters/counts, empty and missing libraries, HTML escaping, and real PaperQA preset/custom validation. App tests use synthetic databases and block socket connections. They do not submit questions or evaluate research-answer quality. Streamlit and legacy dependency deprecation warnings can appear during testing.

The [initial maintenance record](docs/INITIAL_MAINTENANCE.md) lists completed fixes and their verification. The original [audit baseline](docs/review-baseline.json) remains a historical snapshot.
