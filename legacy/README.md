**Historical material**

- `data/`: original CSV/JSON exports, backups and mismatch/completeness reports.
- `scripts/`: older extraction/enrichment experiments. These can call external services and overwrite relative output paths; they are not the current ingestion workflow.
- `dashboard/`: original notebook/checkpoint and supporting exports/mappings. Their historical relative paths have not been adapted for execution here.

Files were moved without altering their original contents. Git history retains their previous locations. The local move/hash record is `data/maintenance/reorganization.json` at the project root (ignored).

The supported research workflow is documented in the root README and implemented in `paperqa_ui/` and `tools/`. The dashboard application and its database remain in `papers_dashboard/`. The CSV preparation fallback defaults to `legacy/data/zotero.csv`; the dashboard importer defaults to `legacy/data/metadata_trimmed.json`.
