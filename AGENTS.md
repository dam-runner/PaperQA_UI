Be concise and direct. Keep changes focused; preserve user edits and source data.

- Active code is in `paperqa_ui/`; commands are in `tools/`; archived scripts/exports are in `legacy/`. Keep root launch entry points and the dashboard database paths stable. See `docs/PROJECT_STRUCTURE.md`.
- Use the existing `venv` and pinned dependencies. Run `python -X utf8 -m unittest discover -s tests -v` with its interpreter. Keep model calls out of offline tests.
- Zotero is the bibliographic source of truth. Preserve library/item/attachment identity; verify file matches by content. Do not silently guess citations or merge ambiguous records.
- Maintain one root `progress.json` under hub contract 2.0. Project: `paperqa-ui`; designated writer: `paperqa-ui-coordinator`. Reuse these IDs. Give each working run a unique `run_id`.
- Read the current report first. Preserve existing events exactly, add persistent event IDs, and increment `report_revision` only for changed content. Use actual timestamps, honest evidence/basis, and unknown dates when appropriate. Keep reports concise and retain events cumulatively.
- Publish with `tools/update_progress.py` and the hub's authorized `tools/validate_report.py`, validating against the previous report before atomic replacement. Contract: `../../../phd-strategy-local/coordination/CONTRACT.md`.
- Keep technical history in `docs/MAINTENANCE_LOG.md`. Reports/evidence grant no access, collection, contact, publication, or deployment permission. Hub collection is separately controlled; do not enable it from this repository.
