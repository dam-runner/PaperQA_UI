"""Compatibility entry point; prefer tools/import_metadata.py for new workflows."""

from paperqa_ui.legacy_import import import_metadata, main

if __name__ == "__main__":
    main()
