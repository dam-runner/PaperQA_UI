"""Narrow, version-checked fixes for PaperQA 5.21.0 on Windows.

Keep these outside site-packages so they survive environment recreation. Review
and remove them when upgrading PaperQA. No model or embedding calls occur here.
"""

import csv
import io
from importlib.metadata import version
from pathlib import Path
import pickle
import zlib

import anyio

from paperqa_ui.sources import atomic_write


def install_paperqa_fixes():
    from paperqa.agents import search
    from paperqa_ui.embedding_compat import install_embedding_fix

    install_embedding_fix()

    if getattr(search, "_paperqa_ui_fixes", False):
        return
    if version("paper-qa") != "5.21.0":
        raise RuntimeError("Review paperqa_ui/compatibility.py before using a different PaperQA version.")

    original_manifest = search.maybe_get_manifest
    original_index_files = search.SearchIndex.index_files.fget

    @property
    async def loaded_index_files(self):
        # Upstream treats {} as "not loaded". Removing the last indexed document
        # therefore reloads the old on-disk map and resurrects the removed entry.
        if not getattr(self, "_paperqa_ui_files_loaded", False):
            result = await original_index_files(self)
            self._paperqa_ui_files_loaded = True
            return result
        return self._index_files

    async def utf8_manifest(filename):
        if not filename or filename.suffix != ".csv":
            return await original_manifest(filename)
        # Upstream uses the Windows locale and silently discards failed reads.
        # Preserve Unicode citations and fail closed instead of guessing metadata.
        async with await anyio.open_file(filename, "r", encoding="utf-8-sig") as source:
            content = await source.read()
        rows = list(csv.DictReader(io.StringIO(content)))
        manifest = {row["file_location"]: row for row in rows if row.get("file_location")}
        if not manifest or len(manifest) != len(rows):
            raise ValueError(f"Empty, duplicate, or missing file locations in manifest: {filename}")
        return manifest

    async def atomic_save_index(self):
        try:
            async with self.writer(reset=True) as writer:
                writer.commit()
                writer.wait_merging_threads()
        except ValueError as error:
            if "Failed to acquire Lockfile: LockBusy." in str(error):
                raise search.AsyncRetryError("Failed to acquire lock") from error
            raise
        # Read/serialize BEFORE opening a replacement. Upstream truncates files.zip
        # before reading index_files; an empty dictionary triggers a reread of it.
        content = zlib.compress(pickle.dumps(await self.index_files))
        target = Path(str(await self.file_index_filename))
        await anyio.to_thread.run_sync(atomic_write, target, content)
        self.changed = False

    # Retain upstream's retry policy for Tantivy lock contention.
    search.SearchIndex.save_index = search.SearchIndex.save_index.retry.wraps(atomic_save_index)
    search.SearchIndex.index_files = loaded_index_files
    search.maybe_get_manifest = utf8_manifest
    search._paperqa_ui_fixes = True
