"""Narrow, version-checked fixes for PaperQA 5.21.0 on Windows.

Keep these outside site-packages so they survive environment recreation. Review
and remove them when upgrading PaperQA. No model or embedding calls occur here.
"""

import csv
import hashlib
import io
from importlib.metadata import version
from pathlib import Path
import pickle
import zlib

import anyio
from tantivy import Query
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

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

    def identity_hash(location, body):
        return hashlib.sha256((location + "\0" + body).encode("utf-8")).hexdigest()

    async def compatible_filecheck(self, filename, body=None):
        state = (await self.index_files).get(filename)
        return bool(state and (body is None or state in
                    {self.filehash(body), identity_hash(filename, body)}))

    async def identity_safe_add(self, index_doc, document=None, lock_acquisition_max_retries=1000):
        # Upstream keys cached Docs by extracted text alone. Distinct attachments
        # can have the same text, causing one citation/identity to overwrite another.
        # Keep old map entries readable; use identity + text for new cache objects.
        location = index_doc["file_location"]
        filehash = identity_hash(location, index_doc["body"])

        @retry(stop=stop_after_attempt(lock_acquisition_max_retries),
               wait=wait_random_exponential(multiplier=0.25, max=60),
               retry=retry_if_exception_type(search.AsyncRetryError))
        async def add():
            if (await self.index_files).get(location) == filehash:
                return
            try:
                # Persist the complete cached object before publishing its map entry.
                if document is not None:
                    directory = await self.docs_index_directory
                    target = Path(str(directory)) / f"{filehash}.{self.storage.extension()}"
                    await anyio.to_thread.run_sync(atomic_write, target, self.storage.write_to_string(document))
                async with self.writer() as writer:
                    writer.add_document(search.Document.from_dict(index_doc))
                (await self.index_files)[location] = filehash
                self.changed = True
            except ValueError as error:
                if "Failed to acquire Lockfile: LockBusy." in str(error):
                    raise search.AsyncRetryError("Failed to acquire lock") from error
                raise
        await add()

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

    async def save_checkpoint(self):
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

    async def atomic_save_index(self):
        # Concurrent parse-failure checkpoints must not replace a newer map with
        # an older snapshot, or compete for a Tantivy writer.
        if not hasattr(self, "_paperqa_ui_save_lock"):
            self._paperqa_ui_save_lock = anyio.Lock()
        async with self._paperqa_ui_save_lock:
            await save_checkpoint(self)

    async def exact_delete(self, file_location):
        # Existing schemas tokenize file_location. Upstream's exact-term delete
        # of "hash-metadata.pdf" matches no token, leaving stale retrieval hits.
        # Rebuild the small local retrieval table from stored records; embeddings
        # and cached Docs stay untouched. This also supports existing schemas.
        try:
            if self.changed:
                await self.save_index()
            native = await self.index
            native.reload()
            reader = native.searcher()
            records = [reader.doc(address) for _, address in
                       reader.search(Query.all_query(), limit=max(reader.num_docs, 1)).hits]
            async with self.writer() as writer:
                writer.delete_all_documents()
                for record in records:
                    if record.to_dict().get("file_location") != [str(file_location)]:
                        writer.add_document(record)
            await self.save_index()
            self._searcher = None
        except ValueError as error:
            if "Failed to acquire Lockfile: LockBusy." in str(error):
                raise search.AsyncRetryError("Failed to acquire lock") from error
            raise

    # Retain upstream's retry policy for Tantivy lock contention.
    search.SearchIndex.save_index = search.SearchIndex.save_index.retry.wraps(atomic_save_index)
    search.SearchIndex.add_document = identity_safe_add
    search.SearchIndex.filecheck = compatible_filecheck
    search.SearchIndex.delete_document = search.SearchIndex.delete_document.retry.wraps(exact_delete)
    search.SearchIndex.index_files = loaded_index_files
    search.maybe_get_manifest = utf8_manifest
    search._paperqa_ui_fixes = True
