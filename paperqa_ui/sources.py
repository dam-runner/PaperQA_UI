"""Read-only Zotero-export identities and content-verified PaperQA citations."""

import csv
from contextlib import contextmanager, nullcontext
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import tempfile
import time

SUPPORTED_FILES = {".pdf", ".txt", ".html", ".md"}  # PaperQA 5.21 directory reader
ZOTERO_KEY = re.compile(r"[A-Z0-9]{8}\Z")


def sha256_file(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def atomic_write(path, raw):
    path = Path(path)
    if path.exists() and path.read_bytes() == raw:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".sources-", delete=False) as output:
            temporary = Path(output.name)
            output.write(raw)
            output.flush()
            os.fsync(output.fileno())
        # Windows readers/virus scanners can briefly deny replacement. Retain the
        # old file and retry only sharing/access failures, with a bounded delay.
        for attempt in range(7):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 6:
                    raise
                time.sleep(0.02 * 2 ** attempt)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def storage_attachment_key(path):
    """Stored Zotero attachments use storage/<attachment key>/<filename>.

    Linked-file names do not establish an attachment key.
    """
    parts = PureWindowsPath(str(path)).parts
    if len(parts) >= 3 and parts[-3].lower() == "storage" and ZOTERO_KEY.fullmatch(parts[-2]):
        return parts[-2]
    return None


def citation_text(item):
    return ". ".join(str(value) for value in (
        "; ".join(item["authors"]), item["year"], item["title"], item["doi"],
    ) if value)


def manifest_record(relative, file, items, sources):
    item = items[sources[file["source_ids"][0]]["item_key"]] if len(file["source_ids"]) == 1 else None
    fallback = file.get("fallback_title", Path(relative).stem)
    return {
        "file_location": str(Path(relative)), "docname": file["docname"], "dockey": file["sha256"],
        "citation": citation_text(item) if item else fallback,
        "title": item["title"] if item else fallback,
        "fields_to_overwrite_from_metadata": "",
    }


def materialized_name(file, items, sources):
    metadata = manifest_record("unused.pdf", file, items, sources)
    metadata.pop("file_location")
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return f"{file['sha256']}-{digest[:20]}.pdf"


@contextmanager
def corpus_lock(directory):
    """One refresh/query at a time; a crash leaves a visible lock for inspection."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".corpus.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ValueError(f"Corpus is busy: {lock}. If a process crashed, stop it before removing this lock.") from None
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write(str(os.getpid()))
        yield
    finally:
        lock.unlink()


def prepare_sources(csv_path, papers_directory, output_path, *, library_type, library_id):
    """Create a local registry/manifest; never modify Zotero or corpus files.

    For personal libraries without a known account ID, 'personal' is a local
    namespace, not an invented Zotero user ID. Group libraries need a numeric ID.
    """
    csv_path, papers_directory, output_path = Path(csv_path).resolve(), Path(papers_directory).resolve(), Path(output_path).resolve()
    if library_type not in {"user", "group"} or not re.fullmatch(r"[A-Za-z0-9_-]+", library_id):
        raise ValueError("Invalid library type or namespace")
    if library_type == "group" and not library_id.isdecimal():
        raise ValueError("A group library needs its numeric Zotero group ID")
    if not papers_directory.is_dir():
        raise ValueError("The configured papers directory is unavailable")
    items, sources = {}, {}
    with csv_path.open(encoding="utf-8-sig", newline="") as exported:
        reader = csv.DictReader(exported)
        if not {"Key", "Title", "File Attachments"}.issubset(reader.fieldnames or []):
            raise ValueError("Zotero export must include Key, Title, and File Attachments")
        for row in reader:
            key = row["Key"].strip()
            if not ZOTERO_KEY.fullmatch(key) or key in items:
                raise ValueError("Missing, invalid, or repeated Zotero item key")
            item = {
                "item_key": key, "title": row["Title"].strip(),
                "authors": [author.strip() for author in row.get("Author", "").split(";") if author.strip()],
                "year": row.get("Publication Year", "").strip() or None,
                "doi": row.get("DOI", "").strip() or None,
            }
            items[key] = item
            for value in row["File Attachments"].split(";"):
                if not value.strip() or Path(value.strip()).suffix.lower() != ".pdf":
                    continue
                path = Path(value.strip()).expanduser()
                if not path.is_absolute():
                    path = csv_path.parent / path
                attachment_key = storage_attachment_key(path)
                path = path.resolve()
                attachment_id = attachment_key or "linked-" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
                source_id = f"zotero-{library_type}-{library_id}-{key}-{attachment_id}"
                digest, status = None, "available"
                try:
                    digest = sha256_file(path)
                except FileNotFoundError:
                    status = "missing"
                except OSError:
                    status = "inaccessible"
                source = {
                    "source_id": source_id, "item_key": key, "attachment_key": attachment_key,
                    "attachment_path": str(path), "sha256": digest, "status": status,
                    "identity_basis": "export_storage_path" if attachment_key else "export_linked_path",
                }
                if source_id in sources and sources[source_id] != source:
                    raise ValueError("Conflicting attachment identity in export")
                sources[source_id] = source

    by_hash = {}
    for source in sources.values():
        if source["sha256"]:
            by_hash.setdefault(source["sha256"], []).append(source["source_id"])
    files = {}
    for path in sorted(papers_directory.rglob("*")):
        if path.suffix not in SUPPORTED_FILES or not path.is_file():
            continue
        if not path.resolve().is_relative_to(papers_directory):
            raise ValueError("A corpus file resolves outside the papers directory")
        digest = sha256_file(path)
        matching = sorted(by_hash.get(digest, []))
        docname = matching[0] if len(matching) == 1 else "local-" + digest
        files[path.relative_to(papers_directory).as_posix()] = {
            "sha256": digest, "docname": docname, "source_ids": matching,
        }
    if not files:
        raise ValueError("No supported corpus files found")

    manifest_path = output_path.with_suffix(".manifest.csv")
    stream = io.StringIO(newline="")
    fields = ["file_location", "docname", "dockey", "citation", "title", "fields_to_overwrite_from_metadata"]
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for relative, file in files.items():
        writer.writerow(manifest_record(relative, file, items, sources))
    manifest_raw = stream.getvalue().encode("utf-8")
    registry = {
        "schema_version": 1, "library": {"type": library_type, "id": library_id},
        "csv_sha256": sha256_file(csv_path), "papers_directory": str(papers_directory),
        "manifest_name": manifest_path.name, "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "items": items, "sources": sources, "files": files,
    }
    # Registry is committed last. Readers reject a mismatched pair after interruption.
    atomic_write(manifest_path, manifest_raw)
    atomic_write(output_path, (json.dumps(registry, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    return registry


class SourceRegistry:
    def __init__(self, path, papers_directory):
        self.path = Path(path).resolve()
        raw = self.path.read_bytes()
        self.data = json.loads(raw.decode("utf-8"))
        self.fingerprint = hashlib.sha256(raw).hexdigest()
        self.root = Path(papers_directory).resolve()
        if self.data.get("schema_version") != 1 or Path(self.data["papers_directory"]).resolve() != self.root:
            raise ValueError("Prepared sources belong to a different corpus; prepare them again")
        name = self.data["manifest_name"]
        if Path(name).name != name:
            raise ValueError("Invalid prepared manifest path")
        self.manifest_path = self.path.with_name(name)
        if sha256_file(self.manifest_path) != self.data["manifest_sha256"]:
            raise ValueError("Prepared registry and manifest disagree; prepare them again")
        if self.data.get("index_policy") == "content-metadata-filenames-v1":
            for relative, file in self.data["files"].items():
                if relative != materialized_name(file, self.data["items"], self.data["sources"]):
                    raise ValueError("Managed corpus filename does not match content/metadata identity")

    def query_guard(self):
        return corpus_lock(self.path.parent) if self.data.get("index_policy") else nullcontext()

    def corpus_path(self, relative):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Source path resolves outside the corpus")
        return path

    def verify_corpus(self):
        if self.data.get("index_policy") and (self.path.parent / ".refresh-incomplete").exists():
            raise ValueError("A Zotero refresh was interrupted; repeat the refresh before querying")
        if hashlib.sha256(self.path.read_bytes()).hexdigest() != self.fingerprint or sha256_file(self.manifest_path) != self.data["manifest_sha256"]:
            raise ValueError("Prepared sources changed; reload the app before querying")
        current = {
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*") if path.suffix in SUPPORTED_FILES and path.is_file()
        }
        if current != set(self.data["files"]):
            raise ValueError("Corpus files changed; run tools/prepare_zotero.py again before querying")
        for relative, file in self.data["files"].items():
            if sha256_file(self.corpus_path(relative)) != file["sha256"]:
                raise ValueError("Corpus content changed; run tools/prepare_zotero.py again before querying")

    def configure(self, settings):
        settings.agent.index.manifest_file = str(self.manifest_path)
        # Trusted Zotero citations replace guessed citations and external enrichment.
        settings.parsing.use_doc_details = False
        if self.data.get("index_policy") == "content-metadata-filenames-v1":
            partition = hashlib.sha256(json.dumps(self.data["library"], sort_keys=True).encode("utf-8")).hexdigest()[:16]
            settings.agent.index.name = f"zotero-managed-v1-{partition}-{settings.get_index_name()}"
        else:
            settings.agent.index.name = f"zotero-v1-{self.fingerprint[:16]}-{settings.get_index_name()}"

    def resolve(self, context):
        doc = context.text.doc
        name = getattr(doc, "docname", "")
        candidates = [(relative, file) for relative, file in self.data["files"].items() if file["docname"] == name]
        result = {"title": getattr(doc, "citation", "") or name or "Unresolved source", "pages": None,
                  "item_url": None, "pdf_url": None, "download": None, "filename": None,
                  "message": "Source identity could not be verified; no file link was guessed."}
        if not candidates or any(str(getattr(doc, "dockey", "")) != file["sha256"] for _, file in candidates):
            return result
        chosen = None
        for relative, file in candidates:
            try:
                content = self.corpus_path(relative).read_bytes()
            except OSError:
                continue
            if hashlib.sha256(content).hexdigest() == file["sha256"]:
                chosen = relative, file, content
                break
        if chosen is None:
            result["message"] = "The cited local file changed or is unavailable; its page link is withheld."
            return result
        relative, file, content = chosen
        result.update(download=content, filename=Path(relative).name, title=Path(relative).stem)
        pages = re.fullmatch(re.escape(name) + r" pages ([1-9][0-9]*)(?:-([1-9][0-9]*))?", context.text.name)
        if pages and Path(relative).suffix == ".pdf":
            start, end = int(pages[1]), int(pages[2] or pages[1])
            if start <= end:
                result["pages"] = (start, end)
        if len(file["source_ids"]) != 1:
            result["message"] = ("Multiple Zotero attachments match this PDF; no item was selected."
                                 if file["source_ids"] else "No verified Zotero attachment match; local file only.")
            result["matching_items"] = [
                {"title": self.data["items"][self.data["sources"][source_id]["item_key"]]["title"],
                 "item_url": "zotero://select/" + ("library" if self.data["library"]["type"] == "user" else f"groups/{self.data['library']['id']}")
                    + "/items/" + self.data["sources"][source_id]["item_key"]}
                for source_id in file["source_ids"]
            ]
            return result
        source = self.data["sources"][file["source_ids"][0]]
        item = self.data["items"][source["item_key"]]
        library = self.data["library"]
        scope = "library" if library["type"] == "user" else f"groups/{library['id']}"
        result.update(title=item["title"], item_url=f"zotero://select/{scope}/items/{item['item_key']}")
        result["message"] = "PDF content matches the prepared Zotero attachment."
        if source["attachment_key"]:
            try:
                current = sha256_file(source["attachment_path"])
            except OSError:
                current = None
            if current == file["sha256"]:
                result["pdf_url"] = f"zotero://open-pdf/{scope}/items/{source['attachment_key']}"
                if result["pages"]:
                    result["pdf_url"] += f"?page={result['pages'][0]}"
            else:
                result["message"] = "Zotero attachment is unavailable or changed; use the verified local copy."
        else:
            result["message"] = "Linked PDF verified; its attachment key is absent from the CSV. Item link only."
        return result


def evidence_anchor(history_index, context_index):
    return f"evidence-{history_index}-{context_index}"


def link_answer(answer, contexts, history_index):
    """Link only exact retrieved passage names to evidence cards, never guessed refs."""
    names = {context.text.name: (evidence_anchor(history_index, index), index + 1)
             for index, context in enumerate(contexts) if context.text.name}
    if not names:
        return answer
    alternatives = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    pattern = r"(?<![\w-])(?:" + alternatives + r")(?![\w-])"
    return re.sub(pattern, lambda match: f"[Source {names[match[0]][1]}](#{names[match[0]][0]})", answer)
