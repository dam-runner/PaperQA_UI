"""Read-only local Zotero intake, duplicate previews and managed PDF corpora."""

from collections import defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, url2pathname

from paperqa_ui.sources import (
    ZOTERO_KEY, atomic_write, corpus_lock, manifest_record, materialized_name, sha256_file,
)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LocalZotero:
    """GET-only client. Never requests a write key or follows library-controlled URLs."""

    def __init__(self):
        self.base = "http://127.0.0.1:23119/api/users/0"
        self.opener = build_opener(ProxyHandler({}), NoRedirect())
        self.server_id = None
        self.library_version = None

    def get(self, endpoint, *, text=False, **params):
        if not re.fullmatch(r"[A-Za-z0-9/]+", endpoint):
            raise ValueError("Invalid local API endpoint")
        url = f"{self.base}/{endpoint}?{urlencode(params)}"
        try:
            with self.opener.open(url, timeout=15) as response:
                # All requests are constructed locally; this is never a PDF download.
                if urlsplit(response.url).netloc != "127.0.0.1:23119":
                    raise ValueError("Unexpected API redirect")
                identity = response.headers.get("Zotero-Server-ID")
                version = response.headers.get("Last-Modified-Version")
                if self.server_id is not None and identity != self.server_id:
                    raise ValueError("Zotero server changed during refresh; retry")
                if identity is not None:
                    self.server_id = identity
                if not text and version is not None:
                    if self.library_version is not None and version != self.library_version:
                        raise ValueError("Zotero library changed during refresh; retry")
                    self.library_version = version
                content = response.read().decode("utf-8")
                return (content if text else json.loads(content)), response.headers
        except HTTPError as error:
            if error.code == 403:
                raise ValueError("Enable Zotero Settings > Advanced > Allow other applications on this computer to communicate with Zotero") from None
            raise ValueError(f"Zotero GET {endpoint}: HTTP {error.code}") from None
        except URLError as error:
            raise ValueError(f"Cannot reach local Zotero; leave Zotero running ({error.reason})") from None

    def all(self, endpoint):
        rows, seen, start, total = [], set(), 0, None
        while True:
            page, headers = self.get(endpoint, format="json", limit=100, start=start, sort="dateAdded", direction="asc")
            if not isinstance(page, list):
                raise ValueError("Unexpected Zotero page")
            reported = int(headers.get("Total-Results", len(page)))
            if total is not None and total != reported:
                raise ValueError("Zotero result count changed during pagination; retry")
            total = reported
            for row in page:
                key = row.get("key", "")
                if not ZOTERO_KEY.fullmatch(key) or key in seen:
                    raise ValueError("Invalid or repeated Zotero key during pagination; retry")
                seen.add(key)
                rows.append(row)
            start += len(page)
            if start >= total:
                return rows
            if not page:
                raise ValueError("Incomplete Zotero pagination")

    def attachment_path(self, key):
        if not ZOTERO_KEY.fullmatch(key):
            raise ValueError("Invalid attachment key")
        content, _ = self.get(f"items/{key}/file/view/url", text=True)
        url = urlsplit(content.strip())
        if url.scheme != "file" or url.netloc not in {"", "localhost"}:
            raise ValueError("Attachment did not resolve to a local file URL")
        path = Path(url2pathname(url.path))
        if not path.is_absolute():
            raise ValueError("Attachment path is not absolute")
        return path.resolve()


def collection_selection(collections, requested):
    selected = []
    for name in requested:
        candidates = [row for row in collections if row["key"] == name or row["data"]["name"].casefold() == name.casefold()]
        if len(candidates) != 1:
            raise ValueError(f"Collection {name!r} is missing or ambiguous; use its key from --list-collections")
        selected.append(candidates[0])
    return selected


def read_collection(client, collection, collections):
    """Include descendants and deduplicate membership; never merge bibliographic items."""
    keys = {collection["key"]}
    while True:
        expanded = keys | {row["key"] for row in collections if row["data"].get("parentCollection") in keys}
        if keys == expanded:
            break
        keys = expanded
    rows = {}
    for key in sorted(keys):
        for row in client.all(f"collections/{key}/items"):
            data = row["data"]
            kind = data.get("itemType")
            if data.get("deleted") or kind in {"note", "annotation"}:
                continue
            if kind == "attachment" and data.get("contentType") != "application/pdf":
                continue
            if row["key"] in rows and row != rows[row["key"]]:
                raise ValueError("Conflicting item snapshots; retry")
            rows[row["key"]] = row
    return rows


def catalog_records(rows, client, path_cache):
    items, sources = {}, {}
    for key, row in sorted(rows.items()):
        data = row["data"]
        if data.get("itemType") == "attachment" and data.get("parentItem"):
            continue
        creators = data.get("creators", [])
        items[key] = {
            "item_key": key, "title": data.get("title", "Untitled Zotero item"),
            "authors": [creator.get("name") or ", ".join(filter(None, [creator.get("lastName"), creator.get("firstName")]))
                        for creator in creators if creator.get("creatorType", "author") == "author"],
            "year": (re.search(r"\b(?:18|19|20)[0-9]{2}\b", data.get("date", "")) or [None])[0],
            "doi": data.get("DOI", "").strip() or None,
            "item_type": data.get("itemType"), "collections": data.get("collections", []),
            "version": row.get("version", data.get("version")),
        }
    for key, row in sorted(rows.items()):
        data = row["data"]
        if data.get("itemType") != "attachment":
            continue
        parent = data.get("parentItem") or key
        if parent not in items:
            raise ValueError(f"Attachment {key} has no parent record in the selected snapshot")
        if key not in path_cache:
            path, digest, status, detail = None, None, "available", None
            if data.get("linkMode") == "linked_url":
                status, detail = "url_only", "URL-only PDF link; no local file to index"
            else:
                try:
                    path = client.attachment_path(key)
                    with path.open("rb") as pdf:
                        if b"%PDF-" not in pdf.read(1024):
                            raise ValueError("File lacks a PDF header")
                    digest = sha256_file(path)
                except (OSError, ValueError) as error:
                    status, detail = "unavailable", str(error)
            path_cache[key] = (path, digest, status, detail)
        path, digest, status, detail = path_cache[key]
        source_id = f"zotero-user-personal-{parent}-{key}"
        sources[source_id] = {
            "source_id": source_id, "item_key": parent, "attachment_key": key,
            "attachment_path": str(path) if path else None, "sha256": digest,
            "link_mode": data.get("linkMode"),
            "status": status, "detail": detail, "identity_basis": "local_api",
        }
    return items, sources


def normalized_doi(value):
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value.strip(), flags=re.I).casefold()


def normalized_title(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def duplicate_preview(items, sources):
    """Evidence groups, not merge decisions. Cross-type/title-only groups stay reviewable."""
    hashes = defaultdict(set)
    by_item = defaultdict(set)
    for source in sources.values():
        if source["sha256"]:
            hashes[source["sha256"]].add(source["item_key"])
            by_item[source["item_key"]].add(source["sha256"])
    groups = defaultdict(set)
    for key, item in items.items():
        if item.get("doi"):
            groups[("same_doi", normalized_doi(item["doi"]))].add(key)
        title = normalized_title(item["title"])
        if len(title) >= 20:
            groups[("same_title_review", title)].add(key)
    for digest, keys in hashes.items():
        groups[("identical_pdf", digest)].update(keys)
    result = []
    for (basis, identity), keys in sorted(groups.items()):
        if len(keys) < 2:
            continue
        records = [items[key] for key in sorted(keys)]
        dois = {normalized_doi(item["doi"]) for item in records if item.get("doi")}
        result.append({
            "basis": basis, "identity": identity,
            "cross_item_type": len({item.get("item_type") for item in records}) > 1,
            "conflicting_dois": len(dois) > 1,
            "pdf_on_some_records_only": 0 < sum(bool(by_item[item["item_key"]]) for item in records) < len(records),
            "items": [{**item, "available_pdf_count": len(by_item[item["item_key"]]),
                       "zotero_url": f"zotero://select/library/items/{item['item_key']}"} for item in records],
            "action": "review_only",
        })
    return result


def make_registry(items, sources, directory, library, collection, rows):
    by_hash = defaultdict(list)
    for source_id, source in sources.items():
        if source["sha256"]:
            by_hash[source["sha256"]].append(source_id)
    files = {}
    for digest, matching in sorted(by_hash.items()):
        matching.sort()
        file = {
            "sha256": digest, "source_ids": matching,
            "docname": matching[0] if len(matching) == 1 else "local-" + digest,
            "fallback_title": f"Shared PDF ({len(matching)} Zotero attachments)",
        }
        files[materialized_name(file, items, sources)] = file
    registry_path = directory / "sources.json"
    raw_hash = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return {
        "schema_version": 1, "index_policy": "content-metadata-filenames-v1",
        "library": library, "collection": collection,
        "snapshot_sha256": raw_hash, "papers_directory": str((directory / "papers").resolve()),
        "manifest_name": registry_path.with_suffix(".manifest.csv").name,
        "items": items, "sources": sources, "files": files,
    }


def refresh_preview(registry, directory):
    previous_path = directory / "sources.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
    previous_files = previous.get("files", {})
    current_files = registry["files"]
    return {
        "collection": registry["collection"]["name"], "items": len(registry["items"]),
        "pdf_attachments": len(registry["sources"]), "unique_available_pdfs": len(current_files),
        "unavailable_pdfs": sum(source["status"] == "unavailable" for source in registry["sources"].values()),
        "url_only_pdf_links": sum(source["status"] == "url_only" for source in registry["sources"].values()),
        "items_without_available_pdf": len(set(registry["items"]) - {source["item_key"] for source in registry["sources"].values() if source["sha256"]}),
        "new_or_changed_files": len(set(current_files) - set(previous_files)),
        "unchanged_files": len(set(current_files) & set(previous_files)),
        "removed_or_replaced_files": len(set(previous_files) - set(current_files)),
        "unavailable_attachments": [
            {"item_key": source["item_key"], "attachment_key": source["attachment_key"],
             "title": registry["items"][source["item_key"]]["title"], "detail": source["detail"]}
            for source in registry["sources"].values() if source["status"] != "available"
        ],
        "duplicate_groups": duplicate_preview(registry["items"], registry["sources"]),
    }


def copy_verified(source, target, digest):
    if target.exists() and sha256_file(target) == digest:
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".pdf-", delete=False) as output:
            temporary = Path(output.name)
            check = hashlib.sha256()
            with Path(source).open("rb") as pdf:
                while block := pdf.read(1024 * 1024):
                    check.update(block)
                    output.write(block)
            output.flush()
            os.fsync(output.fileno())
        if check.hexdigest() != digest:
            raise ValueError("Zotero PDF changed while copying; retry refresh")
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def publish_collection(registry, directory, rows):
    """Only modifies managed derived files; original attachments are always read-only."""
    directory = directory.resolve()
    papers = directory / "papers"
    if Path(registry["papers_directory"]).resolve() != papers.resolve() or papers.is_symlink():
        raise ValueError("Invalid managed corpus directory")
    if not registry["files"]:
        raise ValueError("No available PDFs; keeping the previous prepared corpus")
    with corpus_lock(directory):
        papers.mkdir(parents=True, exist_ok=True)
        # A failed refresh stays blocked until a complete retry succeeds.
        incomplete = directory / ".refresh-incomplete"
        atomic_write(incomplete, b"Retry tools/refresh_zotero.py before querying this corpus.\n")
        for filename, file in registry["files"].items():
            if filename != materialized_name(file, registry["items"], registry["sources"]):
                raise ValueError("Invalid managed filename")
            source = registry["sources"][file["source_ids"][0]]["attachment_path"]
            copy_verified(source, papers / filename, file["sha256"])
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=["file_location", "docname", "dockey", "citation", "title", "fields_to_overwrite_from_metadata"], lineterminator="\n")
        writer.writeheader()
        for filename, file in sorted(registry["files"].items()):
            writer.writerow(manifest_record(filename, file, registry["items"], registry["sources"]))
        manifest = stream.getvalue().encode("utf-8")
        registry["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
        # Remove only this tool's addressed PDF copies, never arbitrary user files.
        for old in papers.iterdir():
            if old.name not in registry["files"]:
                if old.is_file() and re.fullmatch(r"[0-9a-f]{64}-[0-9a-f]{20}\.pdf", old.name) and old.resolve().is_relative_to(papers.resolve()):
                    old.unlink()
                else:
                    raise ValueError(f"Unexpected file in managed corpus: {old.name}")
        atomic_write(directory / registry["manifest_name"], manifest)
        atomic_write(directory / "snapshot.json", (json.dumps(rows, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))
        atomic_write(directory / "sources.json", (json.dumps(registry, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))
        incomplete.unlink()


def review_markdown(reports):
    def plain(value):
        return re.sub(r"([\\`*_{}\[\]<>|])", r"\\\1", str(value)).replace("\n", " ")

    lines = ["# Zotero duplicate and attachment review", "", "Read-only evidence, not merge decisions. Groups can overlap. No Zotero items were changed.", ""]
    for report in reports:
        lines += [f"## {plain(report['collection'])}", "",
                  f"{report['items']} records; {report['unique_available_pdfs']} unique available PDFs; {report['url_only_pdf_links']} URL-only PDF links; {report['unavailable_pdfs']} unavailable PDF files.", ""]
        for number, group in enumerate(report["duplicate_groups"], 1):
            flags = [name for name in ("cross_item_type", "conflicting_dois", "pdf_on_some_records_only") if group[name]]
            lines += [f"### Group {number}: {group['basis']}", "", f"Review flags: {', '.join(flags) or 'same-type candidate; still requires review'}.", ""]
            for item in group["items"]:
                lines.append(f"- [{item['item_key']}]({item['zotero_url']}) — {plain(item['title'])}; {plain(item.get('item_type'))}; {item['available_pdf_count']} available PDF(s); DOI: {plain(item.get('doi') or 'none')}")
            lines.append("")
        lines += ["### Attachments without local PDF files", ""]
        for source in report["unavailable_attachments"]:
            lines.append(f"- [{source['attachment_key']}](zotero://select/library/items/{source['attachment_key']}) — {plain(source['title'])}: {plain(source['detail'])}")
        lines.append("")
    return "\n".join(lines) + "\n"
