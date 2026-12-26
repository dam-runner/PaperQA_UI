"""Append legacy metadata safely; this is not a Zotero synchronization tool."""

import argparse
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "legacy/data/metadata_trimmed.json"
DEFAULT_DATABASE = ROOT / "papers_dashboard" / "asr_papers.db"
COLUMNS = (
    "title", "genre", "authors", "year", "url", "publisher", "journal", "doi",
    "abstract", "doi_url", "formatted_citation", "citation_count", "source_quality",
    "link_attachments",
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    genre TEXT, authors TEXT, year INTEGER, url TEXT, publisher TEXT, journal TEXT,
    doi TEXT UNIQUE, abstract TEXT, doi_url TEXT, formatted_citation TEXT,
    citation_count INTEGER, source_quality TEXT, link_attachments TEXT,
    date_added DATE DEFAULT (DATE('now'))
);
"""


def normalize_doi(value):
    doi = (value or "").strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):].strip()
            break
    return doi or None


def integer_or_none(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_record(record):
    title = record.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Every record must have a nonempty title.")
    values = {column: record.get(column) or None for column in COLUMNS}
    values["title"] = title.strip()
    values["genre"] = record.get("genre") or "Unknown"
    authors = record.get("authors")
    values["authors"] = "; ".join(authors) if isinstance(authors, list) else authors or "Unknown"
    values["year"] = integer_or_none(record.get("year"))
    values["citation_count"] = integer_or_none(record.get("citation_count"))
    values["doi"] = normalize_doi(record.get("doi"))
    attachments = record.get("link_attachments")
    if isinstance(attachments, str):
        try:
            decoded = json.loads(attachments)
        except json.JSONDecodeError:
            decoded = [attachments]
        attachments = decoded if isinstance(decoded, list) else [attachments]
    values["link_attachments"] = json.dumps(attachments) if isinstance(attachments, list) else None
    # SQLite's TEXT affinity serializes numeric enrichment fields as strings.
    for column in COLUMNS:
        if column not in {"year", "citation_count"} and values[column] is not None:
            values[column] = str(values[column])
    return tuple(values[column] for column in COLUMNS)


def import_metadata(input_path=DEFAULT_INPUT, database_path=DEFAULT_DATABASE, *, dry_run=False):
    """Skip identical rows and reject ambiguous/conflicting records atomically.

    Legacy exports lack Zotero keys, so changed records require reconciliation.
    A dry run performs the same import against an in-memory copy of the database.
    """
    input_path, database_path = Path(input_path), Path(database_path)
    with input_path.open(encoding="utf-8-sig") as source:
        data = json.load(source)
    records = list(data.values()) if isinstance(data, dict) else data
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError("Expected a list of records or an object mapping keys to records.")
    incoming = [normalize_record(record) for record in records]

    if dry_run:
        conn = sqlite3.connect(":memory:")
        if database_path.exists():
            existing = sqlite3.connect(database_path.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                existing.backup(conn)
            finally:
                existing.close()
    else:
        conn = sqlite3.connect(database_path)
    inserted = skipped = 0
    try:
        with conn:
            conn.execute(SCHEMA)
            rows = conn.execute(f"SELECT {', '.join(COLUMNS)} FROM papers").fetchall()
            existing_rows = [normalize_record(dict(zip(COLUMNS, row))) for row in rows]
            for values in incoming:
                title, doi = values[0], values[COLUMNS.index("doi")]
                doi_matches = [row for row in existing_rows if doi and row[COLUMNS.index("doi")] == doi]
                title_matches = [row for row in existing_rows if row[0].casefold() == title.casefold()]
                matches = doi_matches or title_matches
                if matches:
                    if len(matches) == 1 and matches[0] == values:
                        skipped += 1
                        continue
                    raise ValueError(
                        f"Conflicting or ambiguous existing record: {title!r}. "
                        "No paper changes were committed. Reconcile metadata before importing."
                    )
                conn.execute(
                    f"INSERT INTO papers ({', '.join(COLUMNS)}) "
                    f"VALUES ({', '.join('?' for _ in COLUMNS)})",
                    values,
                )
                existing_rows.append(values)
                inserted += 1
        return {"read": len(incoming), "inserted": inserted, "skipped": skipped}
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--dry-run", action="store_true", help="Check an in-memory database copy; write nothing.")
    args = parser.parse_args()
    try:
        result = import_metadata(args.input, args.database, dry_run=args.dry_run)
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"Import failed: {error}\n")
    action = "Dry run" if args.dry_run else "Import"
    print(f"{action}: read {result['read']}, inserted {result['inserted']}, skipped {result['skipped']} ({args.database})")


if __name__ == "__main__":
    main()
