import sqlite3, requests, time
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "asr_papers.db"
API_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
HEADERS = {"Accept": "application/json"}
FIELDS  = ["externalIds", "references.externalIds", "citations.externalIds"]
CHUNK   = 100

def chunk(it, size):
    for i in range(0, len(it), size):
        yield it[i:i+size]

def main():
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()

    # 1) load all DOIs we currently have
    dois = [row[0] for row in cur.execute("SELECT doi FROM papers WHERE doi IS NOT NULL;")]

    # 2) clear old edges
    cur.execute("DELETE FROM citation_edges;")
    conn.commit()

    doi_set = set(dois)
    for batch in chunk(dois, CHUNK):
        payload = {"ids": batch, "fields": FIELDS}
        resp = requests.post(API_URL, json=payload, headers=HEADERS)
        resp.raise_for_status()
        for paper in resp.json()["data"]:
            src = paper.get("externalIds", {}).get("DOI")
            if not src or src not in doi_set:
                continue

            # references = papers that src *cites*
            for r in paper.get("references", []):
                rd = r.get("externalIds", {}).get("DOI")
                if rd in doi_set:
                    cur.execute(
                        "INSERT OR IGNORE INTO citation_edges (source_doi, target_doi) VALUES (?,?)",
                        (src, rd)
                    )

            # citations = papers *citing* src
            for c in paper.get("citations", []):
                cd = c.get("externalIds", {}).get("DOI")
                if cd in doi_set:
                    cur.execute(
                        "INSERT OR IGNORE INTO citation_edges (source_doi, target_doi) VALUES (?,?)",
                        (cd, src)
                    )

        conn.commit()
        time.sleep(1)   # gentle pacing

    conn.close()

if __name__ == "__main__":
    main()
