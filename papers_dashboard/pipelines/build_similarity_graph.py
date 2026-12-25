import sqlite3, requests, time
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "asr_papers.db"
API_BASE = "https://api.semanticscholar.org/graph/v1/paper"
HEADERS  = {"Accept": "application/json"}

def main():
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()

    # load DOIs
    df = conn.execute("SELECT doi FROM papers WHERE doi IS NOT NULL;").fetchall()
    dois = [r[0] for r in df]

    # clear old edges
    cur.execute("DELETE FROM similarity_edges;")
    conn.commit()

    for doi in dois:
        url = f"{API_BASE}/{doi}/related?fields=paperId,externalIds,similarityScore"
        resp = requests.get(url, headers=HEADERS)
        if resp.status_code != 200:
            time.sleep(1)
            continue
        for rel in resp.json().get("data", []):
            rd = rel.get("externalIds", {}).get("DOI")
            score = rel.get("similarityScore", 0.0)
            # keep only relationships within our set
            if rd and rd in dois:
                a, b = sorted([doi, rd])
                cur.execute(
                    "INSERT OR IGNORE INTO similarity_edges (paper_a_doi, paper_b_doi, score) VALUES (?,?,?)",
                    (a, b, score)
                )
        conn.commit()
        time.sleep(1)

    conn.close()

if __name__ == "__main__":
    main()
