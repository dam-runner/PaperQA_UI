#!/usr/bin/env python3
import sqlite3
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "asr_papers.db"

DDL = """
-- citation_edges: who cites whom
CREATE TABLE IF NOT EXISTS citation_edges (
  source_doi  TEXT NOT NULL,
  target_doi  TEXT NOT NULL,
  PRIMARY KEY (source_doi, target_doi)
);

-- similarity_edges: undirected similarity links
CREATE TABLE IF NOT EXISTS similarity_edges (
  paper_a_doi TEXT NOT NULL,
  paper_b_doi TEXT NOT NULL,
  score       REAL NOT NULL,
  PRIMARY KEY (paper_a_doi, paper_b_doi)
);
"""

def main():
    conn = sqlite3.connect(DB)
    cur  = conn.cursor()
    cur.executescript(DDL)
    conn.commit()
    conn.close()
    print("✅ Created citation_edges & similarity_edges (if not existed).")

if __name__ == "__main__":
    main()
