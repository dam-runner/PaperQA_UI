**Initial maintenance — 24 December 2026**

This pass addresses straightforward correctness and reproducibility issues from the [review](IMPROVEMENT_PLAN.md). It retains PaperQA 5.21.0, Streamlit 1.45.1, the existing database schema, and the two app interfaces. Changes start from commit `10966f4`; the prior Connected Papers embed edits are included in that commit and preserved.

| Change | Result |
| --- | --- |
| Database paths | Dashboard, loader, and graph scripts resolve the same `papers_dashboard/asr_papers.db` from their source locations. The dashboard uses read-only connections and handles missing/invalid/empty libraries. |
| Legacy import | Importing the module has no side effects. An explicit CLI supports dry runs, accurate inserted/skipped counts, normalized exact matches, and rollback on conflicts. Repeated imports of papers without DOIs no longer append duplicates. |
| Chat settings | Profiles load through the actual PaperQA profile API. Custom settings use the installed schema, valid chunk overlap, and textual summary length. Unsupported section chunking and the ignored separate summary-temperature control were removed. Resolved models and evidence limits are shown. |
| Chat startup | `.env`, PDF paths, and metadata resolve from the project root. Startup no longer performs automatic Crossref enrichment or writes fallback metadata. The unused price table was removed; existing session cost reporting remains. |
| Dashboard correctness | Unknown-year records are included by default; single-year/all-undated libraries work; searches treat punctuation literally; result counts use the library total. Unknown citations stay blank, zero citations have a chart bucket, and missing-count captions use all papers. |
| HTML rendering | Bibliographic text and abstracts are escaped; generated links use validated HTTP(S) schemes and escaped attributes. Existing table styling and external map embeds are retained. |
| Setup | Direct dependency versions are declared. Setuptools matches the installed 80.9.0 version rather than the old 58.1.0 pin; `pip` is no longer an application dependency. Added environment template, launch instructions, and ignores for `.venv` and notebook checkpoints. No packages were installed or upgraded. |

**Verification**

The existing Python 3.13 environment executes successfully outside the sandbox, resolving the earlier uncertainty about its launcher. Streamlit 1.45.1 and PaperQA 5.21.0 import successfully. `pip check` reports no broken requirements. These checks do not establish that a fresh installation is reproducible yet.

Eleven offline tests pass: five import tests and six Streamlit tests. They cover missing-DOI repeat imports, zero citations, SQLite text normalization, conflict rollback, dry-run file preservation, invalid input, missing/empty databases, year edge cases, literal searches, escaped HTML, unknown citation counts, actual profile loading, and Custom settings against the real PaperQA schema. Socket connections are blocked during app tests.

The loader dry run against the existing export/database reports **read 115, inserted 0, skipped 115**. Tests use synthetic data or in-memory database copies. Source data hashes are checked against the original baseline; the tracked database, CSV, and JSON exports are preserved. No model questions, paid embedding jobs, or live Zotero operations were performed.

The [README](../README.md) contains the launch, dry-run, and test commands. These changes are left for review in the working tree; no commits were created by this pass.

**Next useful slice**

The current chat's passage-to-file links still need repair; this pass verifies settings and startup, not citation fidelity or answer quality. The next focused slice should establish stable Zotero item/attachment identity and then use that mapping for reliable source/page links. Automated discovery, dependency upgrades, and graph API repairs remain separate work.
