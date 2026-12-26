**PaperQA_UI review and improvement plan — 24 December 2026**

Follow-up: the [initial maintenance record](INITIAL_MAINTENANCE.md) documents settings, import, path, dashboard, and setup fixes. The [maintenance log](MAINTENANCE_LOG.md) covers subsequent Zotero source identity/citation work and coordinator reporting. The findings below describe the original review baseline.

**25 December 2026 follow-up — expand the working app and add discovery**

Subsequent implementation: local-API refresh now prepares one shared Core + Related corpus at the owner's request: **366 records and 277 unique available PDFs**. Batch indexing is separate from questions; compatible old caches can seed the shared index (120 reused for `fast`, 157 pending). Duplicate bytes are processed once per unchanged metadata/parser/embedding configuration. The embedding cancellation warning was reproduced offline and its executor handoff fixed. All **49 offline tests pass**. See [maintenance details](MAINTENANCE_LOG.md), the [file map](PROJECT_STRUCTURE.md) and [cleanup guidance](ZOTERO_CLEANUP.md). The discovery inbox remains proposed pending search queries; the options below record the earlier assessment.

The owner reports that live questions now work effectively with the current corpus. This is user-reported success, not an independently measured answer-quality evaluation. Keep the working PaperQA setup for this next slice.

| Library expansion option | Effort / tradeoff | Recommendation |
| --- | --- | --- |
| Updated CSV plus a refreshed PDF corpus | Least integration work; manual repeat exports and attachment gathering. `prepare_zotero.py` currently maps an existing corpus; it does not collect newly exported attachments into it. | Good immediate batch-import fallback. |
| Read-only refresh from Zotero's local API | Modest integration and reconciliation work; Zotero must be running with local access enabled. Provides item/attachment identity, collections and actual attachment locations. | Preferred ongoing workflow; use the existing registry/manifest as the output rather than replacing the answering engine. |
| A different Zotero assistant/MCP client | Separate setup and evaluation; potentially useful for interactive browsing, but does not itself solve this app's repeatable indexing or scheduled discovery. | Defer a switch while the current answers meet the owner's needs. |

Zotero's [local API](https://www.zotero.org/support/dev/web_api/v3/local_api) supports unauthenticated reads and local attachment-location resolution; no cloud PDF upload is needed to read the desktop library. Cloud-only/missing files still need downloading through Zotero before full-text indexing. Keep a managed corpus of selected PDFs and show missing, metadata-only and failed-to-parse counts. Copying verified attachments into that corpus costs disk space but keeps source files untouched and avoids making PaperQA recursively scan Zotero's internal storage. A complete library metadata catalog can coexist with a smaller explicitly selected full-text corpus. API/version handling must follow the installed Zotero version; do not assume local and Web API versions are interchangeable.

Before a large import, address a concrete cost issue: `SourceRegistry.configure()` includes the **whole registry fingerprint** in the index name. Any changed export/registry selects a fresh index, repeating parsing/embedding work for unchanged files. Preserve snapshot fingerprints for provenance, but separate them from reusable per-document artifacts. Reconcile added, content-changed, metadata-changed, removed and failed files explicitly. The pinned engine's existing-file shortcut checks the file location, so merely freezing the index name would risk stale content/citations. Verify safe reuse with offline change/removal tests before relying on it.

Deduplicate processing by exact content hash while retaining every Zotero identity. Review bibliographic duplicates through Zotero's [Duplicate Items and Merge workflow](https://www.zotero.org/support/duplicate_detection); do not delete duplicate records/files automatically or collapse a preprint and published version because their titles match. Perfect library cleanup need not block importing useful new papers.

| Discovery option | Value / cost | Suggested role |
| --- | --- | --- |
| Zotero RSS feeds | Native, little setup; feed coverage and filtering depend on publishers. | Immediate lightweight alerts; [Zotero supports review and save-to-library](https://www.zotero.org/support/feeds). |
| arXiv API | Narrow date/keyword/category searches; no LLM screening needed. Preprints are not peer-review confirmation and do not cover the whole field. | First source if the inferred child/multilingual ASR focus is still accurate. [API manual](https://info.arxiv.org/help/api/user-manual.html). |
| OpenAlex API | Broad scholarly search; currently a free key includes $1/day usage and keyword search costs $1 per 1,000 calls. | Preferred complementary source, with local result caching and a request cap. [Pricing](https://help.openalex.org/access/pricing/), [operation costs](https://help.openalex.org/access/example-costs/). |
| Semantic Scholar API | Keyword/date filtering, citations and related-paper recommendations; shared unauthenticated capacity can throttle, and keys initially have 1 request/second. | Alternative broad source or later seed-paper citation alerts. [API overview](https://webflow.semanticscholar.org/product/api), [search reference](https://api.semanticscholar.org/api-docs/). |
| Crossref API | Public DOI/publisher metadata, with abstracts when deposited; metadata completeness varies. | Supplement for DOI/metadata checking rather than the sole discovery source. [Crossref REST API](https://www.crossref.org/documentation/retrieve-metadata/rest-api/). |

Recommended small discovery feature: a manually invoked saved-search command and reviewable inbox, initially arXiv plus one broader provider. Store query/provider/fetch time, reported publication/submission dates and first-seen date separately; retain original records. Translate search syntax per provider. Cache, paginate, overlap recent windows and periodically backfill to catch delayed indexing; a strict publication-date cutoff can miss late arrivals. Hide exact already-known identifiers, flag uncertain title/version matches, remember accepted/dismissed candidates, and export selected DOI/arXiv identifiers or RIS for Zotero. Do not equate metadata discovery with obtaining a readable full-text PDF. Add scheduling only after the queries and inbox are useful; none was created in this review.

Suggested order: (1) safe index reuse and refresh preview; (2) selected-collection local Zotero refresh with CSV fallback; (3) saved-search inbox with manual Zotero import; (4) optional scheduled runs. Keep first-use indexing separate from question answering, show active scope/counts, retain the working `fast` preset, and save answers/evidence as Markdown for writing. Ordinary metadata discovery should use zero LLM calls; assess parsing, embedding and synthesis costs separately on a sample before indexing the full expanded corpus. Exact corpus costs remain unmeasured.

Inputs still needed: approximate library/PDF counts, collections to include, Zotero version and local-file availability, plus the owner's search queries and preprint preferences. No corpus expansion, dependency upgrade, external search job, Zotero write or schedule was executed in this assessment.

**Original review baseline — 24 December 2026**

Keep Zotero as the source of truth, retain Streamlit and SQLite, and concentrate development on reliable library querying with inspectable evidence. Evaluate a current PaperQA release behind a small adapter. Before substantial rebuilding, spend one session comparing an existing Zotero assistant against the same research questions. Add automated discovery after the library workflow is dependable.

The main constraint is the connection between a Zotero record, its actual attachment, and the passage supporting an answer. Changing the model alone will not repair that connection.

This is a repository and setup review with light primary-source research. Recommendations assume a personal Windows workflow and child/multilingual automatic speech recognition (ASR), inferred from the dashboard and corpus. The actual PhD scope, full live Zotero library, preferred writing software, and model budget have not been confirmed. Effort estimates below are planning estimates, not measured implementation times.

**What exists and what was checked**

Reviewed all 11 project Python files, dependency declarations, installed package metadata, exported metadata, the tracked SQLite database, recent git history, and the existing dashboard diff. Parsed every Python file successfully. Read SQLite in read-only mode; its quick integrity check returned `ok`. Reproduced two failures using isolated code and an in-memory database.

Baseline: commit `ee76069` dated 10 June 2025, plus existing uncommitted changes in `papers_dashboard/app.py`. Those changes concern the Connected Papers embed and were preserved. Exact file hashes and counts are in [review-baseline.json](review-baseline.json).

| Observation | Verified result | Implication |
| --- | ---: | --- |
| Zotero CSV records / distinct titles | 116 / 115 | Two distinct Zotero keys share a title and DOI; title-keyed ingestion collapses them without an explicit merge decision. |
| CSV records with local file attachment entries | 106 | The importer ignores this field, losing the strongest existing route to full text. These are path entries, not verified accessible attachments. |
| Trimmed metadata / dashboard database records | 115 / 115 | Neither preserves Zotero item keys. |
| Database missing DOI / abstract / year | 32 / 36 / 8 | DOI-only identity and date-only browsing exclude useful material. |
| Database missing citation count | 45 | Unknown counts must remain distinguishable from zero. |
| Database publication years | 1985–2025 | This export does not establish current literature coverage. |
| PDFs in the configured folder | 105 at its top level; 117 recursively | Counts are files, not unique studies. All 105 top-level filenames match the root metadata map; nested coverage needs reconciliation. |
| Citation and similarity edge tables | Both absent | The local graph feature is unfinished; graph loads are currently commented out. |

There are two separate apps: [app.py](../app.py) provides PaperQA chat, while [papers_dashboard/app.py](../papers_dashboard/app.py) provides browsing, charts, and external maps. CSV ingestion, enrichment, JSON exports, database loading, and PDF indexing form separate workflows. There is no documented, unified sync-and-query procedure.

`requirements.txt` pins `paper-qa==5.21.0` and `streamlit==1.45.1`. Installed metadata in `venv` agrees. It also contains pandas, matplotlib, networkx, pyvis, rapidfuzz, and requests, which the app imports but does not directly declare. Transitive installation is not a reliable dependency specification. `pip` and `setuptools` are mixed into application requirements.

The default interpreter here is Python 3.12.7 with none of the reviewed app dependencies installed. The existing venv is configured for Python 3.13.0; its launcher returned access denied when resolving its base interpreter in this session. That limits runtime verification here and does not establish that the user's usual launch environment is broken. No live UI, model answer, embedding job, or live Zotero sync was tested. No paid API calls or ingestion scripts were run against project data.

**Findings to address first**

| Priority | Evidence | Recommended correction |
| --- | --- | --- |
| P0: stable source identity | [robust_ingestion.py](../legacy/scripts/robust_ingestion.py), lines 149–218, uses titles as dictionary keys and ignores CSV `Key` and `File Attachments`. The SQL loader also discards tags and Zotero dates. | Import item keys, attachment keys/paths, collections, tags, and original dates. Keep distinct Zotero items even when they refer to the same work. |
| P0: repeatable database import | [load_json_to_sqlite.py](../load_json_to_sqlite.py), lines 19–44 and 91–106, uses unique DOI and `INSERT OR IGNORE`. Repeating its actual import loop in memory grows 115 rows to 147. | Upsert by library and Zotero item key. Handle missing DOI, metadata updates, deletions, and explicit duplicate relationships. Report inserted, updated, skipped, and failed counts. |
| P0: effective chat settings | [app.py](../app.py), lines 53–86, passes `setting_name` to a settings model that ignores unknown top-level fields. The installed package loads profiles through `Settings.from_name`. Custom mode references `settings` before its initial assignment; isolated execution raises `NameError`. Its summary length is an integer although the installed schema expects a string. | Load profiles through the pinned release's supported API, construct settings before modification, validate controls, and show resolved model/settings. Remove unsupported choices rather than exposing inert controls. |
| P0: correct evidence links | [app.py](../app.py), lines 169–195, treats `c.text.name` as a filename. Installed readers generate names such as a document name plus `pages 1–2`; `Context.page` is not a declared field. | Resolve citations through document/attachment identity. Extract supported page provenance in the adapter, and test opening the correct attachment and page. |
| P1: predictable paths | Dashboard `DB_PATH="asr_papers.db"`, loader output, and pipeline `../asr_papers.db` depend on the working directory. Running the dashboard from the root can open a different, empty SQLite file. | One resolved application data directory and one documented launch command; fail clearly when the expected database/schema is absent. |
| P1: controlled metadata enrichment | Several scripts overwrite shared JSON outputs. The older [ingest_from_zotero.py](../legacy/scripts/ingest_from_zotero.py) references `cleaned` before assignment inside broadly caught exceptions. The newer pipeline reconstructs its inputs and initializes citation counts to `None`, so its skip condition does not provide persisted incremental progress. | Retain one importer; enrich only missing fields, preserve Zotero values and raw provider responses, record conflicts and failures, checkpoint progress, and retry selectively. |
| P1: accurate browsing | Dashboard line 455 excludes all 8 unknown-year papers. Citation-chart SQL removes nulls before counting missing values, so the caption reports zero; zero citations fall outside the configured bins. Keyword search interprets regex syntax. The displayed denominator is already filtered. | Include unknown-year controls; preserve nulls; add a zero bucket; use literal keyword matching; show the original scoped total. |
| P1: simpler rendering | Dashboard lines 487–527 interpolate metadata into links/details and use `escape=False`. External scripts, styles, and embeds add dependencies. | Prefer Streamlit's native dataframe, link columns, selection, and a paper detail panel. If HTML remains necessary, escape text and attributes and validate links. |
| P2: graphs | Pipelines clear existing edges before fetching replacements, omit request timeouts, and use incompatible Semantic Scholar request/response assumptions. | Defer this work. If restored, stage results and replace atomically only after success, with fixture-based API contract checks. |

For the graph contracts specifically, the current citation script places `fields` in the POST body and expects a `data` wrapper; the documented batch interface uses a query parameter and returns a list. The similarity script's `/graph/v1/paper/{doi}/related` and `similarityScore` assumptions do not match the documented Recommendations API. Recommendations should not be presented as a measured similarity score. [Academic Graph documentation](https://api.semanticscholar.org/api-docs/), [Recommendations documentation](https://api.semanticscholar.org/api-docs/recommendations).

**Current tools and the build decision**

As checked on the review date, PyPI's latest published PaperQA package is `2026.8.12`, released 12 August 2026; GitHub lists tag `v2026.08.12`. Treat this as a migration candidate, not an automatic upgrade. [PyPI release history](https://pypi.org/project/paper-qa/#history), [release notes](https://github.com/Future-House/paper-qa/releases/tag/v2026.08.12).

PaperQA adopted calendar versioning in December 2025 and no longer promises compatibility across releases. Its current documentation describes Docling and Nemotron readers, improved table/image handling and page reporting, and manifests supplying known metadata. Those features are relevant to ASR results tables and citation verification. Start with the simplest reader; compare an advanced reader only on PDFs that fail extraction. [PaperQA documentation](https://github.com/Future-House/paper-qa).

The project already uses PaperQA2: version 5 belongs to that generation. Installing the latest package should not be described as obtaining PaperQA3; the upstream discussion says there are no plans to open-source PQA3. [Upstream discussion](https://github.com/Future-House/paper-qa/discussions/1211).

| Candidate | Relevant capability | Assessment for this project |
| --- | --- | --- |
| Current PaperQA | Scientific PDF retrieval and evidence synthesis; improved readers and manifests. | Best continuity candidate for a controlled, exportable research workflow. Retain only if citation fidelity and maintenance cost justify the custom app. |
| PaperQA's `ZoteroDB` helper | Existing Pyzotero-based library/PDF integration. | Test before duplicating it, but its own tutorial warns that it has not been tested recently. It is not evidence that incremental sync and provenance are solved. [Tutorial](https://github.com/Future-House/paper-qa/blob/main/docs/tutorials/where_do_I_get_papers.md). |
| Zotero MCP | Library and semantic search, PDF/page reading, and annotations through assistant clients. | Strong candidate for the quickest useful workflow. Pilot search/read tools and inspect citation/export behavior; do not assume semantic retrieval guarantees complete evidence. [Project documentation](https://github.com/54yyyu/zotero-mcp). |
| LLM-for-Zotero | In-reader Q&A, page-linked citations, notes, and scholarly discovery; agent mode is labeled beta. | Strong candidate if working inside Zotero is preferable to maintaining a dashboard. Verify cross-paper coverage and saved-note fidelity on the real collection. [Project documentation](https://github.com/yilewang/llm-for-zotero). |

These are documented capabilities, not comparative performance measurements. Spend at most one working session testing **one** Zotero-native candidate against 8–10 of the evaluation questions below. If it meets the core needs, keep this repository as a small export/evaluation/discovery companion. Continue the custom app when it adds measurable value through controlled corpus scope, structured evidence exports, or reproducible runs. Avoid adding a general agent framework, separate vector service, or new frontend during this decision.

**Proposed library and Q&A workflow**

Use the Zotero local API through Pyzotero for this desktop workflow; use the Web API as a later alternative for remote/headless use. Zotero's local API supports library reads without an API key when enabled, and Pyzotero supports local access. Desktop Zotero must be running. Reading raw `zotero.sqlite` should not be the default integration. [Zotero local API](https://www.zotero.org/support/dev/web_api/v3/local_api), [Pyzotero documentation](https://pyzotero.readthedocs.io/en/stable/).

1. Select the Zotero library and collections; import bibliographic records, notes/annotations as separately typed sources, and attachment metadata into SQLite. Keep a CSV import adapter for recovery and old exports.
2. Resolve stored and linked PDFs. Record inaccessible, missing, scanned, and metadata-only items explicitly. The Web API cannot be assumed to provide files that exist only as local linked attachments.
3. Generate an engine manifest from trusted Zotero metadata and retain a separate attachment-to-Zotero mapping. Check the chosen PaperQA version's accepted manifest fields; do not assume it preserves arbitrary Zotero fields.
4. Parse and index only new or changed attachments. Reuse the engine's persistent index and embedding cache. Changes to content, parser settings, or embedding model invalidate the corresponding derived material. Verify update and deletion behavior before relying on it.
5. Apply collection/year/tag/item filters **before retrieval**, and display the active scope. Validate the selected release's filtering support; if needed, pass a scoped document set or use an index dedicated to that scope. Filtering displayed citations after generation is insufficient.
6. Answer with evidence cards showing the source item, attachment, physical PDF page and printed page label when available, exact retrieved text, and a separate generated interpretation. Open Zotero at the source, with a working fallback if browser protocol links are blocked.
7. Save a run and export a literature matrix or Markdown note with stable references. Session chat history alone is not research provenance. Label whether each follow-up is independent or actually receives previous context; the current chat submits each question independently.

Initially provide two modes: **Find passages** and **Synthesize evidence**. The first should avoid generative calls where practical; embedding queries may still incur costs. Synthesis needs explicit source and spend/time limits. Keep model choices in validated configuration, using measured quality/cost on this corpus. The unused pricing dictionary in `app.py` should not become an alternative billing system; record provider-reported usage and label estimated costs, including indexing separately.

The minimum persistent identity is `(source partition, library type/id, Zotero item key)`, plus each attachment key and content hash. A DOI is a normalized external identifier, not the primary key. Preserve preprint/published versions and duplicate Zotero records as related records until reviewed.

Store raw Zotero snapshots and enrichment responses separately from curated fields, with source, retrieval time, and item version. Keep generated summaries separate from source metadata. A saved answer should include its query and scope, source snapshot/index identifier, attachment hashes, parser/engine versions, resolved models/settings, prompt version, evidence identifiers and pages, usage, status, and application commit plus whether the working tree was dirty. Claim-to-evidence links must survive export.

For incremental sync, handle pagination, deleted/trashed items, collection membership changes, and unavailable files. Commit the watermark only after a complete, consistent sync succeeds. Web API versions and conditional requests support efficient updates. Zotero 10 local versions belong to a server instance and must not be mixed with Web API versions; partition by server identity where supported. For older clients with unreliable local change versions, compare metadata and file fingerprints and reconcile periodically. [Web sync protocol](https://www.zotero.org/support/dev/web_api/v3/syncing), [local version semantics](https://www.zotero.org/support/dev/web_api/v3/local_api).

For writing, begin with a matrix containing study, population/age, language, dataset, model, evaluation protocol, metric/result, limitations, and supporting passage/page. Use `not reported` for absent evidence. Distinguish within-study WER comparisons from incomparable datasets, speaker splits, age ranges, and normalization rules. Export bibliography from Zotero metadata; if stable citation keys are needed, adopt an explicit key policy or optional Better BibTeX integration. Do not have the model invent citation keys or bibliography entries.

**New-paper discovery is feasible as a separate inbox**

Start with saved searches or Zotero feeds, then automate only what saves time. A weekly local command invoked by Windows Task Scheduler is sufficient for an initial service; the app need not remain open. No schedule is created by this review.

Use arXiv first for preprints, with candidate categories `cs.CL`, `cs.SD`, and `eess.AS` plus narrower topic terms. Illustrative query families are `(child OR children OR pediatric) AND (speech recognition OR ASR)` and `(multilingual OR bilingual OR cross-lingual) AND (speech recognition OR ASR)`. Validate terms against known relevant papers; these examples are not a settled field definition. The API supports submission-date windows and sorting; use proper Atom/XML parsing, pagination, caching, and the documented delay between sequential requests. [arXiv API manual](https://info.arxiv.org/help/api/user-manual.html).

Add one broader source, such as OpenAlex, only after assessing what arXiv misses in child-language and clinical literature. Configure current API authentication/budget rather than relying on old unauthenticated assumptions. Add Semantic Scholar recommendations later for seed-paper expansion. [OpenAlex authentication](https://help.openalex.org/api/authentication/), [Semantic Scholar recommendations](https://api.semanticscholar.org/api-docs/recommendations).

Persist query/version, provider ID, publication and update dates, first-seen time, retrieval time, and raw metadata. Deduplicate normalized DOI and arXiv base IDs while preserving revisions and publication links; flag fuzzy title matches for review. Use overlapping date windows and periodic reconciliation to catch delayed indexing, and advance each source checkpoint only after all pages succeed.

Produce a small ranked inbox with match reasons, source links, and **keep / dismiss / already in library** states. Start with keyword rules and existing library embeddings; use an LLM only if ranking measurably improves. Track reviewed candidates and avoid repeated notifications. Mark abstracts as abstracts, preprints as preprints, and inaccessible full text as unavailable. Import accepted candidates into Zotero through a distinct reviewed action, then let normal sync/indexing process their available attachments. Discovery results must not silently enter library-only answers.

Coverage will remain incomplete: preprint categories do not cover the whole field, publication dates differ from indexing dates, and full text may be unavailable. Assess discovery with known recent relevant papers and weekly review yield, not the number of records collected.

**Focused implementation sequence**

| Stage | Work and boundary | Completion evidence | Estimated effort |
| --- | --- | --- | --- |
| 0. Preserve and reproduce | Preserve the current diff and data, record the old environment, define 15–20 research questions, and timebox the Zotero-native comparison. Establish one interpreter, launcher, complete dependency manifest/lock, and `.env.example`. | A fresh environment can launch the chosen baseline; build-versus-adopt decision and observed limitations recorded. | 0.5–1.5 days |
| 1. Reliable library | Implement read-only Zotero import, stable identity, attachment resolution, SQLite upserts, explicit paths, and an audit view. Retire duplicated enrichment paths only after reconciliation. | Same sync twice produces no duplicates; edits, missing DOI/PDF, deletion, and collection changes are handled; existing export reconciles to 116 item keys. | 1–2 days |
| 2. Trustworthy Q&A | Add a small PaperQA adapter, test the candidate release in a separate environment/index, fix settings and citations, enforce scope, reuse indexing, and save/export evidence. | Evaluation gates below pass; cold/warm latency and total indexing/query cost recorded; every citation in the pilot opens the correct source. | 2–4 days |
| 3. Writing workflow | Consolidate Library / Ask / Evidence-export views; add the literature matrix and durable notes; simplify dashboard rendering and fix counting/filter defects. | One realistic literature-review task produces a useful, auditable export for the user's writing workflow. | 1–2 days |
| 4. Discovery pilot | Implement one provider, resumable checkpoints, deduplication, and an inbox; add a second provider only for demonstrated gaps. | Repeated runs do not duplicate candidates; simulated failure preserves checkpoints; a two-week pilot finds useful papers with acceptable review effort. | 1–2 days plus observation |

Allow roughly 6–12 focused development days for the custom path, with additional uncertainty for OCR, Zotero compatibility, and data reconciliation. Stages are separable. Stop expanding the app when the recurring research task is served well.

Use meaningful tests around data and evidence boundaries: synthetic Zotero fixtures for duplicate titles, missing DOI, multiple attachments, paging, deletion, and partial failure; SQLite migration/upsert tests; settings/profile validation; and adapter fixtures for source/page resolution. Add a small Streamlit smoke check for empty, partial, and populated libraries. Keep live provider tests opt-in. Do not spend effort testing cosmetic implementation details.

The 15–20 question set should cover known single-paper facts, corpus search, multi-paper synthesis, contradictory findings, table values, collection exclusions, duplicate/version cases, and questions unsupported by the library. Manually record expected sources and supporting pages. Compare the pinned baseline, current PaperQA candidate, and the shortlisted existing assistant on identical inputs.

Proposed acceptance gates: all exported references resolve to the intended item/attachment; no out-of-scope source appears; unsupported questions abstain or clearly state the evidence gap; and at least 90% of a manually audited sample of substantive claims have adequate cited support. Record retrieval success separately from answer quality, especially for expected relevant sources. Treat these as pilot gates, not guarantees of exhaustive literature review. Set the acceptable query cost and warm latency with the user after measuring the first runs.

**Organization and git provenance**

Use one application entry point and a small package containing configuration, Zotero import, storage, and a PaperQA adapter. Add discovery as a separate command when needed. A practical eventual structure is `src/paperqa_ui/`, `tests/fixtures/`, `docs/`, and an ignored `data/` directory for raw snapshots, SQLite, indexes, and runs. Keep the structure shallow; split modules when responsibility warrants it.

First document the known launch procedure and environment. Preserve the existing user diff separately from modernization work. At implementation time, make small commits for reproducibility, identity/schema migration, sync, evidence/Q&A, UI, and discovery. Keep file moves separate from behavioral edits so history remains readable. Record dependency versions and relevant migration decisions; avoid unrelated formatting churn.

The repository currently tracks metadata backups, a real CSV/database, a log, and a notebook checkpoint. Before removing generated data from tracking, preserve a verified local backup and record how to regenerate it. Then ignore runtime outputs, caches, PDFs, logs, notebook checkpoints, and local paths; retain small synthetic fixtures in git. `.env` is currently ignored, and no tracked `.env` appeared in the inspected history. This was not a comprehensive secret scan. Do not rewrite history as routine cleanup. Git does not replace backup of the Zotero library or attachments.

Use a new locked environment for the PaperQA candidate and an explicitly separate index namespace. Record the baseline environment first; preserve existing indexes until the candidate passes evaluation. Do not assume compatibility of serialized indexes across releases. Rollback should restore the prior environment and index selection without changing Zotero data.

The next concrete development slice should end with a reliable scoped library import and clickable source evidence. External map styling, citation rankings, extensive graph work, autonomous library writes, and broad discovery can wait for evidence that they improve the PhD workflow.
