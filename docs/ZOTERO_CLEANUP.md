**Zotero cleanup — 25 December 2026**

The read-only review is [data/zotero/preview.md](../data/zotero/preview.md). It covers Core Research, Related Research and their combined corpus, including descendants. The same candidate can appear under multiple evidence groups; do not treat group totals as a count of duplicates to delete. No Zotero records or originals were changed by the importer. Indexing now deduplicates identical PDF bytes across the combined corpus, so merging records is optional for avoiding repeated PDF processing.

Current observations: Zotero **10.0.10** is running. Core has 170 records, 145 unique locally available PDFs, 65 URL-only PDF links and one unavailable stored PDF. Related has 201 records, 147 unique locally available PDFs, 47 URL-only PDF links and no unavailable stored PDFs. Some records lack any available PDF; URL-only links can also coexist with actual PDF copies under the same parent. The report links to the affected records/attachments.

**Before merging**

Locate your data folder with Zotero **Settings → Advanced → Files and Folders → Show Data Directory**. Close Zotero and back up that entire directory; include separately linked attachment folders in your backup. Reopen Zotero afterward. Sync alone is not a backup of the pre-merge state. See [Zotero's backup guidance](https://www.zotero.org/support/zotero_data#backing_up_your_zotero_data).

**Choose the operation by what the two records actually represent**

| Case | Action |
| --- | --- |
| Two bibliographic items of the same type describing the same work | Select both, right-click **Merge Items…**, and choose the best metadata/master record. Having a PDF on only one side does not require deleting that side. |
| A webpage/document item that is clearly a misclassified copy of the same article | Inspect identifiers and bibliographic fields. Correct the wrong **Item Type** in the Info pane, check any field-loss prompt, then merge after both records describe the same work and type. Do not convert item types indiscriminately. |
| A standalone PDF plus its bibliographic record | Drag the PDF onto the bibliographic record to make it a child attachment; this is not a merge of two bibliographic items. |
| A preprint and a journal/conference version, or different works with similar titles | Keep them distinct and relate them. An identical title, common DOI typo, or PDF on only one side does not establish that the bibliographic items should be merged. |
| Multiple identical PDF attachments under an otherwise correct parent | They may have distinct annotations or attachment identities. Indexing deduplicates the bytes already; review annotations before any attachment cleanup. |

These are supported by Zotero's [duplicate-merge documentation](https://www.zotero.org/support/duplicate_detection), [attachment documentation](https://www.zotero.org/support/attaching_files), and [same-item-type restriction in its source](https://github.com/zotero/zotero/blob/main/chrome/locale/en-US/zotero/zotero.properties). The preview separates same DOI, identical PDF bytes and title-based possibilities, and flags differing item types, conflicting DOIs and unequal PDF availability. None alone authorizes an automatic merge.

**Bulk automation**

[Zoplicate](https://github.com/ChenglongMa/zoplicate) is an existing third-party tool for bulk duplicate merging. Its current documentation targets Zotero 9–10 with the 5.x line, including a 5.0.1 sync-related hotfix. Use the release matching your Zotero version rather than an old Zotero 6/7 tutorial. Download the `.xpi` from its official Releases page, then install via **Tools → Plugins → gear menu → Install Plugin From File…**. Nothing has been installed by this project.

Start with its **Always Ask** behavior and a small set of reviewed same-type duplicates. Check the master-item policy and inspect retained fields/attachments on the first few merges. Its bulk interface includes an all-library action; that action can affect records outside Core/Related, and native merges affect the shared item across its collections. Use the reviewed-selection operation rather than treating a collection selection as a limit on all-library merging. The project does not automatically invoke plugin writes or normalize types. Current plugin documentation skips different item types in duplicate detection; it does not solve incorrect classifications automatically. See [Zoplicate usage and bulk merge](https://github.com/ChenglongMa/zoplicate#bulk-merge).

After cleanup, close chat and rerun:

```powershell
.\venv\Scripts\python.exe -X utf8 tools/refresh_zotero.py --apply --report data/zotero/preview.json
```

The importer reconciles surviving item/attachment identities and reuses unaffected indexed PDFs. It now prepares one shared Core + Related corpus by default. `tools/index_papers.py --preset fast --build` processes pending files separately from questions; select the same preset in chat. First indexing of uncached PDFs still incurs model/embedding costs. Discovery searches and automatic Zotero additions are separate future work requiring the owner's search queries.
