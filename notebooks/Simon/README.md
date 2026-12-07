# notebooks/Simon

Security Council vote statements. For each SC vote in 2025–26, the pipeline in `sc/` finds the
statements that members made before and after the vote, and the sentences in which a member
explains its vote. All data is in MongoDB. The prototype page `/sc-statements` shows it.

**Start with `sc/README.md`**: how to run the pipeline, where the data is, and every file.

| Doc | For |
|---|---|
| `sc/ingest/SOURCES.md` | Where the data comes from: catalogue or PDF, how the two are merged, the cross-checks. |
| `sc/FIELD_DICTIONARY.md` | Every collection and field. |
