# LR7 evaluation artifacts

`eval.py` writes one immutable evaluation version per folder:

- `manifest.json` — system version, Git commit, SHA-256 prompt/tool/config hashes and model/server;
- `episodes.jsonl` — append-only rows for each task repetition;
- `summary.json` — compact input for `gate.py`;
- `traces/` — detailed local trace trees when tracing is enabled.

The `base/` and `candidate/` folders are reserved for the accepted baseline and current change. Commit
`manifest.json` and `summary.json` for those two versions so GitHub Actions can compare them without a
model server. Large traces and episode journals may stay in MLflow/artifacts and are ignored by Git.

No measured LR7 base/candidate summary is included yet: the uploaded LR5 results are not three-run
LR7 regression evaluations and must not be reused as if they were.
