from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.lr7.gate import compare_summaries, load_summary, render_markdown_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare LR7 base and candidate regression summaries")
    parser.add_argument("base", help="Accepted base summary.json")
    parser.add_argument("candidate", help="Candidate summary.json")
    parser.add_argument("--report", default="gate_report.md", help="Markdown dashboard path")
    parser.add_argument("--json-out", default=None, help="Optional machine-readable gate result path")
    parser.add_argument("--offline-tests-failed", action="store_true",
                        help="Force FAIL when the preceding no-model CI test step failed")
    args = parser.parse_args()

    try:
        base = load_summary(args.base)
        candidate = load_summary(args.candidate)
    except Exception as exc:
        result = {"status": "ERROR", "reasons": [f"Не удалось прочитать сводку: {exc}"]}
        base = {}
        candidate = {}
    else:
        if args.offline_tests_failed:
            candidate.setdefault("offline_tests", {})["status"] = "failed"
        result = compare_summaries(base, candidate)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_markdown_report(result, base, candidate, report_dir=report_path.parent), encoding="utf-8")
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"LR7 gate: {result.get('status', 'ERROR')}")
    for reason in result.get("reasons", []):
        print(f" - {reason}")
    print(f"Report: {report_path}")
    status = result.get("status", "ERROR")
    return 0 if status in {"PASS", "REVIEW"} else 1 if status == "FAIL" else 2


if __name__ == "__main__":
    raise SystemExit(main())
