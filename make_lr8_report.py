#!/usr/bin/env python3
"""Rebuild the LR8 tables and report from a saved run."""
from __future__ import annotations

import argparse
from src.lr8.reporting import build_lr8_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    metrics = build_lr8_report(args.run_dir, args.output_dir)
    print(f"Episodes: {metrics['episodes']} (completed {metrics['completed']}, failed {metrics['failed']})")
    print("Report:", args.output_dir or f"{args.run_dir}/report/report.md")


if __name__ == "__main__":
    main()
