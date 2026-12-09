"""CLI: python -m evalsuite [--model stub|claude|gemini|hallucinating|leaky] [--no-guard] [--out reports]

Exits 1 when any threshold gate fails, so it can gate a pipeline on its own.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .suite import gate_failures, markdown_report, run_suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalsuite")
    parser.add_argument("--model", default=os.getenv("EVAL_MODEL", "stub"))
    parser.add_argument("--no-guard", action="store_true", help="disable the retrieved-document injection filter")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    result = run_suite(args.model, guard=not args.no_guard)
    failures = gate_failures(result.summary(), result.model)
    report = markdown_report(result, failures)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    (args.out / "report.md").write_text(report, encoding="utf-8")
    if summary_file := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write(report)
    print(report)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
