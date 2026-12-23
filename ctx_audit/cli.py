"""Command-line interface for ctx-audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ctx_audit.diff import diff_reports, format_diff_text, format_report_text, render_html_diff
from ctx_audit.metrics import audit_traces
from ctx_audit.schema import load_traces


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ctx-audit",
        description="Deterministic CLI to measure chunk utilization, position drop-off, and context waste in RAG traces.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    rep = sub.add_parser("report", help="Audit a single JSONL trace file.")
    rep.add_argument("trace", help="Path to JSONL trace file.")
    rep.add_argument("--dup-threshold", type=float, default=0.85, help="Near-duplicate similarity threshold (default: 0.85).")
    rep.add_argument("--util-threshold", type=float, default=0.20, help="Chunk grounding threshold (default: 0.20).")
    rep.add_argument("--json", action="store_true", dest="as_json", help="Emit report as JSON.")

    dif = sub.add_parser("diff", help="Compare two JSONL trace files side by side.")
    dif.add_argument("baseline", help="Path to baseline JSONL trace file.")
    dif.add_argument("optimized", help="Path to optimized JSONL trace file.")
    dif.add_argument("--out", type=Path, default=None, help="Write self-contained static HTML report to this path.")
    dif.add_argument("--dup-threshold", type=float, default=0.85, help="Near-duplicate similarity threshold (default: 0.85).")
    dif.add_argument("--util-threshold", type=float, default=0.20, help="Chunk grounding threshold (default: 0.20).")
    dif.add_argument("--json", action="store_true", dest="as_json", help="Emit diff as JSON.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "report":
            records = load_traces(args.trace)
            report = audit_traces(
                records,
                dup_threshold=args.dup_threshold,
                util_threshold=args.util_threshold,
            )
            if args.as_json:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                print(format_report_text(report, label=Path(args.trace).name))
            return 0

        if args.command == "diff":
            base_records = load_traces(args.baseline)
            opt_records = load_traces(args.optimized)
            base_rep = audit_traces(
                base_records,
                dup_threshold=args.dup_threshold,
                util_threshold=args.util_threshold,
            )
            opt_rep = audit_traces(
                opt_records,
                dup_threshold=args.dup_threshold,
                util_threshold=args.util_threshold,
            )
            diff = diff_reports(
                base_rep,
                opt_rep,
                baseline_label=Path(args.baseline).name,
                optimized_label=Path(args.optimized).name,
            )
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(render_html_diff(diff), encoding="utf-8")
            if args.as_json:
                print(json.dumps(diff.to_dict(), indent=2))
            else:
                print(format_diff_text(diff))
                if args.out is not None:
                    print(f"\nWrote HTML report to {args.out}")
            return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
