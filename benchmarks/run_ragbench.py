"""Reproducible real-data benchmark for ctx-audit on galileo-ai/ragbench (CC-BY-4.0).

Fetches real public RAG test traces (queries, retrieved documents, real LLM responses,
and ground-truth sentence utilization annotations) from Hugging Face Datasets Server
using Python's standard library only (zero external dependencies, zero API keys, CPU-only).

Reports metrics strictly per subset (never pooling variable-k position curves or
adherence splits across subsets with different retrieval depths).

Dataset: https://huggingface.co/datasets/galileo-ai/ragbench (License: CC-BY-4.0)
Paper:   Friel et al., "RAGBench: Explainable Benchmark for Retrieval-Augmented Generation Systems" (2024)

Usage:
    python benchmarks/run_ragbench.py
    python benchmarks/run_ragbench.py --subsets msmarco,techqa,expertqa,delucionqa --save-results benchmarks/ragbench_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

from ctx_audit.diff import diff_reports, render_html_diff
from ctx_audit.metrics import audit_traces
from ctx_audit.schema import RetrievedChunk, TraceRecord

DATASET_ID = "galileo-ai/ragbench"
DEFAULT_SUBSETS = ("msmarco", "techqa", "expertqa", "delucionqa")
API_BASE = "https://datasets-server.huggingface.co/rows"


def _fetch_json_with_retry(url: str, max_retries: int = 5, timeout: int = 30) -> dict:
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": "ctx-audit-ragbench/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            if attempt == max_retries - 1:
                raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts: {exc}") from exc
            time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"Unreachable retry loop for {url}")


def fetch_ragbench_split(
    subset: str,
    split: str = "test",
    max_rows: int = 1000,
    cache_dir: Path | None = None,
) -> list[dict]:
    """Fetch all rows (up to max_rows) of a galileo-ai/ragbench subset split."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{subset}_{split}.json"
        if cache_file.is_file():
            return json.loads(cache_file.read_text(encoding="utf-8"))

    rows: list[dict] = []
    offset = 0
    while offset < max_rows:
        length = min(100, max_rows - offset)
        url = (
            f"{API_BASE}?dataset=galileo-ai%2Fragbench"
            f"&config={subset}&split={split}&offset={offset}&length={length}"
        )
        data = _fetch_json_with_retry(url)
        batch = data.get("rows", [])
        if not batch:
            break
        rows.extend(item["row"] for item in batch)
        if len(batch) < length:
            break
        offset += len(batch)

    if cache_dir is not None:
        (cache_dir / f"{subset}_{split}.json").write_text(
            json.dumps(rows), encoding="utf-8"
        )
    return rows


def _extract_doc_indices(sentence_keys: list[str] | None) -> set[int]:
    """Parse RAGBench sentence keys like '0a', '2b' into 0-based document indices."""
    idxs: set[int] = set()
    if not sentence_keys:
        return idxs
    for key in sentence_keys:
        digits = []
        for ch in str(key):
            if ch.isdigit():
                digits.append(ch)
            else:
                break
        if digits:
            idxs.add(int("".join(digits)))
    return idxs


def _rows_to_traces(rows: list[dict], subset: str) -> tuple[list[TraceRecord], list[dict]]:
    traces: list[TraceRecord] = []
    meta: list[dict] = []
    for i, r in enumerate(rows):
        docs = r.get("documents") or []
        q = (r.get("question") or "").strip()
        resp = r.get("response") or ""
        if not q or not docs:
            continue
        chunks = [RetrievedChunk(id=f"d{j + 1}", text=str(doc)) for j, doc in enumerate(docs)]
        trace_id = f"{subset}:{r.get('id', i)}"
        traces.append(TraceRecord(id=trace_id, query=q, retrieved_chunks=chunks, response=resp))
        meta.append(
            {
                "subset": subset,
                "adherence_score": r.get("adherence_score"),
                "utilization_score": r.get("utilization_score"),
                "gt_utilized_doc_indices": sorted(_extract_doc_indices(r.get("all_utilized_sentence_keys"))),
            }
        )
    return traces, meta


def _write_traces_jsonl(path: Path, traces: list[TraceRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for t in traces:
        obj = {
            "id": t.id,
            "query": t.query,
            "retrieved_chunks": [{"id": c.id, "text": c.text} for c in t.retrieved_chunks],
            "response": t.response,
        }
        lines.append(json.dumps(obj, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_subset(
    traces: list[TraceRecord],
    meta: list[dict],
    dup_threshold: float = 0.85,
    util_threshold: float = 0.20,
) -> dict:
    t0 = time.perf_counter()
    rep = audit_traces(traces, dup_threshold=dup_threshold, util_threshold=util_threshold)
    audit_seconds = time.perf_counter() - t0

    tp = fp = tn = fn = 0
    gt_wasted_tokens = 0
    total_ctx_tokens = 0
    gt0_traces = 0
    gt0_chunks = 0
    gt0_fp_chunks = 0
    adh_true_curs: list[float] = []
    adh_false_curs: list[float] = []

    for tr_audit, m in zip(rep.traces, meta):
        gt_idxs = set(m["gt_utilized_doc_indices"])
        n_chunks = len(tr_audit.chunks)
        n_util = sum(1 for c in tr_audit.chunks if c.utilized)
        t_cur = (n_util / n_chunks) if n_chunks else 0.0
        if m["adherence_score"] is True:
            adh_true_curs.append(t_cur)
        elif m["adherence_score"] is False:
            adh_false_curs.append(t_cur)

        is_gt0 = len(gt_idxs) == 0
        if is_gt0:
            gt0_traces += 1

        for c in tr_audit.chunks:
            pred = c.utilized
            gt = (c.rank - 1) in gt_idxs
            total_ctx_tokens += c.tokens
            if not gt:
                gt_wasted_tokens += c.tokens
            if pred and gt:
                tp += 1
            elif pred and not gt:
                fp += 1
            elif not pred and gt:
                fn += 1
            else:
                tn += 1
            if is_gt0:
                gt0_chunks += 1
                if pred:
                    gt0_fp_chunks += 1

    total = max(1, tp + fp + tn + fn)
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    gt_cwr = (gt_wasted_tokens / total_ctx_tokens) if total_ctx_tokens > 0 else 0.0
    cwr_gap_pp = (rep.context_waste_ratio - gt_cwr) * 100.0

    adh_true_mean = (sum(adh_true_curs) / len(adh_true_curs)) if adh_true_curs else None
    adh_false_mean = (sum(adh_false_curs) / len(adh_false_curs)) if adh_false_curs else None
    adh_gap_pp = (
        round((adh_true_mean - adh_false_mean) * 100.0, 2)
        if (adh_true_mean is not None and adh_false_mean is not None)
        else None
    )

    return {
        "num_traces": rep.num_traces,
        "total_chunks": rep.total_chunks,
        "mean_chunks_per_trace": round(rep.mean_chunks_per_trace, 2),
        "chunk_utilization_rate": round(rep.chunk_utilization_rate, 6),
        "context_waste_ratio": round(rep.context_waste_ratio, 6),
        "gt_context_waste_ratio": round(gt_cwr, 6),
        "cwr_gap_pp": round(cwr_gap_pp, 2),
        "duplicate_chunk_rate": round(rep.duplicate_chunk_rate, 6),
        "mean_prompt_tokens": round(rep.mean_prompt_tokens, 1),
        "mean_wasted_tokens": round(rep.mean_wasted_tokens, 1),
        "projected_wasted_tokens_per_10k": rep.projected_wasted_tokens_per_10k,
        "audit_seconds": round(audit_seconds, 3),
        "position_drop_curve": {str(k): round(v, 4) for k, v in rep.position_drop_curve.items()},
        "position_counts": {str(k): v for k, v in rep.position_counts.items()},
        "ragbench_gt_agreement": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        },
        "gt_zero_traces": {
            "traces": gt0_traces,
            "chunks": gt0_chunks,
            "fp_chunks": gt0_fp_chunks,
            "fp_rate": round(gt0_fp_chunks / max(1, gt0_chunks), 4),
        },
        "adherence_split": {
            "adherent_count": len(adh_true_curs),
            "adherent_mean_cur": round(adh_true_mean, 4) if adh_true_mean is not None else None,
            "non_adherent_count": len(adh_false_curs),
            "non_adherent_mean_cur": round(adh_false_mean, 4) if adh_false_mean is not None else None,
            "gap_pp": adh_gap_pp,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ctx-audit on real public RAGBench test splits.")
    parser.add_argument(
        "--subsets",
        default=",".join(DEFAULT_SUBSETS),
        help="Comma-separated galileo-ai/ragbench subsets (default: msmarco,techqa,expertqa,delucionqa).",
    )
    parser.add_argument("--split", default="test", help="Dataset split (default: test).")
    parser.add_argument("--dup-threshold", type=float, default=0.85)
    parser.add_argument("--util-threshold", type=float, default=0.20)
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional local cache directory for raw HF rows.")
    parser.add_argument("--save-results", type=Path, default=None, help="Write JSON summary to this path.")
    parser.add_argument(
        "--save-samples",
        action="store_true",
        help="Save 100-trace real JSONL samples (msmarco & expertqa) and static HTML diff in benchmarks/.",
    )
    args = parser.parse_args(argv)

    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    by_subset: dict[str, dict] = {}
    traces_by_subset: dict[str, list[TraceRecord]] = {}
    total_traces = 0
    total_chunks = 0
    total_seconds = 0.0

    for subset in subsets:
        rows = fetch_ragbench_split(subset, split=args.split, cache_dir=args.cache_dir)
        traces, meta = _rows_to_traces(rows, subset)
        traces_by_subset[subset] = traces
        stats = evaluate_subset(
            traces, meta, dup_threshold=args.dup_threshold, util_threshold=args.util_threshold
        )
        by_subset[subset] = stats
        total_traces += stats["num_traces"]
        total_chunks += stats["total_chunks"]
        total_seconds += stats["audit_seconds"]
        gt = stats["ragbench_gt_agreement"]
        gt0 = stats["gt_zero_traces"]
        print(
            f"[{subset:10s}] n={stats['num_traces']:3d} k={stats['mean_chunks_per_trace']:.2f} "
            f"CUR={stats['chunk_utilization_rate']*100:5.1f}% "
            f"CWR={stats['context_waste_ratio']*100:5.1f}% (GT={stats['gt_context_waste_ratio']*100:5.1f}%, gap={stats['cwr_gap_pp']:+5.1f}pp) "
            f"dup={stats['duplicate_chunk_rate']*100:5.2f}% "
            f"Acc={gt['accuracy']*100:5.1f}% P={gt['precision']*100:5.1f}% R={gt['recall']*100:5.1f}% F1={gt['f1']*100:5.1f}% "
            f"GT0_FP={gt0['fp_chunks']}/{gt0['chunks']} ({gt0['fp_rate']*100:.1f}%) [{stats['audit_seconds']:.2f}s]"
        )

    print(f"\nTotal audited: {total_traces:,} traces, {total_chunks:,} chunks in {total_seconds:.2f}s on CPU (per-subset reporting only; no variable-k pooling).")

    output = {
        "dataset": DATASET_ID,
        "license": "CC-BY-4.0",
        "split": args.split,
        "subsets": subsets,
        "dup_threshold": args.dup_threshold,
        "util_threshold": args.util_threshold,
        "totals": {
            "num_traces": total_traces,
            "total_chunks": total_chunks,
            "audit_seconds": round(total_seconds, 3),
        },
        "by_subset": by_subset,
    }

    if args.save_results is not None:
        args.save_results.parent.mkdir(parents=True, exist_ok=True)
        args.save_results.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON results to {args.save_results}")

    if args.save_samples:
        bench_dir = Path(__file__).resolve().parent
        ms_sample = traces_by_subset.get("msmarco", [])[:100]
        ex_sample = traces_by_subset.get("expertqa", [])[:100]
        if ms_sample:
            _write_traces_jsonl(bench_dir / "ragbench_msmarco_100.jsonl", ms_sample)
        if ex_sample:
            _write_traces_jsonl(bench_dir / "ragbench_expertqa_100.jsonl", ex_sample)
        if ms_sample and ex_sample:
            rep_ms = audit_traces(ms_sample, dup_threshold=args.dup_threshold, util_threshold=args.util_threshold)
            rep_ex = audit_traces(ex_sample, dup_threshold=args.dup_threshold, util_threshold=args.util_threshold)
            diff = diff_reports(
                rep_ms,
                rep_ex,
                baseline_label="ragbench_msmarco_100.jsonl",
                optimized_label="ragbench_expertqa_100.jsonl",
            )
            (bench_dir / "report.html").write_text(render_html_diff(diff), encoding="utf-8")
            print("Saved 100-trace real samples and benchmarks/report.html")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
