"""Comparison, terminal formatting, and static HTML report generation."""

from __future__ import annotations

from dataclasses import dataclass
import html

from ctx_audit.metrics import AuditReport


@dataclass(frozen=True)
class DiffReport:
    baseline_label: str
    optimized_label: str
    baseline: AuditReport
    optimized: AuditReport
    cur_delta_pp: float
    cwr_delta_pp: float
    dup_rate_delta_pp: float
    prompt_tokens_delta: float
    prompt_tokens_reduction_pct: float
    saved_prompt_tokens_per_10k: int
    saved_wasted_tokens_per_10k: int
    em_delta_pp: float | None
    f1_delta_pp: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "baseline_label": self.baseline_label,
            "optimized_label": self.optimized_label,
            "baseline": self.baseline.to_dict(),
            "optimized": self.optimized.to_dict(),
            "deltas": {
                "cur_delta_pp": round(self.cur_delta_pp, 2),
                "cwr_delta_pp": round(self.cwr_delta_pp, 2),
                "dup_rate_delta_pp": round(self.dup_rate_delta_pp, 2),
                "prompt_tokens_delta": round(self.prompt_tokens_delta, 2),
                "prompt_tokens_reduction_pct": round(self.prompt_tokens_reduction_pct, 2),
                "saved_prompt_tokens_per_10k": self.saved_prompt_tokens_per_10k,
                "saved_wasted_tokens_per_10k": self.saved_wasted_tokens_per_10k,
                "em_delta_pp": round(self.em_delta_pp, 2) if self.em_delta_pp is not None else None,
                "f1_delta_pp": round(self.f1_delta_pp, 2) if self.f1_delta_pp is not None else None,
            },
        }


def diff_reports(
    baseline: AuditReport,
    optimized: AuditReport,
    *,
    baseline_label: str = "baseline",
    optimized_label: str = "optimized",
) -> DiffReport:
    """Compute side-by-side deltas between two AuditReports."""
    cur_delta_pp = (optimized.chunk_utilization_rate - baseline.chunk_utilization_rate) * 100.0
    cwr_delta_pp = (optimized.context_waste_ratio - baseline.context_waste_ratio) * 100.0
    dup_delta_pp = (optimized.duplicate_chunk_rate - baseline.duplicate_chunk_rate) * 100.0
    prompt_delta = optimized.mean_prompt_tokens - baseline.mean_prompt_tokens
    if baseline.mean_prompt_tokens > 0:
        reduction_pct = ((baseline.mean_prompt_tokens - optimized.mean_prompt_tokens) / baseline.mean_prompt_tokens) * 100.0
    else:
        reduction_pct = 0.0
    saved_prompt_10k = int(round((baseline.mean_prompt_tokens - optimized.mean_prompt_tokens) * 10_000))
    saved_wasted_10k = baseline.projected_wasted_tokens_per_10k - optimized.projected_wasted_tokens_per_10k

    em_delta: float | None = None
    if baseline.mean_exact_match is not None and optimized.mean_exact_match is not None:
        em_delta = (optimized.mean_exact_match - baseline.mean_exact_match) * 100.0
    f1_delta: float | None = None
    if baseline.mean_token_f1 is not None and optimized.mean_token_f1 is not None:
        f1_delta = (optimized.mean_token_f1 - baseline.mean_token_f1) * 100.0

    return DiffReport(
        baseline_label=baseline_label,
        optimized_label=optimized_label,
        baseline=baseline,
        optimized=optimized,
        cur_delta_pp=cur_delta_pp,
        cwr_delta_pp=cwr_delta_pp,
        dup_rate_delta_pp=dup_delta_pp,
        prompt_tokens_delta=prompt_delta,
        prompt_tokens_reduction_pct=reduction_pct,
        saved_prompt_tokens_per_10k=saved_prompt_10k,
        saved_wasted_tokens_per_10k=saved_wasted_10k,
        em_delta_pp=em_delta,
        f1_delta_pp=f1_delta,
    )


def _bar(rate: float, width: int = 24) -> str:
    filled = int(round(max(0.0, min(1.0, rate)) * width))
    return "#" * filled + "." * (width - filled)


def format_report_text(report: AuditReport, label: str = "trace") -> str:
    lines = [
        f"ctx-audit report: {label}",
        f"Traces: {report.num_traces} | Retrieved chunks: {report.total_chunks} (mean {report.mean_chunks_per_trace:.1f}/query)",
        f"Thresholds: dup={report.dup_threshold:.2f}, util={report.util_threshold:.2f}",
        "",
        f"{'Metric':<30} {'Value':>14}",
        "-" * 46,
        f"{'Chunk Utilization Rate (CUR)':<30} {report.chunk_utilization_rate * 100:>13.1f}%",
        f"{'Context Waste Ratio (CWR)':<30} {report.context_waste_ratio * 100:>13.1f}%",
        f"{'  - Near-duplicate tokens':<30} {report.duplicate_token_ratio * 100:>13.1f}%",
        f"{'  - Unused non-dup tokens':<30} {report.unused_token_ratio * 100:>13.1f}%",
        f"{'Near-duplicate chunk rate':<30} {report.duplicate_chunk_rate * 100:>13.1f}%",
        f"{'Mean prompt tokens':<30} {report.mean_prompt_tokens:>14.1f}",
        f"{'Wasted tokens / 10k queries':<30} {report.projected_wasted_tokens_per_10k:>14,}",
    ]
    if report.mean_exact_match is not None and report.mean_token_f1 is not None:
        lines.append(f"{'Answer Exact Match (EM)':<30} {report.mean_exact_match * 100:>13.1f}%")
        lines.append(f"{'Answer Token F1':<30} {report.mean_token_f1 * 100:>13.1f}%")

    lines.extend(["", "Position Drop Curve (utilization by rank):"])
    for rank, rate in sorted(report.position_drop_curve.items()):
        lines.append(f"  Rank #{rank:<2} | {_bar(rate)} | {rate * 100:5.1f}% (n={report.position_counts[rank]})")
    return "\n".join(lines)


def format_diff_text(diff: DiffReport) -> str:
    b = diff.baseline
    o = diff.optimized
    lines = [
        f"ctx-audit diff: {diff.baseline_label} -> {diff.optimized_label}",
        f"Traces: {b.num_traces} vs {o.num_traces} | Thresholds: dup={b.dup_threshold:.2f}, util={b.util_threshold:.2f}",
        "",
        f"{'Metric':<30} {'Baseline':>12} {'Optimized':>12} {'Delta':>14}",
        "-" * 72,
        f"{'Chunk Utilization Rate (CUR)':<30} {b.chunk_utilization_rate*100:>11.1f}% {o.chunk_utilization_rate*100:>11.1f}% {diff.cur_delta_pp:>+12.1f} pp",
        f"{'Context Waste Ratio (CWR)':<30} {b.context_waste_ratio*100:>11.1f}% {o.context_waste_ratio*100:>11.1f}% {diff.cwr_delta_pp:>+12.1f} pp",
        f"{'Near-duplicate chunk rate':<30} {b.duplicate_chunk_rate*100:>11.1f}% {o.duplicate_chunk_rate*100:>11.1f}% {diff.dup_rate_delta_pp:>+12.1f} pp",
        f"{'Mean prompt tokens':<30} {b.mean_prompt_tokens:>12.1f} {o.mean_prompt_tokens:>12.1f} {-diff.prompt_tokens_reduction_pct:>+13.1f}%",
        f"{'Wasted tokens / 10k queries':<30} {b.projected_wasted_tokens_per_10k:>12,} {o.projected_wasted_tokens_per_10k:>12,} {-diff.saved_wasted_tokens_per_10k:>+14,}",
    ]
    if diff.em_delta_pp is not None and diff.f1_delta_pp is not None:
        assert b.mean_exact_match is not None and o.mean_exact_match is not None
        assert b.mean_token_f1 is not None and o.mean_token_f1 is not None
        lines.append(
            f"{'Answer Exact Match (EM)':<30} {b.mean_exact_match*100:>11.1f}% {o.mean_exact_match*100:>11.1f}% {diff.em_delta_pp:>+12.1f} pp"
        )
        lines.append(
            f"{'Answer Token F1':<30} {b.mean_token_f1*100:>11.1f}% {o.mean_token_f1*100:>11.1f}% {diff.f1_delta_pp:>+12.1f} pp"
        )

    lines.extend([
        "",
        f"Projected prompt token savings per 10k queries: {diff.saved_prompt_tokens_per_10k:,} tokens ({diff.prompt_tokens_reduction_pct:.1f}% reduction)",
        "",
        "Position Drop Curve comparison:",
    ])
    all_ranks = sorted(set(b.position_drop_curve) | set(o.position_drop_curve))
    for r in all_ranks:
        b_val = f"{b.position_drop_curve[r]*100:5.1f}%" if r in b.position_drop_curve else "  n/a "
        o_val = f"{o.position_drop_curve[r]*100:5.1f}%" if r in o.position_drop_curve else "  n/a "
        lines.append(f"  Rank #{r:<2} | baseline {b_val} | optimized {o_val}")
    return "\n".join(lines)


def _svg_position_curve(diff: DiffReport) -> str:
    w, h = 680, 260
    pad_l, pad_r, pad_t, pad_b = 56, 24, 24, 42
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    ranks = sorted(set(diff.baseline.position_drop_curve) | set(diff.optimized.position_drop_curve))
    max_r = max(ranks) if ranks else 1

    def x_for(rank: int) -> float:
        if max_r == 1:
            return pad_l + plot_w / 2.0
        return pad_l + (rank - 1) / (max_r - 1) * plot_w

    def y_for(rate: float) -> float:
        return pad_t + (1.0 - max(0.0, min(1.0, rate))) * plot_h

    grid = []
    for pct in (0, 25, 50, 75, 100):
        y = y_for(pct / 100.0)
        grid.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#273142" stroke-width="1"/>')
        grid.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{pct}%</text>')

    x_labels = [
        f'<text x="{x_for(r):.1f}" y="{h - 14}" fill="#94a3b8" font-size="11" text-anchor="middle">#{r}</text>'
        for r in ranks
    ]

    def polyline(curve: dict[int, float], color: str) -> str:
        pts = [(x_for(r), y_for(curve[r])) for r in sorted(curve)]
        if not pts:
            return ""
        pt_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        circles = "".join(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{color}" stroke="#0f172a" stroke-width="1.5"/>'
            for x, y in pts
        )
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="{pt_str}"/>{circles}'

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Position Drop Curve">'
        f'{"".join(grid)}{"".join(x_labels)}'
        f'{polyline(diff.baseline.position_drop_curve, "#ef4444")}'
        f'{polyline(diff.optimized.position_drop_curve, "#22c55e")}'
        f'</svg>'
    )


def render_html_diff(diff: DiffReport) -> str:
    """Render a self-contained static HTML diff report with inline SVG charts."""
    b = diff.baseline
    o = diff.optimized
    b_lbl = html.escape(diff.baseline_label)
    o_lbl = html.escape(diff.optimized_label)

    rows = [
        ("Chunk Utilization Rate (CUR)", f"{b.chunk_utilization_rate*100:.1f}%", f"{o.chunk_utilization_rate*100:.1f}%", f"{diff.cur_delta_pp:+.1f} pp"),
        ("Context Waste Ratio (CWR)", f"{b.context_waste_ratio*100:.1f}%", f"{o.context_waste_ratio*100:.1f}%", f"{diff.cwr_delta_pp:+.1f} pp"),
        ("Near-duplicate chunk rate", f"{b.duplicate_chunk_rate*100:.1f}%", f"{o.duplicate_chunk_rate*100:.1f}%", f"{diff.dup_rate_delta_pp:+.1f} pp"),
        ("Mean prompt tokens", f"{b.mean_prompt_tokens:.1f}", f"{o.mean_prompt_tokens:.1f}", f"{-diff.prompt_tokens_reduction_pct:+.1f}%"),
        ("Wasted tokens / 10k queries", f"{b.projected_wasted_tokens_per_10k:,}", f"{o.projected_wasted_tokens_per_10k:,}", f"{-diff.saved_wasted_tokens_per_10k:+,}"),
    ]
    if diff.em_delta_pp is not None and diff.f1_delta_pp is not None:
        assert b.mean_exact_match is not None and o.mean_exact_match is not None
        assert b.mean_token_f1 is not None and o.mean_token_f1 is not None
        rows.append(("Answer Exact Match (EM)", f"{b.mean_exact_match*100:.1f}%", f"{o.mean_exact_match*100:.1f}%", f"{diff.em_delta_pp:+.1f} pp"))
        rows.append(("Answer Token F1", f"{b.mean_token_f1*100:.1f}%", f"{o.mean_token_f1*100:.1f}%", f"{diff.f1_delta_pp:+.1f} pp"))

    table_rows = "".join(
        f"<tr><td>{html.escape(m)}</td><td>{bv}</td><td>{ov}</td><td>{dv}</td></tr>"
        for m, bv, ov, dv in rows
    )
    svg_chart = _svg_position_curve(diff)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ctx-audit diff report</title>
<style>
  body {{ font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 32px; }}
  .wrap {{ max-width: 900px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; }}
  .sub {{ color: #94a3b8; font-size: 14px; margin-bottom: 24px; }}
  .cards {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 24px; }}
  .card {{ background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 16px; }}
  .card .k {{ color: #94a3b8; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .v {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
  .panel {{ background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 18px; margin-bottom: 20px; }}
  .panel h2 {{ font-size: 15px; margin: 0 0 12px; color: #cbd5e1; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ text-align: left; padding: 10px 8px; border-bottom: 1px solid #1f2937; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  td:nth-child(n+2), th:nth-child(n+2) {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .legend {{ font-size: 12px; color: #94a3b8; margin-bottom: 8px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>ctx-audit diff: {b_lbl} vs {o_lbl}</h1>
  <div class="sub">Traces: {b.num_traces} vs {o.num_traces} | Duplicate threshold: {b.dup_threshold:.2f} | Utilization threshold: {b.util_threshold:.2f}</div>
  <div class="cards">
    <div class="card"><div class="k">Chunk Utilization (CUR)</div><div class="v">{b.chunk_utilization_rate*100:.1f}% -&gt; {o.chunk_utilization_rate*100:.1f}%</div></div>
    <div class="card"><div class="k">Context Waste (CWR)</div><div class="v">{b.context_waste_ratio*100:.1f}% -&gt; {o.context_waste_ratio*100:.1f}%</div></div>
    <div class="card"><div class="k">Prompt Token Savings / 10k</div><div class="v">{diff.saved_prompt_tokens_per_10k:,} ({diff.prompt_tokens_reduction_pct:.1f}%)</div></div>
  </div>
  <div class="panel">
    <h2>Position Drop Curve (Utilization by Rank)</h2>
    <div class="legend"><span class="dot" style="background:#ef4444"></span>{b_lbl} &nbsp;&nbsp; <span class="dot" style="background:#22c55e"></span>{o_lbl}</div>
    {svg_chart}
  </div>
  <div class="panel">
    <h2>Metric Comparison</h2>
    <table>
      <thead><tr><th>Metric</th><th>{b_lbl}</th><th>{o_lbl}</th><th>Delta</th></tr></thead>
      <tbody>{table_rows}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
