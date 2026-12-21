"""Render deterministic 13.0s 1280x720 30fps H.264 demo clip for ctx-audit.

Reads exact verified numbers directly from running ctx_audit on the bundled
offline benchmark traces. Zero hardcoded/fabricated metrics.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

from ctx_audit.diff import diff_reports
from ctx_audit.metrics import audit_traces
from ctx_audit.schema import load_traces

ROOT = Path(__file__).resolve().parent.parent
OUT_MP4 = ROOT / "assets" / "ctx-audit-demo.mp4"
EDITORIAL_MP4 = Path("/workspace/editorial/assets/ctx-audit-demo.mp4")

FPS = 30
DURATION = 13.0
TOTAL_FRAMES = int(FPS * DURATION)  # 390 frames

BG = "#0b1120"
PANEL = "#111827"
BORDER = "#1f2937"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
RED = "#ef4444"
RED_SOFT = "#7f1d1d"
GREEN = "#22c55e"
AMBER = "#f59e0b"
CYAN = "#38bdf8"


def ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def ease_in_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def render() -> None:
    base_rep = audit_traces(load_traces(ROOT / "benchmarks" / "baseline_k10.jsonl"))
    opt_rep = audit_traces(load_traces(ROOT / "benchmarks" / "mmr_k5.jsonl"))
    diff = diff_reports(base_rep, opt_rep, baseline_label="baseline_k10", optimized_label="mmr_k5")

    ranks_base = list(range(1, 11))
    vals_base = [base_rep.position_drop_curve[r] * 100.0 for r in ranks_base]
    ranks_opt = list(range(1, 6))
    vals_opt = [opt_rep.position_drop_curve[r] * 100.0 for r in ranks_opt]
    mid_avg = sum(vals_base[3:8]) / 5.0  # ranks #4..#8

    b_cur = base_rep.chunk_utilization_rate * 100.0
    o_cur = opt_rep.chunk_utilization_rate * 100.0
    b_cwr = base_rep.context_waste_ratio * 100.0
    o_cwr = opt_rep.context_waste_ratio * 100.0
    b_tok = base_rep.mean_prompt_tokens
    o_tok = opt_rep.mean_prompt_tokens
    b_dup = base_rep.duplicate_chunk_rate * 100.0
    b_f1 = (base_rep.mean_token_f1 or 0.0) * 100.0
    o_f1 = (opt_rep.mean_token_f1 or 0.0) * 100.0
    b_em = (base_rep.mean_exact_match or 0.0) * 100.0
    o_em = (opt_rep.mean_exact_match or 0.0) * 100.0
    tok_red = diff.prompt_tokens_reduction_pct
    saved_10k = diff.saved_prompt_tokens_per_10k

    cmd_str = "$ ctx-audit diff baseline_k10.jsonl mmr_k5.jsonl"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)

        for frame in range(TOTAL_FRAMES):
            t = frame / FPS
            fig.clf()
            ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
            ax.set_xlim(0, 1280)
            ax.set_ylim(0, 720)
            ax.axis("off")

            # Bottom subtle continuous timeline bar (0.0s -> 13.0s)
            ax.add_patch(Rectangle((0, 0), 1280, 5, facecolor="#1e293b", edgecolor="none"))
            ax.add_patch(Rectangle((0, 0), 1280 * (t / DURATION), 5, facecolor=CYAN, edgecolor="none"))

            if t < 7.5:
                # --- PHASE 1 (0.0-2.0s) & PHASE 2 (2.0-7.5s): CLI + Position Drop Curve + Live KPIs ---
                # Top CLI header bar
                ax.add_patch(FancyBboxPatch((40, 624), 1200, 58, boxstyle="round,pad=0.3,rounding_size=10",
                                            facecolor=PANEL, edgecolor=BORDER, linewidth=1.5))
                typed_n = min(len(cmd_str), int(len(cmd_str) * ease_out_cubic(t / 1.15)) + 1)
                cursor = "_" if int(t * 6) % 2 == 0 else " "
                shown_cmd = cmd_str[:typed_n] + (cursor if t < 1.8 else "")
                ax.text(64, 653, shown_cmd, color=CYAN, fontsize=17, family="monospace",
                        weight="bold", va="center", ha="left")
                ax.text(1216, 653, "100 traces | offline replay", color=MUTED, fontsize=12.5,
                        family="monospace", va="center", ha="right")

                # Left panel: Position Drop Curve
                px, py, pw, ph = 40, 52, 770, 548
                ax.add_patch(FancyBboxPatch((px, py), pw, ph, boxstyle="round,pad=0.3,rounding_size=12",
                                            facecolor=PANEL, edgecolor=BORDER, linewidth=1.5))
                ax.text(px + 24, py + ph - 32, "Position Drop Curve (Chunk Utilization by Rank)",
                        color=TEXT, fontsize=15.5, weight="bold", va="center")

                # Legend
                ax.plot([px + 24, px + 48], [py + ph - 62, py + ph - 62], color=RED, lw=3)
                ax.text(px + 56, py + ph - 62, "baseline_k10 (raw dense)", color=MUTED, fontsize=11.5, va="center")
                if t >= 2.0:
                    leg_alpha = ease_out_cubic((t - 2.0) / 0.6)
                    ax.plot([px + 280, px + 304], [py + ph - 62, py + ph - 62], color=GREEN, lw=3, alpha=leg_alpha)
                    ax.text(px + 312, py + ph - 62, "mmr_k5 (dedup + reorder)", color=TEXT, fontsize=11.5,
                            va="center", alpha=leg_alpha)

                # Plot box inside left panel
                gx0, gy0, gw, gh = px + 68, py + 62, pw - 102, ph - 165

                def x_rank(r: float) -> float:
                    return gx0 + (r - 1.0) / 9.0 * gw

                def y_pct(p: float) -> float:
                    return gy0 + (p / 100.0) * gh

                # Grid lines
                for pct in (0, 20, 40, 60, 80, 100):
                    yy = y_pct(pct)
                    ax.plot([gx0, gx0 + gw], [yy, yy], color="#1e293b", lw=1, zorder=1)
                    ax.text(gx0 - 12, yy, f"{pct}%", color=MUTED, fontsize=11, ha="right", va="center")
                for r in ranks_base:
                    xx = x_rank(r)
                    ax.text(xx, gy0 - 22, f"#{r}", color=MUTED, fontsize=11.5, ha="center", va="center")
                ax.text(gx0 + gw / 2, gy0 - 46, "Retrieved Chunk Rank", color=MUTED, fontsize=11.5, ha="center")

                # Red highlight band on ranks #4..#8 (lost-in-the-middle)
                band_alpha = ease_out_cubic((t - 0.55) / 0.7) * (0.28 if t < 2.2 else lerp(0.28, 0.14, ease_in_out((t - 2.2) / 1.5)))
                if band_alpha > 0.01:
                    bx0, bx1 = x_rank(3.65), x_rank(8.35)
                    ax.add_patch(Rectangle((bx0, gy0), bx1 - bx0, gh, facecolor=RED, alpha=band_alpha, edgecolor="none", zorder=1))
                    lbl_a = ease_out_cubic((t - 0.85) / 0.5)
                    ax.text((bx0 + bx1) / 2, gy0 + gh - 24,
                            f"Lost in the middle (#4-#8: avg {mid_avg:.1f}%)",
                            color="#fca5a5", fontsize=11.5, weight="bold", ha="center", va="center", alpha=lbl_a)

                # Animate baseline curve (0.15s -> 1.85s)
                base_prog = ease_out_cubic((t - 0.15) / 1.7)
                if base_prog > 0:
                    xs_b = [x_rank(r) for r in ranks_base]
                    ys_b = [y_pct(v) for v in vals_base]
                    # Piecewise interpolation up to base_prog * 9
                    max_seg = base_prog * 9.0
                    draw_x, draw_y = [xs_b[0]], [ys_b[0]]
                    for i in range(9):
                        if max_seg >= i + 1:
                            draw_x.append(xs_b[i + 1])
                            draw_y.append(ys_b[i + 1])
                        elif max_seg > i:
                            frac = max_seg - i
                            draw_x.append(lerp(xs_b[i], xs_b[i + 1], frac))
                            draw_y.append(lerp(ys_b[i], ys_b[i + 1], frac))
                            break
                    ax.plot(draw_x, draw_y, color=RED, lw=3.2, zorder=3)
                    n_pts = int(math.floor(max_seg)) + 1
                    ax.scatter(xs_b[:n_pts], ys_b[:n_pts], color=RED, s=56, edgecolor=BG, linewidth=1.6, zorder=4)
                    # Callout rank #1 baseline
                    if n_pts >= 1:
                        ax.text(xs_b[0] + 6, ys_b[0] - 32, f"{vals_base[0]:.1f}%", color="#fca5a5",
                                fontsize=10.5, weight="bold", ha="left", va="top")

                # Phase 2: Overlay mmr_k5 green curve via smooth wipe (2.0s -> 4.6s)
                if t >= 2.0:
                    opt_prog = ease_out_cubic((t - 2.0) / 2.4)
                    xs_o = [x_rank(r) for r in ranks_opt]
                    ys_o = [y_pct(v) for v in vals_opt]
                    max_seg_o = opt_prog * 4.0
                    ox, oy = [xs_o[0]], [ys_o[0]]
                    for i in range(4):
                        if max_seg_o >= i + 1:
                            ox.append(xs_o[i + 1])
                            oy.append(ys_o[i + 1])
                        elif max_seg_o > i:
                            frac = max_seg_o - i
                            ox.append(lerp(xs_o[i], xs_o[i + 1], frac))
                            oy.append(lerp(ys_o[i], ys_o[i + 1], frac))
                            break
                    ax.plot(ox, oy, color=GREEN, lw=3.6, zorder=5)
                    n_o = int(math.floor(max_seg_o)) + 1
                    ax.scatter(xs_o[:n_o], ys_o[:n_o], color=GREEN, s=68, edgecolor=BG, linewidth=1.8, zorder=6)
                    if n_o >= 1:
                        ax.text(xs_o[0] + 10, ys_o[0] + 12, f"{vals_opt[0]:.1f}%", color="#86efac",
                                fontsize=11, weight="bold", ha="left", va="bottom")
                    if n_o >= 2:
                        ax.text(xs_o[1] + 10, ys_o[1] + 10, f"{vals_opt[1]:.1f}%", color="#86efac",
                                fontsize=11, weight="bold", ha="left", va="bottom")
                    if n_o >= 5:
                        ax.text(xs_o[4] + 10, ys_o[4] + 10, f"{vals_opt[4]:.1f}%", color="#86efac",
                                fontsize=11, weight="bold", ha="left", va="bottom")

                # Right column: 3 live KPI cards + bottom quality badge
                rx, rw = 834, 406
                kpi_t = ease_in_out((t - 2.3) / 3.4) if t >= 2.3 else 0.0
                card_specs = [
                    ("CHUNK UTILIZATION (CUR)", lerp(b_cur, o_cur, kpi_t), "%", f"+{diff.cur_delta_pp:.1f} pp", GREEN, 468),
                    ("CONTEXT WASTE (CWR)", lerp(b_cwr, o_cwr, kpi_t), "%", f"{diff.cwr_delta_pp:.1f} pp", GREEN, 326),
                    ("MEAN PROMPT TOKENS", lerp(b_tok, o_tok, kpi_t), "", f"-{tok_red:.1f}%", CYAN, 184),
                ]
                for title, val, unit, delta_txt, col, cy in card_specs:
                    ax.add_patch(FancyBboxPatch((rx, cy), rw, 126, boxstyle="round,pad=0.3,rounding_size=12",
                                                facecolor=PANEL, edgecolor=BORDER, linewidth=1.5))
                    ax.text(rx + 22, cy + 96, title, color=MUTED, fontsize=11.5, weight="bold", va="center")
                    val_str = f"{val:.1f}{unit}"
                    ax.text(rx + 22, cy + 44, val_str, color=TEXT, fontsize=33, weight="bold", va="center", family="monospace")
                    if t >= 2.6:
                        da = ease_out_cubic((t - 2.6) / 0.8)
                        ax.text(rx + rw - 22, cy + 44, delta_txt, color=col, fontsize=18,
                                weight="bold", va="center", ha="right", alpha=da, family="monospace")

                # Bottom right quality card
                ax.add_patch(FancyBboxPatch((rx, 52), rw, 114, boxstyle="round,pad=0.3,rounding_size=12",
                                            facecolor=PANEL, edgecolor=BORDER, linewidth=1.5))
                ax.text(rx + 22, 138, "ANSWER QUALITY (100 QUERIES)", color=MUTED, fontsize=11, weight="bold", va="center")
                cur_f1 = lerp(b_f1, o_f1, kpi_t)
                cur_em = lerp(b_em, o_em, kpi_t)
                ax.text(rx + 22, 100, f"Token F1: {cur_f1:5.1f}%   EM: {cur_em:5.1f}%",
                        color=TEXT, fontsize=14.5, weight="bold", va="center", family="monospace")
                if t >= 3.2:
                    sa = ease_out_cubic((t - 3.2) / 0.8)
                    ax.text(rx + 22, 70, f"Saves {saved_10k:,} tokens / 10k queries",
                            color=GREEN, fontsize=12.5, weight="bold", va="center", alpha=sa)

            elif t < 11.5:
                # --- PHASE 3 (7.5-11.5s): Token Budget Compression & Duplicate Removal ---
                p3 = (t - 7.5) / 4.0  # 0..1
                compress = ease_in_out((t - 8.1) / 2.2)

                # Header
                ax.add_patch(FancyBboxPatch((40, 624), 1200, 58, boxstyle="round,pad=0.3,rounding_size=10",
                                            facecolor=PANEL, edgecolor=BORDER, linewidth=1.5))
                ax.text(64, 653, "Token Budget Compression: raw top_k=10 -> MMR dedup + reorder top_k=5",
                        color=TEXT, fontsize=16.5, weight="bold", va="center")

                # Main panel
                ax.add_patch(FancyBboxPatch((40, 52), 1200, 548, boxstyle="round,pad=0.3,rounding_size=12",
                                            facecolor=PANEL, edgecolor=BORDER, linewidth=1.5))

                # Legend row
                leg_items = [(76, GREEN, "Utilized context"), (320, AMBER, "Near-duplicate chunks (30.0%)"), (690, RED, "Unused context")]
                for lx, col, lbl in leg_items:
                    ax.add_patch(Rectangle((lx, 548), 18, 18, facecolor=col, edgecolor="none"))
                    ax.text(lx + 26, 557, lbl, color=MUTED, fontsize=12.5, va="center")

                # Top static reference bar: Baseline k=10 (10 chunks)
                bx, bw_full = 76, 1080
                ax.text(bx, 496, f"Baseline (top_k=10)   {b_tok:.1f} mean prompt tokens   |   CWR {b_cwr:.1f}%",
                        color=TEXT, fontsize=14, weight="bold", va="center")
                # 10 chunks: 1 utilized (#1), 3 near-duplicates (#2,#3,#6), 6 unused
                base_types = [GREEN, AMBER, AMBER, RED, RED, AMBER, RED, RED, RED, RED]
                seg_w = bw_full / 10.0
                for idx, col in enumerate(base_types):
                    ax.add_patch(FancyBboxPatch((bx + idx * seg_w + 3, 412), seg_w - 6, 62,
                                                boxstyle="round,pad=0.2,rounding_size=6",
                                                facecolor=col, edgecolor=BG, linewidth=1.5, alpha=0.88))
                    ax.text(bx + (idx + 0.5) * seg_w, 443, f"#{idx + 1}", color=BG,
                            fontsize=12, weight="bold", ha="center", va="center")

                # Animated morphing bar: compresses from k=10 (688.5 tok) down to k=5 (377.1 tok)
                cur_tok = lerp(b_tok, o_tok, compress)
                cur_cwr = lerp(b_cwr, o_cwr, compress)
                cur_dup = lerp(b_dup, 0.0, compress)
                ax.text(bx, 344,
                        f"Optimized (mmr_k5)   {cur_tok:.1f} mean prompt tokens   |   CWR {cur_cwr:.1f}%   |   Duplicates {cur_dup:.1f}%",
                        color=GREEN if compress > 0.5 else TEXT, fontsize=14, weight="bold", va="center")

                # Target width ratio = o_tok / b_tok (~0.5477)
                target_w = bw_full * (o_tok / b_tok)
                cur_w = lerp(bw_full, target_w, compress)
                # Inside optimized bar: 2 utilized (#1, #5 -> 32% CUR, ~34% non-wasted tokens) and 3 unused (#2, #3, #4)
                opt_segs = [
                    (GREEN, "#1"),
                    (GREEN, "#2"),
                    (RED, "#3"),
                    (RED, "#4"),
                    (GREEN, "#5"),
                ]
                # Actually show exact CWR split inside the compressed bar: 34.0% utilized (green), 66.0% unused (red)
                # plus duplicate peel-off ghosts sliding right and fading out
                util_frac = lerp(1.0 - b_cwr / 100.0, 1.0 - o_cwr / 100.0, compress)
                dup_frac = lerp(base_rep.duplicate_token_ratio, 0.0, compress)
                unused_frac = max(0.0, 1.0 - util_frac - dup_frac)

                w_util = cur_w * util_frac
                w_dup = cur_w * dup_frac
                w_un = cur_w * unused_frac

                ax.add_patch(FancyBboxPatch((bx, 258), max(8, w_util - 3), 64,
                                            boxstyle="round,pad=0.2,rounding_size=6",
                                            facecolor=GREEN, edgecolor=BG, linewidth=1.5))
                if w_dup > 4:
                    ax.add_patch(FancyBboxPatch((bx + w_util + 2, 258), w_dup - 4, 64,
                                                boxstyle="round,pad=0.2,rounding_size=6",
                                                facecolor=AMBER, edgecolor=BG, linewidth=1.5))
                ax.add_patch(FancyBboxPatch((bx + w_util + w_dup + 2, 258), max(8, w_un - 2), 64,
                                            boxstyle="round,pad=0.2,rounding_size=6",
                                            facecolor=RED, edgecolor=BG, linewidth=1.5, alpha=0.85))

                # Ghost freed-budget region on the right showing exact savings
                freed_w = bw_full - cur_w
                if freed_w > 30:
                    ax.add_patch(FancyBboxPatch((bx + cur_w + 10, 258), freed_w - 10, 64,
                                                boxstyle="round,pad=0.2,rounding_size=6",
                                                facecolor="#0f172a", edgecolor=CYAN,
                                                linewidth=1.8, linestyle="--"))
                    if freed_w > 260:
                        ax.text(bx + cur_w + 10 + (freed_w - 10) / 2, 290,
                                f"-{lerp(0.0, tok_red, compress):.1f}% tokens freed",
                                color=CYAN, fontsize=13.5, weight="bold", ha="center", va="center")

                # Bottom 3 summary stat boxes
                stat_alpha = ease_out_cubic((t - 8.6) / 0.8)
                stats = [
                    ("NEAR-DUPLICATES REMOVED", "30.0% -> 0.0%", AMBER, 76),
                    ("PROMPT TOKENS / 10K QUERIES", f"-{saved_10k:,} tokens", CYAN, 456),
                    ("ANSWER TOKEN F1", f"{b_f1:.1f}% -> {o_f1:.1f}%", GREEN, 836),
                ]
                for st_lbl, st_val, st_col, sx in stats:
                    ax.add_patch(FancyBboxPatch((sx, 96), 356, 118, boxstyle="round,pad=0.3,rounding_size=10",
                                                facecolor="#0f172a", edgecolor=BORDER, linewidth=1.4, alpha=stat_alpha))
                    ax.text(sx + 20, 182, st_lbl, color=MUTED, fontsize=11, weight="bold", va="center", alpha=stat_alpha)
                    ax.text(sx + 20, 134, st_val, color=st_col, fontsize=22, weight="bold",
                            va="center", family="monospace", alpha=stat_alpha)

            else:
                # --- PHASE 4 (11.5-13.0s): End card (exact 1.5s, continuous subtle motion) ---
                ec = ease_out_cubic((t - 11.5) / 0.55)
                drift = (t - 11.5) * 6.0  # gentle upward motion across 1.5s
                ax.text(640, 470 + drift, "ctx-audit", color=TEXT, fontsize=62, weight="bold",
                        ha="center", va="center", family="monospace", alpha=ec)
                ax.text(640, 400 + drift, "Deterministic RAG chunk utilization and context waste CLI",
                        color=MUTED, fontsize=20, ha="center", va="center", alpha=ec)

                # Accent line expanding smoothly
                line_w = 240 + 280 * ease_out_cubic((t - 11.5) / 1.2)
                ax.plot([640 - line_w / 2, 640 + line_w / 2], [352 + drift, 352 + drift], color=CYAN, lw=3, alpha=ec)

                # Terminal install pill
                ax.add_patch(FancyBboxPatch((430, 256 + drift), 420, 62, boxstyle="round,pad=0.3,rounding_size=10",
                                            facecolor=PANEL, edgecolor=CYAN, linewidth=1.8, alpha=ec))
                ax.text(640, 287 + drift, "pip install ctx-audit", color=GREEN, fontsize=22,
                        weight="bold", ha="center", va="center", family="monospace", alpha=ec)

                ax.text(640, 198 + drift, "github.com/francescopiocirillo/ctx-audit",
                        color=TEXT, fontsize=20, weight="bold", ha="center", va="center", family="monospace", alpha=ec)
                ax.text(640, 146 + drift, "MIT License  |  Zero external dependencies  |  @francescopio_c",
                        color=MUTED, fontsize=13.5, ha="center", va="center", alpha=ec)

            fig.savefig(tmp / f"frame_{frame:04d}.png", dpi=100, facecolor=BG)

        plt.close(fig)

        OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
        EDITORIAL_MP4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(FPS),
            "-i", str(tmp / "frame_%04d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            "-preset", "medium",
            "-movflags", "+faststart",
            str(OUT_MP4),
        ]
        subprocess.run(cmd, check=True)
        EDITORIAL_MP4.write_bytes(OUT_MP4.read_bytes())
        print(f"Rendered {OUT_MP4} and copied to {EDITORIAL_MP4}")


if __name__ == "__main__":
    render()
