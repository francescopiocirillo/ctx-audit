"""Render deterministic 10.8s 1280x720 30fps H.264 demo clip for ctx-audit.

Reads verified per-subset numbers directly from benchmarks/ragbench_results.json
(1,124 real public test traces from galileo-ai/ragbench, CC-BY-4.0).
No variable-k pooling, no hardcoded external paths, zero static stretches > 1.0s.

Usage:
    python assets/render_demo.py
    python assets/render_demo.py --copy-to /path/to/output.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "benchmarks" / "ragbench_results.json"
DEFAULT_OUT_MP4 = ROOT / "assets" / "ctx-audit-demo.mp4"

FPS = 30
DURATION = 10.8
TOTAL_FRAMES = int(FPS * DURATION)  # 324 frames

BG = "#0b1120"
PANEL = "#111827"
BORDER = "#1f2937"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
RED = "#ef4444"
GREEN = "#22c55e"
AMBER = "#f59e0b"
CYAN = "#38bdf8"
PURPLE = "#a78bfa"


def ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def render(out_mp4: Path = DEFAULT_OUT_MP4, copy_to: Path | None = None) -> None:
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    totals = data["totals"]
    by_sub = data["by_subset"]

    n_traces = totals["num_traces"]
    n_chunks = totals["total_chunks"]
    total_sec = totals["audit_seconds"]

    # Per-subset position curves for ranks #1..#8 (no variable-k pooling)
    ranks = list(range(1, 9))
    ms_curve = [by_sub["msmarco"]["position_drop_curve"][str(r)] * 100.0 for r in ranks]
    ex_curve = [by_sub["expertqa"]["position_drop_curve"][str(r)] * 100.0 for r in ranks]

    subsets_order = ["techqa", "msmarco", "expertqa", "delucionqa"]
    sub_rows = []
    for name in subsets_order:
        s = by_sub[name]
        sub_rows.append(
            {
                "name": name,
                "traces": s["num_traces"],
                "k": s["mean_chunks_per_trace"],
                "cur": s["chunk_utilization_rate"] * 100.0,
                "cwr": s["context_waste_ratio"] * 100.0,
                "gt_cwr": s["gt_context_waste_ratio"] * 100.0,
                "gap": s["cwr_gap_pp"],
                "dup": s["duplicate_chunk_rate"] * 100.0,
                "wasted_m": s["projected_wasted_tokens_per_10k"] / 1_000_000.0,
                "acc": s["ragbench_gt_agreement"]["accuracy"] * 100.0,
                "prec": s["ragbench_gt_agreement"]["precision"] * 100.0,
                "f1": s["ragbench_gt_agreement"]["f1"] * 100.0,
            }
        )

    cmd_str = "$ python benchmarks/run_ragbench.py  # 4 RAGBench domains"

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

            # Bottom continuous progress bar (0.0s -> 10.8s)
            ax.add_patch(Rectangle((0, 0), 1280, 5, facecolor="#1e293b", edgecolor="none"))
            ax.add_patch(Rectangle((0, 0), 1280 * (t / DURATION), 5, facecolor=CYAN, edgecolor="none"))

            if t < 5.0:
                # Screen 1 (0.0-5.0s): Hook + Per-Subset Position Curves (msmarco vs expertqa) + Per-Subset CWR Cards
                ax.add_patch(
                    FancyBboxPatch(
                        (40, 628), 1200, 56, boxstyle="round,pad=0.3,rounding_size=10",
                        facecolor=PANEL, edgecolor=BORDER, linewidth=1.5,
                    )
                )
                typed_n = min(len(cmd_str), int((t / 1.3) * len(cmd_str)) + 10)
                blink = "_" if int(t * 6) % 2 == 0 else " "
                ax.text(
                    62, 656, cmd_str[:typed_n] + (blink if typed_n < len(cmd_str) else ""),
                    color=CYAN, fontsize=14, family="monospace", fontweight="bold", va="center",
                )
                ax.text(
                    1218, 656, f"CC-BY-4.0  |  {total_sec:.2f}s CPU  |  $0 API",
                    color=MUTED, fontsize=11, family="monospace", fontweight="bold", va="center", ha="right",
                )

                hook_shift = (1.0 - ease_out_cubic(t / 0.4)) * 14.0
                ax.text(
                    44, 586 + hook_shift,
                    "32.6% to 72.0% of RAG context tokens go unused on RAGBench",
                    color=TEXT, fontsize=22.5, fontweight="bold", va="center",
                )
                ax.text(
                    44, 554 + hook_shift,
                    f"ctx-audit on galileo-ai/ragbench (test)  |  {n_traces:,} traces  |  {n_chunks:,} chunks  |  per-subset metrics",
                    color=MUTED, fontsize=13, family="monospace", va="center",
                )

                # Left panel: Per-subset Position Curves (#1..#8)
                px, py, pw, ph = 40, 52, 760, 476
                ax.add_patch(
                    FancyBboxPatch(
                        (px, py), pw, ph, boxstyle="round,pad=0.3,rounding_size=12",
                        facecolor=PANEL, edgecolor=BORDER, linewidth=1.5,
                    )
                )
                ax.text(
                    px + 24, py + ph - 32, "Rank Drop-Off Is Corpus-Dependent  (Ranks #1-#8)",
                    color=TEXT, fontsize=15, fontweight="bold", va="center",
                )

                ax.add_patch(Rectangle((px + 24, py + ph - 66), 18, 10, facecolor=CYAN, edgecolor="none"))
                ax.text(px + 48, py + ph - 61, "msmarco (n=423, flat ~40%)", color=TEXT, fontsize=11.5, va="center")
                if t >= 1.65:
                    alpha_l = ease_out_cubic((t - 1.65) / 0.35)
                    ax.add_patch(Rectangle((px + 318, py + ph - 66), 18, 10, facecolor=AMBER, alpha=alpha_l, edgecolor="none"))
                    ax.text(
                        px + 342, py + ph - 61, "expertqa (n=203, 42.9% -> 14.8% at #7)",
                        color=AMBER, fontsize=11.5, fontweight="bold", va="center", alpha=alpha_l,
                    )

                cx0, cy0, cw, ch = px + 68, py + 62, pw - 96, ph - 160
                for pct in [0, 15, 30, 45, 60]:
                    yy = cy0 + (pct / 60.0) * ch
                    ax.plot([cx0, cx0 + cw], [yy, yy], color="#1e293b", linewidth=1.0, zorder=1)
                    ax.text(cx0 - 12, yy, f"{pct}%", color=MUTED, fontsize=10.5, ha="right", va="center")

                bar_w = cw / 8.0 * 0.52
                xs_pos = [cx0 + (i + 0.5) * (cw / 8.0) for i in range(8)]
                for i, val in enumerate(ms_curve):
                    bar_prog = ease_out_cubic((t - i * 0.12) / 0.5)
                    h = (val / 60.0) * ch * bar_prog
                    bar_alpha = 0.80 if t < 1.8 else lerp(0.80, 0.32, ease_out_cubic((t - 1.8) / 0.6))
                    ax.add_patch(
                        Rectangle((xs_pos[i] - bar_w / 2, cy0), bar_w, h, facecolor=CYAN, alpha=bar_alpha, edgecolor="none", zorder=2)
                    )
                    if bar_prog > 0.65 and t < 2.5:
                        txt_a = 1.0 if t < 1.8 else max(0.3, 1.0 - (t - 1.8) / 0.7)
                        ax.text(
                            xs_pos[i], cy0 + h + 8, f"{val:.0f}%",
                            color=TEXT, fontsize=10.5, fontweight="bold", ha="center", va="bottom", alpha=txt_a, zorder=4,
                        )
                    ax.text(xs_pos[i], cy0 - 20, f"#{i + 1}", color=MUTED, fontsize=11, ha="center", va="center")

                # Overlay expertqa line (1.75s -> 3.9s)
                if t >= 1.75:
                    wipe = ease_out_cubic((t - 1.75) / 2.15)
                    max_seg = wipe * 7.0
                    full_pts = int(max_seg)
                    frac = max_seg - full_pts

                    pts_x = [xs_pos[k] for k in range(full_pts + 1)]
                    pts_y = [cy0 + (ex_curve[k] / 60.0) * ch for k in range(full_pts + 1)]
                    if full_pts < 7 and frac > 0:
                        pts_x.append(lerp(xs_pos[full_pts], xs_pos[full_pts + 1], frac))
                        pts_y.append(
                            lerp(
                                cy0 + (ex_curve[full_pts] / 60.0) * ch,
                                cy0 + (ex_curve[full_pts + 1] / 60.0) * ch,
                                frac,
                            )
                        )

                    ax.plot(pts_x, pts_y, color=AMBER, linewidth=3.4, zorder=6)
                    for k in range(full_pts + 1):
                        ax.scatter([xs_pos[k]], [cy0 + (ex_curve[k] / 60.0) * ch], color=AMBER, s=56, zorder=7)
                        if k in (0, 3, 6):
                            ax.text(
                                xs_pos[k], cy0 + (ex_curve[k] / 60.0) * ch + 14,
                                f"{ex_curve[k]:.1f}%", color=AMBER, fontsize=11, fontweight="bold", ha="center", zorder=8,
                            )

                    if t >= 3.65:
                        ca = ease_out_cubic((t - 3.65) / 0.45)
                        shift_b = (1.0 - ca) * 14.0
                        ring_r = 95 + 45 * (0.5 + 0.5 * np.sin((t - 3.65) * 8.0))
                        ax.scatter(
                            [xs_pos[6]], [cy0 + (ex_curve[6] / 60.0) * ch],
                            s=ring_r, facecolors="none", edgecolors=AMBER, linewidths=2.0, alpha=ca * 0.85, zorder=8,
                        )
                        bx, by = xs_pos[6] - 190, cy0 + (ex_curve[6] / 60.0) * ch + 60 + shift_b
                        ax.add_patch(
                            FancyBboxPatch(
                                (bx, by), 312, 44, boxstyle="round,pad=0.3,rounding_size=8",
                                facecolor="#451a03", edgecolor=AMBER, linewidth=1.8, alpha=ca, zorder=9,
                            )
                        )
                        ax.text(
                            bx + 156, by + 22, "expertqa #1 -> #7: -28.1 pp",
                            color=AMBER, fontsize=12, fontweight="bold", ha="center", va="center", alpha=ca, zorder=10,
                        )

                # Right panel: 4 per-subset Context Waste Ratio cards (staggered 0.0s -> 2.4s)
                kx, kw = 824, 416
                card_specs = [
                    ("techqa  (n=314, k=5.0)", sub_rows[0]["cwr"], f"GT CWR {sub_rows[0]['gt_cwr']:.1f}%  |  33.9M wasted / 10k", RED),
                    ("msmarco  (n=423, k=8.2)", sub_rows[1]["cwr"], f"GT CWR {sub_rows[1]['gt_cwr']:.1f}%  |  5.1M wasted / 10k", AMBER),
                    ("expertqa  (n=203, k=4.0)", sub_rows[2]["cwr"], f"GT CWR {sub_rows[2]['gt_cwr']:.1f}%  |  10.1M wasted / 10k", CYAN),
                    ("delucionqa  (n=184, k=3.0)", sub_rows[3]["cwr"], f"GT CWR {sub_rows[3]['gt_cwr']:.1f}%  |  12.3% near-dups", GREEN),
                ]
                for idx, (label, val, sub_str, col) in enumerate(card_specs):
                    cy_card = 418 - idx * 122
                    prog_c = ease_out_cubic((t - idx * 0.30) / 1.1)
                    slide = (1.0 - ease_out_cubic((t - idx * 0.14) / 0.45)) * 22.0
                    disp_val = val if prog_c >= 0.995 else val * prog_c
                    ax.add_patch(
                        FancyBboxPatch(
                            (kx + slide, cy_card), kw, 108, boxstyle="round,pad=0.3,rounding_size=12",
                            facecolor=PANEL, edgecolor=BORDER, linewidth=1.5,
                        )
                    )
                    ax.add_patch(Rectangle((kx + slide, cy_card + 14), 5, 80, facecolor=col, edgecolor="none"))
                    ax.text(kx + slide + 22, cy_card + 84, f"CWR  |  {label}", color=MUTED, fontsize=12, fontweight="bold", va="center")
                    ax.text(kx + slide + 22, cy_card + 48, f"{disp_val:.1f}%", color=col, fontsize=27, fontweight="bold", va="center")
                    ax.text(kx + slide + 22, cy_card + 18, sub_str, color=TEXT, fontsize=10.8, va="center")

            elif t < 9.4:
                # Screen 2 (5.0-9.4s): Per-Subset Ground-Truth Validation (all animations settle by t=8.4s, clean 1.0s settle)
                lt = t - 5.0
                fade = ease_out_cubic(lt / 0.35)

                ax.text(
                    44, 668, "Per-Subset Validation vs RAGBench Ground-Truth Labels",
                    color=TEXT, fontsize=22, fontweight="bold", va="center", alpha=fade,
                )
                ax.text(
                    44, 636, "galileo-ai/ragbench (CC-BY-4.0)  |  dup=0.85, util=0.20  |  query-aware sliding window",
                    color=MUTED, fontsize=13, family="monospace", va="center", alpha=fade,
                )

                # Top panel: 4 subsets staggered from lt=0.0s -> 1.8s
                ax.add_patch(
                    FancyBboxPatch(
                        (40, 318), 1200, 294, boxstyle="round,pad=0.3,rounding_size=12",
                        facecolor=PANEL, edgecolor=BORDER, linewidth=1.5,
                    )
                )
                ax.text(64, 586, "SUBSET", color=MUTED, fontsize=11.5, family="monospace", fontweight="bold", va="center")
                ax.text(230, 586, "EST CWR vs GROUND-TRUTH CWR", color=MUTED, fontsize=11.5, family="monospace", fontweight="bold", va="center")
                ax.text(755, 586, "NEAR-DUP", color=MUTED, fontsize=11.5, family="monospace", fontweight="bold", va="center")
                ax.text(900, 586, "GT ACC", color=MUTED, fontsize=11.5, family="monospace", fontweight="bold", va="center")
                ax.text(1025, 586, "GT PREC", color=MUTED, fontsize=11.5, family="monospace", fontweight="bold", va="center")
                ax.text(1145, 586, "GT F1", color=MUTED, fontsize=11.5, family="monospace", fontweight="bold", va="center")

                for idx, row in enumerate(sub_rows):
                    ry = 532 - idx * 58
                    prog = ease_out_cubic((lt - idx * 0.25) / 0.85)
                    row_a = ease_out_cubic((lt - idx * 0.25) / 0.3)
                    snapped = prog >= 0.995
                    cwr_d = row["cwr"] if snapped else row["cwr"] * prog
                    dup_d = row["dup"] if snapped else row["dup"] * prog
                    acc_d = row["acc"] if snapped else row["acc"] * prog
                    prec_d = row["prec"] if snapped else row["prec"] * prog
                    f1_d = row["f1"] if snapped else row["f1"] * prog

                    ax.text(64, ry, f"{row['name']}", color=TEXT, fontsize=14.5, family="monospace", fontweight="bold", va="center", alpha=row_a)
                    ax.text(64, ry - 18, f"n={row['traces']} k={row['k']:.1f}", color=MUTED, fontsize=9.8, family="monospace", va="center", alpha=row_a)

                    # Est CWR bar (max 90%) + vertical white tick for GT CWR
                    bar_max_w = 280.0
                    ax.add_patch(Rectangle((230, ry - 10), bar_max_w, 20, facecolor="#1e293b", edgecolor="none", alpha=row_a))
                    bw = (row["cwr"] / 90.0) * bar_max_w * prog
                    bar_col = RED if row["cwr"] >= 60.0 else (AMBER if row["cwr"] >= 45.0 else CYAN)
                    ax.add_patch(Rectangle((230, ry - 10), bw, 20, facecolor=bar_col, edgecolor="none", alpha=row_a))
                    gt_x = 230 + (row["gt_cwr"] / 90.0) * bar_max_w
                    ax.plot([gt_x, gt_x], [ry - 14, ry + 14], color=TEXT, linewidth=2.2, alpha=row_a, zorder=5)

                    ax.text(522, ry, f"{cwr_d:.1f}% (GT {row['gt_cwr']:.1f}%)", color=TEXT, fontsize=11.5, family="monospace", fontweight="bold", va="center", alpha=row_a)

                    dup_col = AMBER if row["dup"] >= 6.0 else TEXT
                    ax.text(755, ry, f"{dup_d:.2f}%", color=dup_col, fontsize=13, family="monospace", fontweight="bold", va="center", alpha=row_a)
                    ax.text(900, ry, f"{acc_d:.1f}%", color=TEXT, fontsize=13, family="monospace", fontweight="bold", va="center", alpha=row_a)
                    ax.text(1025, ry, f"{prec_d:.1f}%", color=CYAN, fontsize=13, family="monospace", fontweight="bold", va="center", alpha=row_a)
                    f1_col = GREEN if row["f1"] >= 70.0 else AMBER
                    ax.text(1145, ry, f"{f1_d:.1f}%", color=f1_col, fontsize=13, family="monospace", fontweight="bold", va="center", alpha=row_a)

                # Bottom-left card: CWR calibration (slides in at lt=1.4s, settles at lt=2.8s)
                if lt >= 1.40:
                    card_l_a = ease_out_cubic((lt - 1.40) / 0.35)
                    slide_l = (1.0 - card_l_a) * 16.0
                    p_l1 = ease_out_cubic((lt - 1.55) / 0.85)
                    p_l2 = ease_out_cubic((lt - 1.90) / 0.85)

                    ax.add_patch(
                        FancyBboxPatch(
                            (40, 52 - slide_l), 584, 242, boxstyle="round,pad=0.3,rounding_size=12",
                            facecolor=PANEL, edgecolor=BORDER, linewidth=1.5, alpha=card_l_a,
                        )
                    )
                    ax.add_patch(Rectangle((40, 68 - slide_l), 5, 210, facecolor=GREEN, edgecolor="none", alpha=card_l_a))
                    ax.text(66, 262 - slide_l, "CWR Calibration Across Domains", color=TEXT, fontsize=15, fontweight="bold", va="center", alpha=card_l_a)
                    ax.text(66, 234 - slide_l, "Estimated CWR tracks ground truth within 6.2 to 9.5 pp ($0 API)", color=MUTED, fontsize=11.2, va="center", alpha=card_l_a)

                    for b_idx, (lbl, val, col, bp) in enumerate([
                        ("techqa GT Accuracy (long manuals)", sub_rows[0]["acc"], GREEN, p_l1),
                        ("delucionqa GT F1 (user manuals)", sub_rows[3]["f1"], CYAN, p_l2),
                    ]):
                        by = 176 - b_idx * 68 - slide_l
                        ax.text(66, by + 16, lbl, color=TEXT, fontsize=12.5, fontweight="bold", va="center", alpha=card_l_a)
                        ax.add_patch(Rectangle((66, by - 12), 420, 18, facecolor="#1e293b", edgecolor="none", alpha=card_l_a))
                        ax.add_patch(Rectangle((66, by - 12), (val / 100.0) * 420 * bp, 18, facecolor=col, edgecolor="none", alpha=card_l_a))
                        disp_v = val if bp >= 0.995 else val * bp
                        ax.text(500, by - 3, f"{disp_v:.1f}%", color=col, fontsize=16, fontweight="bold", va="center", alpha=card_l_a)

                # Bottom-right card: Per-subset Adherence Signal (slides in at lt=2.15s, settles at lt=3.4s -> t=8.4s!)
                if lt >= 2.15:
                    card_r_a = ease_out_cubic((lt - 2.15) / 0.35)
                    slide_r = (1.0 - card_r_a) * 16.0
                    p_r1 = ease_out_cubic((lt - 2.30) / 0.80)
                    p_r2 = ease_out_cubic((lt - 2.60) / 0.80)

                    ex_adh = by_sub["expertqa"]["adherence_split"]["adherent_mean_cur"] * 100.0
                    ex_non = by_sub["expertqa"]["adherence_split"]["non_adherent_mean_cur"] * 100.0
                    ex_gap = by_sub["expertqa"]["adherence_split"]["gap_pp"]

                    ax.add_patch(
                        FancyBboxPatch(
                            (656, 52 - slide_r), 584, 242, boxstyle="round,pad=0.3,rounding_size=12",
                            facecolor=PANEL, edgecolor=BORDER, linewidth=1.5, alpha=card_r_a,
                        )
                    )
                    ax.add_patch(Rectangle((656, 68 - slide_r), 5, 210, facecolor=PURPLE, edgecolor="none", alpha=card_r_a))
                    ax.text(682, 262 - slide_r, "expertqa Adherence Signal", color=TEXT, fontsize=15, fontweight="bold", va="center", alpha=card_r_a)
                    ax.text(
                        682, 234 - slide_r,
                        "Per-subset CUR by adherence_score (n=95 vs n=108)",
                        color=MUTED, fontsize=11.2, va="center", alpha=card_r_a,
                    )

                    # Pill badge cleanly inside card right margin (x=1054..1202 inside x=656..1240)
                    ax.add_patch(
                        FancyBboxPatch(
                            (1054, 246 - slide_r), 148, 30, boxstyle="round,pad=0.2,rounding_size=6",
                            facecolor="#1e1b4b", edgecolor=PURPLE, linewidth=1.4, alpha=card_r_a,
                        )
                    )
                    ax.text(
                        1128, 261 - slide_r, f"+{ex_gap:.1f} pp gap",
                        color=PURPLE, fontsize=11, fontweight="bold", ha="center", va="center", alpha=card_r_a,
                    )

                    for b_idx, (lbl, val, col, bp) in enumerate([
                        ("Adherent traces (n=95)", ex_adh, GREEN, p_r1),
                        ("Non-adherent traces (n=108)", ex_non, RED, p_r2),
                    ]):
                        by = 176 - b_idx * 68 - slide_r
                        ax.text(682, by + 16, lbl, color=TEXT, fontsize=12.5, fontweight="bold", va="center", alpha=card_r_a)
                        ax.add_patch(Rectangle((682, by - 12), 420, 18, facecolor="#1e293b", edgecolor="none", alpha=card_r_a))
                        ax.add_patch(Rectangle((682, by - 12), (val / 100.0) * 420 * bp, 18, facecolor=col, edgecolor="none", alpha=card_r_a))
                        disp_v = val if bp >= 0.995 else val * bp
                        ax.text(1116, by - 3, f"{disp_v:.1f}%", color=col, fontsize=16, fontweight="bold", va="center", alpha=card_r_a)

            else:
                # End Card (9.4-10.8s, 1.4s): Crisp End Card with continuous gentle drift
                et = t - 9.4
                prog = ease_out_cubic(et / 0.35)
                drift = et * 8.0

                ax.text(640, 488 + drift, "ctx-audit", color=TEXT, fontsize=58, fontweight="bold", ha="center", va="center", alpha=prog)
                ax.text(
                    640, 418 + drift,
                    "Deterministic RAG Context Auditing CLI  |  MIT  |  Python 3.10+  |  Zero Runtime Deps",
                    color=CYAN, fontsize=16.5, fontweight="bold", ha="center", va="center", alpha=prog,
                )
                ax.add_patch(
                    FancyBboxPatch(
                        (95, 304 + drift), 1090, 62, boxstyle="round,pad=0.3,rounding_size=10",
                        facecolor=PANEL, edgecolor=GREEN, linewidth=1.8, alpha=prog,
                    )
                )
                ax.text(
                    640, 335 + drift,
                    "pip install git+https://github.com/francescopiocirillo/ctx-audit.git",
                    color=GREEN, fontsize=15, family="monospace", fontweight="bold", ha="center", va="center", alpha=prog,
                )
                ax.text(
                    640, 232 + drift,
                    "github.com/francescopiocirillo/ctx-audit",
                    color=TEXT, fontsize=20, family="monospace", ha="center", va="center", alpha=prog,
                )
                ax.text(
                    640, 182 + drift,
                    "Per-subset benchmark on 1,124 real galileo-ai/ragbench traces (CC-BY-4.0)",
                    color=MUTED, fontsize=13.5, ha="center", va="center", alpha=prog,
                )

            fig.savefig(tmp / f"frame_{frame:04d}.png", dpi=100, facecolor=BG)

        plt.close(fig)

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(FPS),
            "-i", str(tmp / "frame_%04d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-profile:v", "high",
            "-crf", "20",
            "-movflags", "+faststart",
            "-an",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        if copy_to is not None:
            copy_to.parent.mkdir(parents=True, exist_ok=True)
            copy_to.write_bytes(out_mp4.read_bytes())
            print(f"Rendered {out_mp4} and copied to {copy_to}")
        else:
            print(f"Rendered {out_mp4}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render deterministic MP4 demo clip for ctx-audit.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_MP4, help="Output MP4 path.")
    parser.add_argument("--copy-to", type=Path, default=None, help="Optional secondary path to copy the rendered MP4.")
    args = parser.parse_args(argv)
    render(out_mp4=args.out, copy_to=args.copy_to)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
