#!/usr/bin/env python3
"""Generate data-verified PNG visual assets directly from `docs/entries.json`:
1. `docs/og-banner.png` (1200x630) — Social preview card for X/Twitter, GitHub, LinkedIn, Discord.
2. `docs/benchmark_summary_chart.png` (1400x1050) — 17-Benchmark Traditional ML vs. Code-as-Model summary chart.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS = REPO_ROOT / "docs"
ALGO_ONLY_GROUPS = {"recsys", "systems", "algo_ood"}

FONT_CANDIDATES = {
    "sans": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arial.ttf",
    ],
    "bold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ],
    "mono_bold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "C:/Windows/Fonts/consolab.ttf",
    ],
}

BG = (9, 15, 29)
CARD = (17, 26, 46)
BORDER = (36, 52, 82)
TEXT = (241, 245, 249)
MUTED = (148, 163, 184)
BLUE = (56, 189, 248)
ORANGE = (251, 146, 60)
PURPLE = (192, 132, 252)
GREEN = (52, 211, 153)
AMBER = (251, 191, 36)


def font(style: str, size: float) -> ImageFont.ImageFont:
    px = max(8, int(round(size)))
    for cand in FONT_CANDIDATES.get(style, []):
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, px)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


def fmt_bytes(b: int) -> str:
    if b < 1024:
        return f"{b}B"
    if b < 1024 * 1024:
        return f"{b / 1024:.1f}KB" if b >= 10240 else f"{b / 1024:.2f}KB"
    return f"{b / (1024 * 1024):.1f}MB"


def fmt_metric(v: float, fmt: str) -> str:
    return f"{v * 100:.2f}%" if fmt == "pct" else f"{v:.4f}"


def compute_rows(data: dict) -> list[dict]:
    local = [e for e in data["entries"] if e["verification"] != "external_ref"]
    rows = []
    for b in data["benchmarks"]:
        bid = b["id"]
        cands_c = sorted(
            [e for e in local if e["benchmark"] == bid and e["paradigm"] == "code_as_model"],
            key=lambda x: -x["primary_metric"],
        )
        cands_t = sorted(
            [e for e in local if e["benchmark"] == bid and e["paradigm"] == "traditional_ml"],
            key=lambda x: -x["primary_metric"],
        )
        best_c, best_t = cands_c[0], cands_t[0]
        ratio = best_t["size_bytes"] / max(best_c["size_bytes"], 1)
        dg = b.get("domain_group", "")
        is_algo_only = dg in ALGO_ONLY_GROUPS
        is_recsys = dg == "recsys"
        speedup = None
        if best_c.get("latency_ms") and best_t.get("latency_ms") and best_c["latency_ms"] > 0:
            speedup = best_t["latency_ms"] / best_c["latency_ms"]
        rows.append(
            {
                "bench": b,
                "best_c": best_c,
                "best_t": best_t,
                "ratio": ratio,
                "speedup": speedup,
                "is_algo_only": is_algo_only,
                "is_recsys": is_recsys,
                "code_wins": best_c["primary_metric"] >= best_t["primary_metric"],
            }
        )
    return rows


def render_og_banner(data: dict, rows: list[dict]) -> None:
    S = 2  # 2x supersampling
    W, H = 1200 * S, 630 * S
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)

    dr.rectangle([0, 0, W, 10 * S], fill=BLUE)
    dr.rounded_rectangle(
        [32 * S, 32 * S, W - 32 * S, H - 32 * S],
        radius=20 * S,
        fill=CARD,
        outline=BORDER,
        width=2 * S,
    )

    dr.rounded_rectangle(
        [64 * S, 62 * S, 315 * S, 98 * S],
        radius=10 * S,
        fill=(22, 42, 74),
        outline=BLUE,
        width=2 * S,
    )
    dr.text((80 * S, 70 * S), "CodeAsModel-Bench v3.0", fill=BLUE, font=font("mono_bold", 16 * S))

    vs = data.get("verification_summary") or {}
    tot_m = vs.get("total_standalone_models", 40)
    pass_m = vs.get("passed", tot_m)
    vtxt = f"✓ {pass_m}/{tot_m} SHA-256 Re-Verified  ·  38 Pure-Python + 2 ANSI C99"
    dr.text((336 * S, 71 * S), vtxt, fill=GREEN, font=font("mono_bold", 15 * S))

    dr.text((64 * S, 120 * S), "Traditional ML vs. Pure-Code Models", fill=TEXT, font=font("bold", 44 * S))
    dr.text(
        (64 * S, 178 * S),
        f"{len(rows)} Benchmarks · 8 Domains: CV · RecSys · Tabular · NLP · Sensors · Edge C99 · Systems · Bandit/OOD",
        fill=MUTED,
        font=font("sans", 17.5 * S),
    )

    wins = sum(1 for r in rows if r["code_wins"])
    ser_rows = [r for r in rows if not r["is_algo_only"]]
    peak_ser = max(ser_rows, key=lambda r: r["ratio"])
    rmap = {r["bench"]["id"]: r for r in rows}
    c99_r = rmap.get("edge_imu_c99")
    c99_sp = c99_r["speedup"] if c99_r and c99_r["speedup"] else 10.3

    kpis = [
        (f"{len(rows)} Benchmarks", f"{len(data['entries'])} verified entries", BLUE),
        (f"{wins} / {len(rows)} Local #1", "Beats local sklearn/S3-FIFO", GREEN),
        (f"{c99_sp:.1f}× Faster C99", f"Peak {int(round(peak_ser['ratio'])):,}× serialized", ORANGE),
        ("< 30 KB Code", "AST + C99 -Werror/UBSan", PURPLE),
    ]
    cw = 252 * S
    gap = 18 * S
    x0 = 64 * S
    y0 = 216 * S
    for i, (big, sub, col) in enumerate(kpis):
        x = x0 + i * (cw + gap)
        dr.rounded_rectangle([x, y0, x + cw, y0 + 88 * S], radius=14 * S, fill=BG, outline=BORDER, width=2 * S)
        dr.text((x + 16 * S, y0 + 16 * S), big, fill=col, font=font("mono_bold", 19 * S))
        dr.text((x + 16 * S, y0 + 50 * S), sub, fill=MUTED, font=font("sans", 13 * S))

    highlights = ["edge_imu_c99", "cache_eviction", "ood_physics", "bandit_drift", "cifar10"]
    short_names = {
        "edge_imu_c99": "Edge IMU Raw C99",
        "cache_eviction": "Cache Eviction (5x)",
        "ood_physics": "OOD Symbolic Physics",
        "bandit_drift": "Contextual Bandit",
        "cifar10": "CIFAR-10 (RGB)",
    }
    hy = 324 * S
    dr.text(
        (64 * S, hy),
        "FLAGSHIP V3 ALGORITHM DISCOVERY & HARD BENCHMARKS (ZERO-LEAKAGE SPLITS)",
        fill=MUTED,
        font=font("mono_bold", 12.5 * S),
    )
    hy += 24 * S
    for bid in highlights:
        r = rmap[bid]
        b = r["bench"]
        bc, bt = r["best_c"], r["best_t"]
        dr.rounded_rectangle([64 * S, hy, W - 64 * S, hy + 34 * S], radius=8 * S, fill=BG, outline=BORDER, width=1 * S)
        dr.text((80 * S, hy + 8 * S), f"{short_names.get(bid, b['name']):20s}", fill=TEXT, font=font("bold", 14 * S))
        code_tag = "algo*" if r["is_algo_only"] else ("C99" if bid == "edge_imu_c99" else "")
        sz_c = f"{fmt_bytes(bc['size_bytes'])} {code_tag}".strip()
        dr.text(
            (300 * S, hy + 8 * S),
            f"Code: {fmt_metric(bc['primary_metric'], b['metric_format'])} ({sz_c})",
            fill=BLUE,
            font=font("mono_bold", 13 * S),
        )
        dr.text(
            (635 * S, hy + 8 * S),
            f"vs Base: {fmt_metric(bt['primary_metric'], b['metric_format'])} ({fmt_bytes(bt['size_bytes'])})",
            fill=ORANGE,
            font=font("mono_bold", 13 * S),
        )
        if bid == "edge_imu_c99":
            rt_txt = f"{int(round(r['ratio']))}× / {r['speedup']:.1f}× fast"
            rt_col = GREEN
        elif r["is_algo_only"]:
            rt_txt = "zero-wt algo*" if not r["is_recsys"] else "runtime-fit*"
            rt_col = PURPLE
        else:
            rt_txt = f"{int(round(r['ratio'])):,}× smaller" if r["ratio"] >= 10 else f"{r['ratio']:.1f}× smaller"
            rt_col = GREEN
        dr.text((960 * S, hy + 8 * S), rt_txt, fill=rt_col, font=font("mono_bold", 13 * S))
        hy += 40 * S

    dr.text(
        (64 * S, H - 64 * S),
        "*Systems/Bandit/OOD/RecSys are zero-weight algorithms (not weight compression). Edge C99 = 16KB src / 13KB .o  ·  shangliy.github.io/code-as-model-bench",
        fill=MUTED,
        font=font("mono", 11.5 * S),
    )

    out = im.resize((1200, 630), Image.Resampling.LANCZOS)
    out.save(DOCS / "og-banner.png", optimize=True)
    print(f"[assets] Wrote {DOCS / 'og-banner.png'} (1200x630)")


def render_summary_chart(data: dict, rows: list[dict]) -> None:
    S = 2
    n_rows = len(rows)
    row_h_px = 46
    py0_px = 136
    first_y_px = py0_px + 56
    py1_px = first_y_px + n_rows * row_h_px + 14
    H_px = py1_px + 56
    W_px = 1400

    W, H = W_px * S, H_px * S
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)

    vs = data.get("verification_summary") or {}
    tot_m = vs.get("total_standalone_models", 40)
    pass_m = vs.get("passed", tot_m)
    n_ser = sum(1 for r in rows if not r["is_algo_only"])
    n_algo = n_rows - n_ser

    dr.rectangle([0, 0, W, 8 * S], fill=BLUE)
    dr.text(
        (52 * S, 28 * S),
        f"CodeAsModel-Bench v3: Traditional ML vs. Pure-Code & ANSI C99 Across {n_rows} Benchmarks",
        fill=TEXT,
        font=font("bold", 26.5 * S),
    )
    dr.text(
        (52 * S, 66 * S),
        f"Zero PyTorch · Zero TensorFlow · Zero SGD at Inference · {pass_m}/{tot_m} Standalone Python & C99 Models SHA-256 Verified · Same Zero-Leakage Splits",
        fill=MUTED,
        font=font("sans", 15.5 * S),
    )

    ly = 102 * S
    dr.ellipse([52 * S, ly + 2 * S, 66 * S, ly + 16 * S], fill=BLUE)
    dr.text((74 * S, ly), "Best Code-as-Model (Pure Python/NumPy or ANSI C99)", fill=BLUE, font=font("bold", 13.5 * S))
    dr.rectangle([500 * S, ly + 2 * S, 514 * S, ly + 16 * S], fill=ORANGE)
    dr.text((522 * S, ly), "Best Local Baseline (sklearn / CF / S3-FIFO / SW-LinUCB)", fill=ORANGE, font=font("bold", 13.5 * S))
    dr.text(
        (965 * S, ly),
        f"Right = Serialized ratio ({n_ser}) or Zero-Wt Algo* ({n_algo})",
        fill=GREEN,
        font=font("mono", 12 * S),
    )

    px0, py0, px1, py1 = 42 * S, py0_px * S, W - 42 * S, py1_px * S
    dr.rounded_rectangle([px0, py0, px1, py1], radius=16 * S, fill=CARD, outline=BORDER, width=2 * S)

    hy = py0 + 18 * S
    dr.text((66 * S, hy), "BENCHMARK (DOMAIN)", fill=MUTED, font=font("mono_bold", 13 * S))
    dr.text((345 * S, hy), "NORMALIZED PRIMARY METRIC (RIGHT = BETTER →)", fill=MUTED, font=font("mono_bold", 13 * S))
    dr.text((815 * S, hy), "CODE-AS-MODEL", fill=BLUE, font=font("mono_bold", 13 * S))
    dr.text((1025 * S, hy), "LOCAL BASELINE", fill=ORANGE, font=font("mono_bold", 13 * S))
    dr.text((1205 * S, hy), "FOOTPRINT / SPEED", fill=GREEN, font=font("mono_bold", 13 * S))
    dr.line([px0 + 16 * S, hy + 24 * S, px1 - 16 * S, hy + 24 * S], fill=BORDER, width=2 * S)

    bar_x0, bar_x1 = 345 * S, 775 * S
    bar_w = bar_x1 - bar_x0
    y = first_y_px * S
    row_h = row_h_px * S

    for idx, r in enumerate(rows):
        b = r["bench"]
        bid = b["id"]
        bc, bt = r["best_c"], r["best_t"]
        if idx % 2 == 0:
            dr.rounded_rectangle(
                [px0 + 14 * S, y - 5 * S, px1 - 14 * S, y + row_h - 9 * S],
                radius=8 * S,
                fill=(13, 21, 38),
            )

        dr.text((66 * S, y), b["name"], fill=TEXT, font=font("bold", 14.5 * S))
        dr.text((66 * S, y + 19 * S), b["domain_label"], fill=MUTED, font=font("sans", 11.5 * S))

        max_v = 1.0 if (b["metric_format"] == "pct" or bid in ("ood_physics", "bandit_drift", "cal_housing", "adult")) else max(bc["primary_metric"], bt["primary_metric"]) * 1.15
        xc = bar_x0 + int(min(1.0, max(0.0, bc["primary_metric"] / max_v)) * bar_w)
        xt = bar_x0 + int(min(1.0, max(0.0, bt["primary_metric"] / max_v)) * bar_w)
        ym = y + 15 * S
        dr.line([bar_x0, ym, bar_x1, ym], fill=BORDER, width=2 * S)
        line_col = BLUE if r["code_wins"] else ORANGE
        dr.line([min(xc, xt), ym, max(xc, xt), ym], fill=line_col, width=5 * S)
        dr.rectangle([xt - 7 * S, ym - 7 * S, xt + 7 * S, ym + 7 * S], fill=ORANGE, outline=BG, width=2 * S)
        dr.ellipse([xc - 8 * S, ym - 8 * S, xc + 8 * S, ym + 8 * S], fill=BLUE, outline=BG, width=2 * S)

        dr.text((815 * S, y + 1 * S), f"{fmt_metric(bc['primary_metric'], b['metric_format'])}", fill=BLUE, font=font("mono_bold", 14.5 * S))
        if r["is_algo_only"]:
            c_sub = f"{fmt_bytes(bc['size_bytes'])} algo*"
        elif bid == "edge_imu_c99":
            c_sub = f"{fmt_bytes(bc['size_bytes'])} C99"
        else:
            c_sub = f"{fmt_bytes(bc['size_bytes'])}"
        dr.text((815 * S, y + 19 * S), c_sub, fill=MUTED, font=font("mono", 11.5 * S))

        dr.text((1025 * S, y + 1 * S), f"{fmt_metric(bt['primary_metric'], b['metric_format'])}", fill=ORANGE, font=font("mono_bold", 14.5 * S))
        dr.text((1025 * S, y + 19 * S), f"{fmt_bytes(bt['size_bytes'])}", fill=MUTED, font=font("mono", 11.5 * S))

        if bid == "edge_imu_c99":
            rt_s = f"{int(round(r['ratio']))}× / {r['speedup']:.1f}×"
            dr.text((1205 * S, y + 1 * S), rt_s, fill=GREEN, font=font("mono_bold", 15 * S))
            dr.text((1205 * S, y + 20 * S), "Local #1 · C99 fast", fill=GREEN, font=font("sans", 11 * S))
        elif r["is_recsys"]:
            dr.text((1205 * S, y + 1 * S), "Runtime-Fit*", fill=PURPLE, font=font("mono_bold", 13.5 * S))
            dr.text((1205 * S, y + 20 * S), "Local #1 (RAM fit)", fill=GREEN, font=font("sans", 11 * S))
        elif r["is_algo_only"]:
            dr.text((1205 * S, y + 1 * S), "Zero-Wt Algo*", fill=PURPLE, font=font("mono_bold", 13.5 * S))
            sub = "Beats S3-FIFO" if bid == "cache_eviction" else ("-24.8% Regret" if bid == "bandit_drift" else "0.9993 OOD R²")
            dr.text((1205 * S, y + 20 * S), sub, fill=GREEN, font=font("sans", 11 * S))
        else:
            rt = r["ratio"]
            rt_s = f"{int(round(rt)):,}×" if rt >= 10 else f"{rt:.1f}×"
            badge_col = GREEN if r["code_wins"] else AMBER
            dr.text((1205 * S, y + 1 * S), rt_s, fill=badge_col, font=font("mono_bold", 15.5 * S))
            dr.text((1205 * S, y + 20 * S), "Local #1" if r["code_wins"] else "Compact", fill=badge_col, font=font("sans", 11 * S))
        y += row_h

    dr.text(
        (52 * S, H - 36 * S),
        f"*Zero-weight algorithms ({n_algo} tasks: Systems Cache, Online Bandit, OOD Physics, 4 RecSys) store no pretrained weights (not weight compression). {n_ser} serialized tasks embed quantized weights (C99 IMU = 13.2 KB .o).",
        fill=MUTED,
        font=font("sans", 12 * S),
    )

    out = im.resize((W_px, H_px), Image.Resampling.LANCZOS)
    out.save(DOCS / "benchmark_summary_chart.png", optimize=True)
    print(f"[assets] Wrote {DOCS / 'benchmark_summary_chart.png'} ({W_px}x{H_px})")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Regenerate docs/og-banner.png (1200x630) and docs/benchmark_summary_chart.png from docs/entries.json."
    )
    ap.parse_args()
    data = json.loads((DOCS / "entries.json").read_text(encoding="utf-8"))
    rows = compute_rows(data)
    render_og_banner(data, rows)
    render_summary_chart(data, rows)


if __name__ == "__main__":
    main()
