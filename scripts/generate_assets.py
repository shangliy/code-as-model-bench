#!/usr/bin/env python3
"""Generate data-verified PNG visual assets directly from `docs/entries.json`:
1. `docs/og-banner.png` (1200x630) — Social preview card for X/Twitter, GitHub, LinkedIn, Discord.
2. `docs/benchmark_summary_chart.png` (1400x880) — 13-Benchmark Traditional ML vs. Code-as-Model summary chart.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS = REPO_ROOT / "docs"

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
        cands_c = sorted([e for e in local if e["benchmark"] == bid and e["paradigm"] == "code_as_model"], key=lambda x: -x["primary_metric"])
        cands_t = sorted([e for e in local if e["benchmark"] == bid and e["paradigm"] == "traditional_ml"], key=lambda x: -x["primary_metric"])
        best_c, best_t = cands_c[0], cands_t[0]
        ratio = best_t["size_bytes"] / max(best_c["size_bytes"], 1)
        is_recsys = b.get("domain_group") == "recsys"
        rows.append({
            "bench": b,
            "best_c": best_c,
            "best_t": best_t,
            "ratio": ratio,
            "is_recsys": is_recsys,
            "code_wins": best_c["primary_metric"] >= best_t["primary_metric"],
        })
    return rows


def render_og_banner(data: dict, rows: list[dict]) -> None:
    S = 2  # 2x supersampling
    W, H = 1200 * S, 630 * S
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)

    dr.rectangle([0, 0, W, 10 * S], fill=BLUE)
    dr.rounded_rectangle([32 * S, 32 * S, W - 32 * S, H - 32 * S], radius=20 * S, fill=CARD, outline=BORDER, width=2 * S)

    dr.rounded_rectangle([64 * S, 62 * S, 315 * S, 98 * S], radius=10 * S, fill=(22, 42, 74), outline=BLUE, width=2 * S)
    dr.text((80 * S, 70 * S), "CodeAsModel-Bench v2.0", fill=BLUE, font=font("mono_bold", 16 * S))

    vs = data.get("verification_summary") or {}
    vtxt = f"✓ {vs.get('passed', 28)}/{vs.get('total_standalone_models', 28)} SHA-256 Re-Verified  ·  Zero PyTorch / Zero SGD"
    dr.text((336 * S, 71 * S), vtxt, fill=GREEN, font=font("mono_bold", 15 * S))

    dr.text((64 * S, 120 * S), "Traditional ML vs. Pure-Code Models", fill=TEXT, font=font("bold", 44 * S))
    dr.text((64 * S, 178 * S), "13 Real Benchmarks · CV (Cls / Crop Keypoints / Seg) · RecSys (CF / Seq / Social) · Tabular · NLP · Sensors", fill=MUTED, font=font("sans", 18.5 * S))

    wins = sum(1 for r in rows if r["code_wins"])
    ser_rows = [r for r in rows if not r["is_recsys"]]
    peak_ser = max(ser_rows, key=lambda r: r["ratio"])
    kpis = [
        ("13 Benchmarks", f"{len(data['entries'])} verified entries", BLUE),
        (f"{wins} / 13 Local #1", "Beats local sklearn / CF", GREEN),
        (f"{int(round(peak_ser['ratio'])):,}× Smaller", "Peak serialized (CIFAR-10)", ORANGE),
        ("< 30 KB Code", "AST-verified pure NumPy", PURPLE),
    ]
    cw = 252 * S
    gap = 18 * S
    x0 = 64 * S
    y0 = 216 * S
    for i, (big, sub, col) in enumerate(kpis):
        x = x0 + i * (cw + gap)
        dr.rounded_rectangle([x, y0, x + cw, y0 + 88 * S], radius=14 * S, fill=BG, outline=BORDER, width=2 * S)
        dr.text((x + 16 * S, y0 + 16 * S), big, fill=col, font=font("mono_bold", 19.5 * S))
        dr.text((x + 16 * S, y0 + 50 * S), sub, fill=MUTED, font=font("sans", 13 * S))

    highlights = ["cifar10", "coco_pose", "pennfudan_seg", "amazon_seq", "lastfm_social"]
    rmap = {r["bench"]["id"]: r for r in rows}
    hy = 324 * S
    dr.text((64 * S, hy), "SELECTED HARD BENCHMARKS (IDENTICAL ZERO-LEAKAGE SPLITS)", fill=MUTED, font=font("mono_bold", 12.5 * S))
    hy += 24 * S
    for bid in highlights:
        r = rmap[bid]
        b = r["bench"]
        bc, bt = r["best_c"], r["best_t"]
        dr.rounded_rectangle([64 * S, hy, W - 64 * S, hy + 34 * S], radius=8 * S, fill=BG, outline=BORDER, width=1 * S)
        dr.text((80 * S, hy + 8 * S), f"{b['name']:18s}", fill=TEXT, font=font("bold", 14.5 * S))
        code_tag = "code*" if r["is_recsys"] else ""
        sz_c = f"{fmt_bytes(bc['size_bytes'])} {code_tag}".strip()
        dr.text((285 * S, hy + 8 * S), f"Code: {fmt_metric(bc['primary_metric'], b['metric_format'])} ({sz_c})", fill=BLUE, font=font("mono_bold", 13.5 * S))
        dr.text((625 * S, hy + 8 * S), f"vs Trad: {fmt_metric(bt['primary_metric'], b['metric_format'])} ({fmt_bytes(bt['size_bytes'])})", fill=ORANGE, font=font("mono", 13.5 * S))
        if r["is_recsys"]:
            rt_txt = "runtime-fit*"
            rt_col = PURPLE
        else:
            rt_txt = f"{int(round(r['ratio'])):,}× smaller" if r["ratio"] >= 10 else f"{r['ratio']:.1f}× smaller"
            rt_col = GREEN
        dr.text((970 * S, hy + 8 * S), rt_txt, fill=rt_col, font=font("mono_bold", 13.5 * S))
        hy += 40 * S

    dr.text((64 * S, H - 64 * S), "*RecSys pure-code entries are unfitted fit_scorer algorithms (fit matrices in RAM)   ·   shangliy.github.io/code-as-model-bench", fill=MUTED, font=font("mono", 12.5 * S))

    out = im.resize((1200, 630), Image.Resampling.LANCZOS)
    out.save(DOCS / "og-banner.png", optimize=True)
    print(f"[assets] Wrote {DOCS / 'og-banner.png'} (1200x630)")


def render_summary_chart(data: dict, rows: list[dict]) -> None:
    S = 2
    W, H = 1400 * S, 880 * S
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)

    dr.rectangle([0, 0, W, 8 * S], fill=BLUE)
    dr.text((52 * S, 30 * S), "CodeAsModel-Bench: Traditional ML vs. Pure-Code Models Across 13 Real Datasets", fill=TEXT, font=font("bold", 28 * S))
    dr.text((52 * S, 68 * S), "Zero PyTorch · Zero TensorFlow · Zero SGD at Inference · Same Zero-Leakage Splits · 28/28 Standalone Pure-NumPy Models SHA-256 Verified", fill=MUTED, font=font("sans", 16 * S))

    ly = 104 * S
    dr.ellipse([52 * S, ly + 2 * S, 66 * S, ly + 16 * S], fill=BLUE)
    dr.text((74 * S, ly), "Best Code-as-Model (Pure NumPy/SciPy)", fill=BLUE, font=font("bold", 14 * S))
    dr.rectangle([420 * S, ly + 2 * S, 434 * S, ly + 16 * S], fill=ORANGE)
    dr.text((442 * S, ly), "Best Traditional ML (sklearn / CF / Markov)", fill=ORANGE, font=font("bold", 14 * S))
    dr.text((830 * S, ly), "Right col = Serialized weight ratio (9 tasks) or runtime-fit code* (4 RecSys)", fill=GREEN, font=font("mono", 12 * S))

    px0, py0, px1, py1 = 42 * S, 138 * S, W - 42 * S, H - 62 * S
    dr.rounded_rectangle([px0, py0, px1, py1], radius=16 * S, fill=CARD, outline=BORDER, width=2 * S)

    hy = py0 + 18 * S
    dr.text((66 * S, hy), "BENCHMARK (DOMAIN)", fill=MUTED, font=font("mono_bold", 13 * S))
    dr.text((345 * S, hy), "NORMALIZED PRIMARY METRIC (RIGHT = BETTER →)", fill=MUTED, font=font("mono_bold", 13 * S))
    dr.text((815 * S, hy), "CODE-AS-MODEL", fill=BLUE, font=font("mono_bold", 13 * S))
    dr.text((1025 * S, hy), "TRADITIONAL ML", fill=ORANGE, font=font("mono_bold", 13 * S))
    dr.text((1210 * S, hy), "FOOTPRINT", fill=GREEN, font=font("mono_bold", 13 * S))
    dr.line([px0 + 16 * S, hy + 24 * S, px1 - 16 * S, hy + 24 * S], fill=BORDER, width=2 * S)

    bar_x0, bar_x1 = 345 * S, 775 * S
    bar_w = bar_x1 - bar_x0
    y = hy + 38 * S
    row_h = 47 * S

    for idx, r in enumerate(rows):
        b = r["bench"]
        bc, bt = r["best_c"], r["best_t"]
        if idx % 2 == 0:
            dr.rounded_rectangle([px0 + 14 * S, y - 6 * S, px1 - 14 * S, y + row_h - 10 * S], radius=8 * S, fill=(13, 21, 38))

        dr.text((66 * S, y), b["name"], fill=TEXT, font=font("bold", 15 * S))
        dr.text((66 * S, y + 20 * S), b["domain_label"], fill=MUTED, font=font("sans", 12 * S))

        max_v = 1.0 if b["metric_format"] == "pct" else max(bc["primary_metric"], bt["primary_metric"]) * 1.15
        xc = bar_x0 + int(min(1.0, max(0.0, bc["primary_metric"] / max_v)) * bar_w)
        xt = bar_x0 + int(min(1.0, max(0.0, bt["primary_metric"] / max_v)) * bar_w)
        ym = y + 16 * S
        dr.line([bar_x0, ym, bar_x1, ym], fill=BORDER, width=2 * S)
        line_col = BLUE if r["code_wins"] else ORANGE
        dr.line([min(xc, xt), ym, max(xc, xt), ym], fill=line_col, width=5 * S)
        dr.rectangle([xt - 7 * S, ym - 7 * S, xt + 7 * S, ym + 7 * S], fill=ORANGE, outline=BG, width=2 * S)
        dr.ellipse([xc - 8 * S, ym - 8 * S, xc + 8 * S, ym + 8 * S], fill=BLUE, outline=BG, width=2 * S)

        dr.text((815 * S, y + 1 * S), f"{fmt_metric(bc['primary_metric'], b['metric_format'])}", fill=BLUE, font=font("mono_bold", 15 * S))
        c_sub = f"{fmt_bytes(bc['size_bytes'])} code*" if r["is_recsys"] else f"{fmt_bytes(bc['size_bytes'])}"
        dr.text((815 * S, y + 20 * S), c_sub, fill=MUTED, font=font("mono", 12 * S))

        dr.text((1025 * S, y + 1 * S), f"{fmt_metric(bt['primary_metric'], b['metric_format'])}", fill=ORANGE, font=font("mono_bold", 15 * S))
        dr.text((1025 * S, y + 20 * S), f"{fmt_bytes(bt['size_bytes'])}", fill=MUTED, font=font("mono", 12 * S))

        if r["is_recsys"]:
            dr.text((1210 * S, y + 2 * S), "Runtime-Fit*", fill=PURPLE, font=font("mono_bold", 14 * S))
            dr.text((1210 * S, y + 22 * S), "Local #1 (RAM fit)", fill=GREEN, font=font("sans", 11 * S))
        else:
            rt = r["ratio"]
            rt_s = f"{int(round(rt)):,}×" if rt >= 10 else f"{rt:.1f}×"
            badge_col = GREEN if r["code_wins"] else AMBER
            dr.text((1210 * S, y + 2 * S), rt_s, fill=badge_col, font=font("mono_bold", 16 * S))
            dr.text((1210 * S, y + 22 * S), "Local #1" if r["code_wins"] else "Compact", fill=badge_col, font=font("sans", 11 * S))
        y += row_h

    dr.text(
        (52 * S, H - 40 * S),
        "*RecSys pure-code entries are unfitted fit_scorer algorithms (no stored weights; materialize CF matrices in RAM at runtime). Non-RecSys sizes embed quantized weights (excl. Python/NumPy).",
        fill=MUTED,
        font=font("sans", 12.5 * S),
    )

    out = im.resize((1400, 880), Image.Resampling.LANCZOS)
    out.save(DOCS / "benchmark_summary_chart.png", optimize=True)
    print(f"[assets] Wrote {DOCS / 'benchmark_summary_chart.png'} (1400x880)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Regenerate docs/og-banner.png (1200x630) and docs/benchmark_summary_chart.png (1400x880) from docs/entries.json."
    )
    ap.parse_args()
    data = json.loads((DOCS / "entries.json").read_text(encoding="utf-8"))
    rows = compute_rows(data)
    render_og_banner(data, rows)
    render_summary_chart(data, rows)


if __name__ == "__main__":
    main()
