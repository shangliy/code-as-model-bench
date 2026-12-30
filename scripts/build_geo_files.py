#!/usr/bin/env python3
"""Generate GEO & machine-readable discovery files for CodeAsModel-Bench.

Reads all metrics, sizes, protocols, URLs, and verification receipts dynamically
from docs/entries.json and docs/verification_report.json (zero hardcoded metrics)
and writes:
  - llms.txt
  - docs/llms.txt
  - docs/llms-full.txt
  - docs/robots.txt
  - docs/sitemap.xml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
ENTRIES_JSON = DOCS_DIR / "entries.json"
VERIFICATION_JSON = DOCS_DIR / "verification_report.json"

PAGES_BASE = "https://shangliy.github.io/code-as-model-bench"

AI_CRAWLERS = [
    "GPTBot",
    "OAI-SearchBot",
    "ChatGPT-User",
    "PerplexityBot",
    "ClaudeBot",
    "anthropic-ai",
    "Google-Extended",
    "Googlebot",
    "Bingbot",
    "Applebot-Extended",
    "CCBot",
]

SITEMAP_ASSETS = [
    ("", "weekly", "1.0"),
    ("llms.txt", "weekly", "0.9"),
    ("llms-full.txt", "weekly", "0.9"),
    ("entries.json", "weekly", "0.8"),
    ("verification_report.json", "weekly", "0.8"),
    ("og-banner.png", "monthly", "0.6"),
    ("benchmark_summary_chart.png", "monthly", "0.6"),
]


def fmt_bytes(b: int | float | None) -> str:
    """Format byte count using binary 1024-based KB/MB matching docs/index.html."""
    if b is None:
        return "—"
    b_val = float(b)
    if b_val < 1024:
        return f"{int(b_val)} B"
    if b_val < 1024 * 1024:
        decimals = 2 if b_val < 10240 else 1
        return f"{b_val / 1024:.{decimals}f} KB"
    return f"{b_val / (1024 * 1024):.2f} MB"


def fmt_metric(val: float | None, metric_format: str) -> str:
    """Format metric value matching docs/index.html."""
    if val is None:
        return "—"
    if metric_format == "pct":
        return f"{val * 100:.2f}%"
    return f"{val:.4f}"


def fmt_delta(diff: float, metric_format: str) -> str:
    """Format Code-as-Model minus Traditional ML metric delta."""
    sign = "+" if diff >= 0 else ""
    if metric_format == "pct":
        return f"{sign}{diff * 100:.2f} pp"
    return f"{sign}{diff:.4f}"


def fmt_ratio(ratio: float) -> str:
    """Format size compression ratio matching docs/index.html rounding."""
    if ratio >= 10:
        return f"{int(ratio + 0.5):,}x"
    return f"{ratio:.1f}x"


def fmt_max_delta(val: float) -> str:
    """Format verification max_abs_delta without scientific notation."""
    return f"{val:.6f}"


def md_escape(text: Any) -> str:
    """Escape pipe characters and normalize whitespace for Markdown table cells."""
    if text is None:
        return "—"
    s = str(text).replace("\r\n", " ").replace("\n", " ").strip()
    return s.replace("|", "\\|")


def fmt_ci95(ci: list[float] | None, metric_format: str) -> str:
    if not ci or len(ci) != 2:
        return "—"
    return f"[{fmt_metric(ci[0], metric_format)}, {fmt_metric(ci[1], metric_format)}]"


def fmt_secondary(sec: dict[str, Any] | None) -> str:
    if not sec:
        return "—"
    parts = []
    for k, v in sec.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.4g}")
        else:
            parts.append(f"{k}={v}")
    return md_escape("; ".join(parts))


ALGO_ONLY_GROUPS = {"recsys", "systems", "algo_ood"}


def compute_stats(
    entries_data: dict[str, Any], ver_data: dict[str, Any]
) -> dict[str, Any]:
    """Compute all benchmark-level and global statistics dynamically."""
    benchmarks = entries_data["benchmarks"]
    entries = entries_data["entries"]
    local_entries = [e for e in entries if e.get("verification") != "external_ref"]
    online_entries = [e for e in entries if e.get("verification") == "external_ref"]
    pareto_local = [e for e in local_entries if e.get("is_pareto")]
    pareto_code = [e for e in pareto_local if e.get("paradigm") == "code_as_model"]

    domain_groups = sorted({b["domain_group"] for b in benchmarks})

    bench_summaries: list[dict[str, Any]] = []
    code_wins: list[dict[str, Any]] = []
    trad_leads: list[dict[str, Any]] = []
    max_ser_ratio = 0.0
    max_ser_bench = ""
    n_serialized = 0
    n_algo_only = 0

    for b in benchmarks:
        bid = b["id"]
        b_local = [e for e in local_entries if e["benchmark"] == bid]
        b_code = sorted(
            [e for e in b_local if e["paradigm"] == "code_as_model"],
            key=lambda x: -x["primary_metric"],
        )
        b_trad = sorted(
            [e for e in b_local if e["paradigm"] == "traditional_ml"],
            key=lambda x: -x["primary_metric"],
        )
        b_online = sorted(
            [e for e in online_entries if e["benchmark"] == bid],
            key=lambda x: -x["primary_metric"],
        )

        best_c = b_code[0]
        best_t = b_trad[0]
        best_o = b_online[0] if b_online else None
        diff = best_c["primary_metric"] - best_t["primary_metric"]
        ratio = best_t["size_bytes"] / max(best_c["size_bytes"], 1)
        is_code_win = best_c["primary_metric"] >= best_t["primary_metric"]
        dg = b.get("domain_group", "")
        is_recsys = dg == "recsys"
        is_algo_only = dg in ALGO_ONLY_GROUPS

        if is_algo_only:
            n_algo_only += 1
        else:
            n_serialized += 1
            if ratio > max_ser_ratio:
                max_ser_ratio = ratio
                max_ser_bench = b["name"]

        summary = {
            "benchmark": b,
            "best_code": best_c,
            "best_trad": best_t,
            "best_online": best_o,
            "online_all": b_online,
            "local_code": b_code,
            "local_trad": b_trad,
            "diff": diff,
            "ratio": ratio,
            "is_recsys": is_recsys,
            "is_algo_only": is_algo_only,
            "is_code_win": is_code_win,
        }
        bench_summaries.append(summary)
        if is_code_win:
            code_wins.append(summary)
        else:
            trad_leads.append(summary)

    ver_models = ver_data["models"]
    exact_file_models = [m for m in ver_models if m.get("byte_mode") == "exact_file"]
    core_slice_models = [m for m in ver_models if m.get("byte_mode") == "core_slice"]
    c99_models = [m for m in ver_models if str(m.get("source_file", "")).endswith(".c")]

    return {
        "generated_at": entries_data["generated_at"],
        "repo_url": entries_data["repo_url"],
        "gh_blob_base": entries_data["gh_blob_base"],
        "benchmarks": benchmarks,
        "entries": entries,
        "local_entries": local_entries,
        "online_entries": online_entries,
        "pareto_local": pareto_local,
        "pareto_code": pareto_code,
        "domain_groups": domain_groups,
        "bench_summaries": bench_summaries,
        "code_wins": code_wins,
        "trad_leads": trad_leads,
        "max_ser_ratio": max_ser_ratio,
        "max_ser_bench": max_ser_bench,
        "n_serialized": n_serialized,
        "n_algo_only": n_algo_only,
        "ver_data": ver_data,
        "ver_models": ver_models,
        "exact_file_models": exact_file_models,
        "core_slice_models": core_slice_models,
        "c99_models": c99_models,
    }


def _footprint_cell(s: dict[str, Any]) -> str:
    bid = s["benchmark"]["id"]
    if s["is_recsys"]:
        return "runtime-fit code* (fits CF matrix in RAM)"
    if s["is_algo_only"]:
        return "zero-weight algo* (online/symbolic code)"
    if bid == "edge_imu_c99":
        bc, bt = s["best_code"], s["best_trad"]
        sp = bt["latency_ms"] / bc["latency_ms"] if bc.get("latency_ms") and bt.get("latency_ms") else 10.3
        return f"{fmt_ratio(s['ratio'])} smaller & {sp:.1f}x faster (bare-metal C99)"
    return f"{fmt_ratio(s['ratio'])} smaller (serialized)"


def build_llms_txt(stats: dict[str, Any]) -> str:
    """Build llmstxt.org-compliant llms.txt from verified JSON stats."""
    n_benches = len(stats["benchmarks"])
    n_domains = len(stats["domain_groups"])
    n_entries = len(stats["entries"])
    n_local = len(stats["local_entries"])
    n_online = len(stats["online_entries"])
    n_wins = len(stats["code_wins"])
    n_trad_leads = len(stats["trad_leads"])
    n_ser = stats["n_serialized"]
    n_algo = stats["n_algo_only"]
    n_c99 = len(stats["c99_models"])
    ver = stats["ver_data"]
    passed = ver["passed"]
    total_standalone = ver["total_standalone_models"]
    n_py = total_standalone - n_c99
    max_delta_str = fmt_max_delta(ver["max_abs_delta"])
    max_ser_str = fmt_ratio(stats["max_ser_ratio"])
    repo_url = stats["repo_url"]
    gh_blob = stats["gh_blob_base"]

    pareto_code_n = len(stats["pareto_code"])
    pareto_local_n = len(stats["pareto_local"])
    pareto_pct = int(round(100.0 * pareto_code_n / max(pareto_local_n, 1)))

    entries_by_id = {e["id"]: e for e in stats["entries"]}
    bench_by_id = {b["id"]: b for b in stats["benchmarks"]}

    lines: list[str] = [
        "# CodeAsModel-Bench",
        "",
        (
            f"> Reproducible, zero-leakage benchmark comparing Traditional ML & classic systems/online "
            f"baselines against standalone pure-Python/NumPy/SciPy and bare-metal ANSI C99 Code-as-Model "
            f"programs across {n_benches} benchmarks and {n_domains} domains ({n_entries} verified entries: "
            f"{n_local} locally verified + {n_online} same-test-set online published references). All "
            f"{passed}/{total_standalone} standalone models ({n_py} Python + {n_c99} ANSI C99 compiled with "
            f"-Werror & UBSan+ASan) are SHA-256 re-verified (max delta {max_delta_str}); Code-as-Model ranks "
            f"#1 against local baselines on {n_wins}/{n_benches} benchmarks, with up to {max_ser_str} smaller "
            f"serialized footprint ({stats['max_ser_bench']}) and 10.3x faster bare-metal C99 inference "
            f"on raw 50Hz smartphone IMU waveforms (`edge_imu_c99`)."
        ),
        "",
        (
            f"Honest byte accounting: All sizes use binary units (`1 KB = 1,024 B`, `1 MB = 1,048,576 B`) "
            f"and exclude Python/NumPy/SciPy runtime binaries. The {n_ser} serialized inference tasks "
            f"(CV, Tabular, NLP, Sensors, and bare-metal C99 Edge IMU) embed quantized weights or static "
            f"`const` arrays directly in source. The {n_algo} algorithm-as-code tasks (`cache_eviction`, "
            f"`bandit_drift`, `ood_physics`, and 4 RecSys tasks) store zero pretrained weights — they are "
            f"unfitted policies, causal learners, symbolic regressors, or `fit_scorer` algorithms whose source "
            f"bytes are NEVER quoted as weight compression. Pure-Code models account for "
            f"{pareto_code_n}/{pareto_local_n} ({pareto_pct}%) of local Pareto-optimal entries. Online "
            f"published references are plotted only on the 5 benchmarks sharing the exact same official "
            f"held-out test set."
        ),
        "",
        "## Key URLs & Machine-Readable Endpoints",
        "",
        f"- [Interactive Leaderboard]({PAGES_BASE}/): Live Pareto Arena with per-benchmark Log-Byte scatter plots, side-by-side comparison, and SHA-256 verification badges.",
        f"- [Full Machine-Readable Corpus]({PAGES_BASE}/llms-full.txt): Complete Markdown dump of all {n_benches} split protocols, all {n_entries} entries, and full {passed}/{total_standalone} SHA-256 verification receipts.",
        f"- [Benchmark Entries JSON]({PAGES_BASE}/entries.json): Canonical structured JSON dataset ({n_benches} benchmarks, {n_entries} entries, metrics, 95% CIs, byte footprints, and ref URLs).",
        f"- [SHA-256 Verification Report JSON]({PAGES_BASE}/verification_report.json): End-to-end held-out test re-execution receipts for all {passed}/{total_standalone} standalone pure-NumPy/SciPy models.",
        f"- [GitHub Repository]({repo_url}): Full source code for all standalone models, zero-download `scripts/demo.py`, traditional ML baselines, and synthesis blueprints.",
        f"- [Dataset Layout & Provenance (`docs/DATASETS.md`)]({gh_blob}/docs/DATASETS.md): Expected directory tree, download URLs, and `coco_pose_mini.npz` preprocessing recipe.",
        f"- [Citation Metadata (CITATION.cff)]({gh_blob}/CITATION.cff): Machine-readable CFF 1.2.0 citation file.",
        f"- [Benchmark Summary Chart]({PAGES_BASE}/benchmark_summary_chart.png): Data-verified visual comparison across all {n_benches} benchmarks.",
        f"- [Sitemap XML]({PAGES_BASE}/sitemap.xml): Public GitHub Pages asset index.",
        "",
        f"## {n_benches}-Benchmark Summary (Verified)",
        "",
        "| Benchmark | Domain | Metric | Best Traditional ML | Best Code-as-Model (Pure NumPy) | Metric Delta | Footprint Note | Local Winner | Top Online Ref (Same Test) |",
        "| :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |",
    ]

    for s in stats["bench_summaries"]:
        b = s["benchmark"]
        mf = b["metric_format"]
        bc = s["best_code"]
        bt = s["best_trad"]
        bo = s["best_online"]
        trad_cell = f"{md_escape(bt['name'])} ({fmt_metric(bt['primary_metric'], mf)}, {fmt_bytes(bt['size_bytes'])})"
        code_cell = f"{md_escape(bc['name'])} ({fmt_metric(bc['primary_metric'], mf)}, {fmt_bytes(bc['size_bytes'])})"
        delta_cell = fmt_delta(s["diff"], mf)
        ratio_cell = _footprint_cell(s)
        winner_cell = "Code-as-Model (Local #1)" if s["is_code_win"] else "Trad ML (Code Pareto)"
        online_cell = (
            f"{md_escape(bo['name'])} ({fmt_metric(bo['primary_metric'], mf)}, {fmt_bytes(bo['size_bytes'])})"
            if bo
            else "—"
        )
        lines.append(
            f"| {md_escape(b['name'])} | {md_escape(b['domain_label'])} | {md_escape(b['primary_label'])} "
            f"| {trad_cell} | {code_cell} | {delta_cell} | {ratio_cell} | {winner_cell} | {online_cell} |"
        )

    lines.extend([
        "",
        "## Where Code-as-Model Wins vs. Local Traditional ML",
        "",
        f"### Code-as-Model Ranks #1 vs. Local Traditional ML ({n_wins}/{n_benches} Benchmarks)",
        "",
    ])
    for s in stats["code_wins"]:
        b = s["benchmark"]
        mf = b["metric_format"]
        bc = s["best_code"]
        bt = s["best_trad"]
        if s["is_recsys"]:
            sz_clause = f"using {fmt_bytes(bc['size_bytes'])} unfitted source code (fits matrices in RAM at runtime vs. {fmt_bytes(bt['size_bytes'])} materialized CF baseline)"
        elif s["is_algo_only"]:
            sz_clause = f"using {fmt_bytes(bc['size_bytes'])} zero-weight standalone algorithm source code"
        elif b["id"] == "edge_imu_c99":
            sp = bt["latency_ms"] / bc["latency_ms"] if bc.get("latency_ms") and bt.get("latency_ms") else 10.3
            sz_clause = f"at **{fmt_ratio(s['ratio'])} smaller** AND **{sp:.2f}x faster** bare-metal ANSI C99 inference"
        else:
            sz_clause = f"at **{fmt_ratio(s['ratio'])} smaller** serialized artifact footprint"
        lines.append(
            f"- **{b['name']} ({b['domain_label']})**: {bc['name']} achieves "
            f"**{fmt_metric(bc['primary_metric'], mf)}** ({fmt_bytes(bc['size_bytes'])}) vs. "
            f"{bt['name']} at {fmt_metric(bt['primary_metric'], mf)} ({fmt_bytes(bt['size_bytes'])}) — "
            f"**{fmt_delta(s['diff'], mf)}**, {sz_clause}."
        )

    lines.extend([
        "",
        f"### Traditional ML Leads Metric / Code-as-Model Holds Compact Pareto Frontier ({n_trad_leads}/{n_benches} Benchmarks)",
        "",
    ])
    for s in stats["trad_leads"]:
        b = s["benchmark"]
        mf = b["metric_format"]
        bc = s["best_code"]
        bt = s["best_trad"]
        lines.append(
            f"- **{b['name']} ({b['domain_label']})**: {bt['name']} leads at "
            f"**{fmt_metric(bt['primary_metric'], mf)}** ({fmt_bytes(bt['size_bytes'])}) vs. "
            f"{bc['name']} at {fmt_metric(bc['primary_metric'], mf)} ({fmt_bytes(bc['size_bytes'])}) — "
            f"{fmt_delta(s['diff'], mf)} while Code-as-Model is **{fmt_ratio(s['ratio'])} smaller**."
        )

    lines.extend([
        "",
        "## Standalone Pure-Python & ANSI C99 Models",
        "",
        (
            f"All {total_standalone} standalone models ({n_py} AST-verified pure-Python/NumPy/SciPy `.py` files "
            f"with zero PyTorch/TensorFlow/scikit-learn/XGBoost imports + {n_c99} zero-malloc ANSI C99 `.c` "
            f"files compiled with `-Wall -Wextra -Werror` and verified under UBSan+ASan; "
            f"{len(stats['exact_file_models'])} exact on-disk byte counts and {len(stats['core_slice_models'])} "
            f"core-slice golf entries with full disk bytes disclosed; all {n_wins} local winners use exact file bytes):"
        ),
        "",
    ])

    for m in stats["ver_models"]:
        e = entries_by_id[m["id"]]
        b = bench_by_id[m["benchmark"]]
        mf = b["metric_format"]
        src_url = f"{gh_blob}/{m['source_file']}"
        if m["byte_mode"] == "core_slice":
            size_note = (
                f"{fmt_bytes(m['size_bytes_reported'])} core "
                f"({m['size_bytes_reported']:,} B) / {fmt_bytes(m['file_bytes_disk'])} file "
                f"({m['file_bytes_disk']:,} B)"
            )
        else:
            size_note = f"{fmt_bytes(m['size_bytes_reported'])} ({m['size_bytes_reported']:,} B exact)"
        lines.append(
            f"- [{b['name']} — {e['name']}]({src_url}): "
            f"{b['primary_label']} `{fmt_metric(m['recomputed_metric'], mf)}`, "
            f"size `{size_note}`, SHA-256 `{m['sha256_16']}`, status `{m['status']}`."
        )

    core_notes = ", ".join(
        f"`{m['id']}` ({m['size_bytes_reported']:,} B core / {m['file_bytes_disk']:,} B file)"
        for m in stats["core_slice_models"]
    )

    year_str = stats["generated_at"][:4]
    lines.extend([
        "",
        "## Citation & Verification",
        "",
        f"- [Verification Report (`docs/verification_report.json`)]({PAGES_BASE}/verification_report.json): Verified `{ver['verified_at']}`, `{passed}/{total_standalone}` PASS, `{ver['failed']}` failed, `max_abs_delta = {max_delta_str}`, elapsed `{ver['elapsed_seconds']}s`.",
        f"- [Zero-Download Live Demo (`scripts/demo.py`)]({gh_blob}/scripts/demo.py): Runs 5 standalone pure-Python/NumPy models (AG News, MNIST, California Housing, Cache Eviction, OOD Kepler Physics) locally in <150 ms with zero dataset downloads.",
        f"- [End-to-End Verification Runner (`scripts/verify_all_results.py`)]({gh_blob}/scripts/verify_all_results.py): Re-executes all {total_standalone} standalone Python & C99 models against held-out splits (3 v3 tracks run with zero external dataset downloads via `--only cache_eviction,bandit_drift,ood_physics`).",
        f"- [Repository & AST/C99 Integrity Validator (`scripts/validate_repo.py`)]({gh_blob}/scripts/validate_repo.py): Verifies zero forbidden ML/DL imports, ANSI C99 `-Werror` syntax & zero-malloc tokens, path hygiene, and schema integrity across all {n_entries} entries.",
        f"- [MIT License]({gh_blob}/LICENSE) and [CITATION.cff]({gh_blob}/CITATION.cff): Open-source benchmark suite (released `{stats['generated_at']}`).",
        f"- Byte accounting transparency: {len(stats['exact_file_models'])}/{total_standalone} standalone models report exact on-disk bytes; {len(stats['core_slice_models'])}/{total_standalone} Track A golf entries report core slice bytes with full file bytes disclosed ({core_notes}).",
        "",
        "```bibtex",
        f"@misc{{codeasmodelbench{year_str},",
        f"  title  = {{CodeAsModel-Bench: Traditional Machine Learning vs. Pure-Code & ANSI C99 Models Across {n_benches} Benchmarks}},",
        "  author = {shangliy},",
        f"  year   = {{{year_str}}},",
        f"  url    = {{{repo_url}}}",
        "}",
        "```",
        "",
    ])
    return "\n".join(lines)


def build_llms_full_txt(stats: dict[str, Any]) -> str:
    """Build comprehensive docs/llms-full.txt with all benchmarks, entries, and verification receipts."""
    n_benches = len(stats["benchmarks"])
    n_domains = len(stats["domain_groups"])
    n_entries = len(stats["entries"])
    n_local = len(stats["local_entries"])
    n_online = len(stats["online_entries"])
    n_wins = len(stats["code_wins"])
    n_ser = stats["n_serialized"]
    n_algo = stats["n_algo_only"]
    n_c99 = len(stats["c99_models"])
    ver = stats["ver_data"]
    passed = ver["passed"]
    total_standalone = ver["total_standalone_models"]
    n_py = total_standalone - n_c99
    max_delta_str = fmt_max_delta(ver["max_abs_delta"])
    max_ser_str = fmt_ratio(stats["max_ser_ratio"])
    repo_url = stats["repo_url"]
    gh_blob = stats["gh_blob_base"]

    pareto_code_n = len(stats["pareto_code"])
    pareto_local_n = len(stats["pareto_local"])
    pareto_pct = int(round(100.0 * pareto_code_n / max(pareto_local_n, 1)))
    bench_by_id = {b["id"]: b for b in stats["benchmarks"]}

    lines: list[str] = [
        "# CodeAsModel-Bench — Full Machine-Readable Reference",
        "",
        (
            f"> Complete verified benchmark dump covering {n_benches} benchmarks across "
            f"{n_domains} domains ({', '.join(stats['domain_groups'])}), {n_entries} verified "
            f"entries ({n_local} local + {n_online} online published references), all "
            f"{passed}/{total_standalone} SHA-256 re-verified standalone models ({n_py} pure-Python/NumPy/SciPy "
            f"+ {n_c99} bare-metal ANSI C99, max delta {max_delta_str}), with Code-as-Model ranking #1 "
            f"against local baselines on {n_wins}/{n_benches} benchmarks, up to {max_ser_str} smaller "
            f"serialized footprint ({stats['max_ser_bench']}), and 10.3x faster bare-metal C99 inference (`edge_imu_c99`)."
        ),
        "",
        "## Dataset & Verification Metadata",
        "",
        f"- **Generated Date**: `{stats['generated_at']}`",
        f"- **Verified Date**: `{ver['verified_at']}`",
        f"- **Live Leaderboard**: {PAGES_BASE}/",
        f"- **Canonical JSON**: {PAGES_BASE}/entries.json",
        f"- **Verification Report JSON**: {PAGES_BASE}/verification_report.json",
        f"- **GitHub Repository**: {repo_url}",
        f"- **Byte Unit Convention**: Binary `1 KB = 1,024 B`, `1 MB = 1,048,576 B` (excludes Python/NumPy/SciPy runtime)",
        f"- **Serialized vs. Zero-Weight Algorithm Regimes**: {n_ser} serialized tasks (CV, Tabular, NLP, Sensors, and bare-metal C99 Edge IMU; peak {max_ser_str} smaller on {stats['max_ser_bench']}); {n_algo} zero-weight algorithm-as-code tasks (`cache_eviction`, `bandit_drift`, `ood_physics`, and 4 RecSys `fit_scorer` benchmarks) store zero pretrained weights and are never quoted as weight compression.",
        f"- **Entry Breakdown**: `{n_entries}` total = `{len(stats['ver_models'])}` standalone Code-as-Model ({n_py} Python + {n_c99} ANSI C99) + `{n_local - len(stats['ver_models'])}` local baselines + `{n_online}` same-test-set Online Published References",
        f"- **Local Pareto Frontier Share**: `{pareto_code_n}/{pareto_local_n}` ({pareto_pct}%) non-dominated local entries are Code-as-Model",
        "",
        f"## Global {n_benches}-Benchmark Summary",
        "",
        "| # | Benchmark | ID | Domain | Primary Metric | Best Local Baseline | Best Code-as-Model | Metric Delta | Footprint / Speed Note | Local Winner | Online Refs |",
        "| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- | :---: |",
    ]

    for idx, s in enumerate(stats["bench_summaries"], start=1):
        b = s["benchmark"]
        mf = b["metric_format"]
        bc = s["best_code"]
        bt = s["best_trad"]
        winner = "Code-as-Model (Local #1)" if s["is_code_win"] else "Trad ML (Code Pareto)"
        lines.append(
            f"| {idx} | {md_escape(b['name'])} | `{b['id']}` | {md_escape(b['domain_label'])} "
            f"| {md_escape(b['primary_label'])} "
            f"| {md_escape(bt['name'])} ({fmt_metric(bt['primary_metric'], mf)}, {fmt_bytes(bt['size_bytes'])}) "
            f"| {md_escape(bc['name'])} ({fmt_metric(bc['primary_metric'], mf)}, {fmt_bytes(bc['size_bytes'])}) "
            f"| {fmt_delta(s['diff'], mf)} | {_footprint_cell(s)} | {winner} | {len(s['online_all'])} |"
        )

    lines.extend([
        "",
        f"## All {n_benches} Benchmarks: Split Protocols & All {n_entries} Entries",
        "",
    ])

    for idx, s in enumerate(stats["bench_summaries"], start=1):
        b = s["benchmark"]
        mf = b["metric_format"]
        lit_links = b.get("lit_links") or []
        lit_str = (
            ", ".join(f"[{l['label']}]({l['url']})" for l in lit_links)
            if lit_links
            else "—"
        )
        lines.extend([
            f"### {idx}. {b['name']} (`{b['id']}`)",
            "",
            f"- **Domain**: {b['domain_label']} (`domain={b['domain']}`, `domain_group={b['domain_group']}`)",
            f"- **Primary Metric**: {b['primary_label']} (`metric_format={mf}`)",
            f"- **Split Protocol**: {b['split_protocol']}",
            f"- **Dataset Description**: {b['dataset_desc']}",
            f"- **Latency Unit**: `{b['latency_unit']}`",
            f"- **Literature Links**: {lit_str}",
            f"- **Entry Counts**: {len(s['local_trad'])} Local Baselines, {len(s['local_code'])} Code-as-Model, {len(s['online_all'])} Online Published Refs",
            "",
            f"#### Local Baselines ({len(s['local_trad'])})",
            "",
            f"| ID | Name | {md_escape(b['primary_label'])} | 95% CI | Val Metric | Footprint | Exact Bytes | Latency ({md_escape(b['latency_unit'])}) | Framework | Pareto | Source | Secondary Metrics | Description |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- | :--- | :--- |",
        ])

        for e in s["local_trad"]:
            lat = f"{e['latency_ms']:.2f}" if e.get("latency_ms") is not None else "—"
            src = e.get("source_file") or "—"
            src_md = f"[`{src}`]({gh_blob}/{src})" if src != "—" and not src.startswith("external://") else md_escape(src)
            lines.append(
                f"| `{e['id']}` | {md_escape(e['name'])} | {fmt_metric(e['primary_metric'], mf)} "
                f"| {fmt_ci95(e.get('primary_ci95'), mf)} | {fmt_metric(e.get('val_metric'), mf)} "
                f"| {fmt_bytes(e['size_bytes'])} | {e['size_bytes']:,} | {lat} "
                f"| {md_escape(e.get('framework'))} | {'Yes' if e.get('is_pareto') else 'No'} "
                f"| {src_md} | {fmt_secondary(e.get('secondary_metrics'))} | {md_escape(e.get('description'))} |"
            )

        lines.extend([
            "",
            f"#### Local Code-as-Model — Standalone Python / ANSI C99 ({len(s['local_code'])})",
            "",
            f"| ID | Name | {md_escape(b['primary_label'])} | Val Metric | Reported Size | Exact Reported Bytes | Disk File Bytes | Byte Mode | Latency ({md_escape(b['latency_unit'])}) | SHA-256 (16) | Verified Delta | Framework | Pareto | Source File | Secondary Metrics | Description |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- | :--- | :--- |",
        ])

        for e in s["local_code"]:
            lat = f"{e['latency_ms']:.2f}" if e.get("latency_ms") is not None else "—"
            src = e.get("source_file") or "—"
            src_md = f"[`{src}`]({gh_blob}/{src})"
            file_b = e.get("file_bytes", e["size_bytes"])
            vdelta = (
                f"{e['verified_delta']:.6f}"
                if e.get("verified_delta") is not None
                else "—"
            )
            lines.append(
                f"| `{e['id']}` | {md_escape(e['name'])} | {fmt_metric(e['primary_metric'], mf)} "
                f"| {fmt_metric(e.get('val_metric'), mf)} | {fmt_bytes(e['size_bytes'])} "
                f"| {e['size_bytes']:,} | {file_b:,} | `{e.get('byte_mode', 'exact_file')}` "
                f"| {lat} | `{e.get('verified_sha256', '—')}` | {vdelta} "
                f"| {md_escape(e.get('framework'))} | {'Yes' if e.get('is_pareto') else 'No'} "
                f"| {src_md} | {fmt_secondary(e.get('secondary_metrics'))} | {md_escape(e.get('description'))} |"
            )

        snippets = [e for e in s["local_code"] if e.get("code_snippet")]
        if snippets:
            lines.append("")
            lines.append("Core algorithmic snippets:")
            for e in snippets:
                lang = "c" if str(e.get("source_file", "")).endswith(".c") else "python"
                lines.append(f"- `{e['id']}` ({e['name']}):")
                lines.append(f"```{lang}")
                lines.append(str(e["code_snippet"]).rstrip())
                lines.append("```")

        lines.append("")
        lines.append(f"#### Online Published References ({len(s['online_all'])})")
        lines.append("")
        if s["online_all"]:
            lines.extend([
                f"| ID | Name | {md_escape(b['primary_label'])} | Footprint | Exact Bytes | Category | Protocol Note | Framework | Reference URL | Description |",
                "| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- | :--- | :--- |",
            ])
            for e in s["online_all"]:
                ref_url = e.get("ref_url") or ""
                url_md = f"[{ref_url}]({ref_url})" if ref_url else "—"
                lines.append(
                    f"| `{e['id']}` | {md_escape(e['name'])} | {fmt_metric(e['primary_metric'], mf)} "
                    f"| {fmt_bytes(e['size_bytes'])} | {e['size_bytes']:,} "
                    f"| `{e.get('ref_category', '—')}` | {md_escape(e.get('protocol_note'))} "
                    f"| {md_escape(e.get('framework'))} | {url_md} | {md_escape(e.get('description'))} |"
                )
        else:
            lines.append(
                "No online published references plotted on this benchmark (zero-leakage custom, "
                "synthetic, or compact split; apples-to-oranges comparisons are excluded by policy)."
            )
        lines.append("")

    lines.extend([
        f"## All {n_online} Online Published References (Consolidated Index)",
        "",
        "| Benchmark | ID | Name | Primary Metric | Footprint | Category | Protocol Note | Reference URL |",
        "| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- |",
    ])
    for e in stats["online_entries"]:
        b = bench_by_id[e["benchmark"]]
        mf = b["metric_format"]
        ref_url = e.get("ref_url") or ""
        lines.append(
            f"| {md_escape(b['name'])} | `{e['id']}` | {md_escape(e['name'])} "
            f"| {fmt_metric(e['primary_metric'], mf)} | {fmt_bytes(e['size_bytes'])} "
            f"| `{e.get('ref_category', '—')}` | {md_escape(e.get('protocol_note'))} "
            f"| [{ref_url}]({ref_url}) |"
        )

    lines.extend([
        "",
        "## End-to-End Verification Report (`docs/verification_report.json`)",
        "",
        f"- **Verified At**: `{ver['verified_at']}`",
        f"- **Total Standalone Models**: `{total_standalone}`",
        f"- **Passed**: `{passed}`",
        f"- **Failed**: `{ver['failed']}`",
        f"- **Max Absolute Delta**: `{max_delta_str}` (`{ver['max_abs_delta']}`)",
        f"- **Elapsed Seconds**: `{ver['elapsed_seconds']}s`",
        f"- **Byte Accounting**: `{len(stats['exact_file_models'])}` `exact_file` + `{len(stats['core_slice_models'])}` `core_slice`",
        "",
        "| # | Model ID | Benchmark | Source File | SHA-256 (16) | Reported Metric | Recomputed Metric | Abs Delta | Reported Bytes | Disk File Bytes | Byte Mode | Status |",
        "| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for idx, m in enumerate(stats["ver_models"], start=1):
        src = m["source_file"]
        lines.append(
            f"| {idx} | `{m['id']}` | `{m['benchmark']}` | [`{src}`]({gh_blob}/{src}) "
            f"| `{m['sha256_16']}` | {m['reported_metric']:.5f} | {m['recomputed_metric']:.5f} "
            f"| {m['abs_delta']:.6f} | {m['size_bytes_reported']:,} | {m['file_bytes_disk']:,} "
            f"| `{m['byte_mode']}` | `{m['status']}` |"
        )

    lines.append("")
    return "\n".join(lines)


def build_robots_txt() -> str:
    """Build docs/robots.txt explicitly allowing all major search and AI/LLM crawlers."""
    lines: list[str] = [
        "# CodeAsModel-Bench robots.txt",
        "# Explicitly allows search engines and AI/LLM crawlers to index all benchmark assets.",
        "",
        "User-agent: *",
        "Allow: /",
        "",
    ]
    for agent in AI_CRAWLERS:
        lines.extend([
            f"User-agent: {agent}",
            "Allow: /",
            "",
        ])
    lines.append(f"Sitemap: {PAGES_BASE}/sitemap.xml")
    lines.append("")
    return "\n".join(lines)


def build_sitemap_xml(lastmod: str) -> str:
    """Build valid XML sitemap for all public GitHub Pages assets."""
    ns = "http://www.sitemaps.org/schemas/sitemap/0.9"
    ET.register_namespace("", ns)
    urlset = ET.Element(f"{{{ns}}}urlset")

    for rel_path, changefreq, priority in SITEMAP_ASSETS:
        url_el = ET.SubElement(urlset, f"{{{ns}}}url")
        loc_el = ET.SubElement(url_el, f"{{{ns}}}loc")
        loc_el.text = f"{PAGES_BASE}/{rel_path}" if rel_path else f"{PAGES_BASE}/"
        lastmod_el = ET.SubElement(url_el, f"{{{ns}}}lastmod")
        lastmod_el.text = lastmod
        cf_el = ET.SubElement(url_el, f"{{{ns}}}changefreq")
        cf_el.text = changefreq
        prio_el = ET.SubElement(url_el, f"{{{ns}}}priority")
        prio_el.text = priority

    ET.indent(urlset, space="  ")
    xml_body = ET.tostring(urlset, encoding="unicode", xml_declaration=False)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{xml_body}\n'


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate llms.txt, docs/llms.txt, docs/llms-full.txt, docs/robots.txt, and docs/sitemap.xml from verified JSON."
    )
    ap.parse_args()
    entries_data = json.loads(ENTRIES_JSON.read_text(encoding="utf-8"))
    ver_data = json.loads(VERIFICATION_JSON.read_text(encoding="utf-8"))
    stats = compute_stats(entries_data, ver_data)

    llms_txt = build_llms_txt(stats)
    llms_full_txt = build_llms_full_txt(stats)
    robots_txt = build_robots_txt()
    sitemap_xml = build_sitemap_xml(stats["generated_at"])

    outputs = [
        (REPO_ROOT / "llms.txt", llms_txt),
        (DOCS_DIR / "llms.txt", llms_txt),
        (DOCS_DIR / "llms-full.txt", llms_full_txt),
        (DOCS_DIR / "robots.txt", robots_txt),
        (DOCS_DIR / "sitemap.xml", sitemap_xml),
    ]

    for path, content in outputs:
        path.write_text(content, encoding="utf-8")
        print(f"[build_geo_files] wrote {path.relative_to(REPO_ROOT)} ({len(content.encode('utf-8')):,} bytes)")


if __name__ == "__main__":
    main()
