#!/usr/bin/env python3
"""Repository integrity & Code-as-Model AST hygiene validator for CodeAsModel-Bench."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_IMPORTS = {
    "torch", "tensorflow", "keras", "jax", "flax", "sklearn", "scikit-learn",
    "xgboost", "lightgbm", "catboost", "cv2", "PIL", "urllib", "requests", "http",
}

STANDALONE_CODE_MODELS = [
    "benchmarks/cv_mnist/candidate_a_spectral.py",
    "benchmarks/cv_mnist/candidate_b_compact_ml.py",
    "benchmarks/cv_mnist/final_solution.py",
    "benchmarks/cv_hard/fmnist_track_a_compact.py",
    "benchmarks/cv_hard/fmnist_final_hybrid.py",
    "benchmarks/cv_hard/cifar10_final_hybrid.py",
    "benchmarks/recsys_ml100k/candidate_a_spectral_ease.py",
    "benchmarks/recsys_ml100k/candidate_b_symbolic_ranker.py",
    "benchmarks/recsys_ml100k/final_solution.py",
    "benchmarks/recsys_ml1m/candidate_a_ease_ml1m.py",
    "benchmarks/recsys_ml1m/candidate_b_symbolic_ml1m.py",
    "benchmarks/recsys_ml1m/final_solution.py",
    "benchmarks/tabular_nlp_timeseries/adult_track_a_compact.py",
    "benchmarks/tabular_nlp_timeseries/adult_final_hybrid.py",
    "benchmarks/tabular_nlp_timeseries/cal_track_a_geo_compact.py",
    "benchmarks/tabular_nlp_timeseries/cal_final_hybrid.py",
    "benchmarks/tabular_nlp_timeseries/agnews_track_a_hash_cnb.py",
    "benchmarks/tabular_nlp_timeseries/agnews_final_hybrid.py",
    "benchmarks/tabular_nlp_timeseries/har_track_a_top64_nibble.py",
    "benchmarks/tabular_nlp_timeseries/har_final_hybrid.py",
    "benchmarks/hard_cv_recsys/pennfudan_track_a_compact.py",
    "benchmarks/hard_cv_recsys/pennfudan_final_hybrid.py",
    "benchmarks/hard_cv_recsys/cocopose_track_a_compact.py",
    "benchmarks/hard_cv_recsys/cocopose_final_hybrid.py",
    "benchmarks/hard_cv_recsys/amazon_seq_track_a_ease.py",
    "benchmarks/hard_cv_recsys/amazon_seq_final_hybrid.py",
    "benchmarks/hard_cv_recsys/lastfm_track_a_rp3beta.py",
    "benchmarks/hard_cv_recsys/lastfm_final_hybrid.py",
]


def check_ast_purity() -> list[str]:
    errors: list[str] = []
    for rel in STANDALONE_CODE_MODELS:
        p = REPO_ROOT / rel
        if not p.is_file():
            errors.append(f"Missing standalone Code-as-Model file: {rel}")
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_IMPORTS:
                        errors.append(f"{rel}: forbidden import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    errors.append(f"{rel}: forbidden import from '{node.module}'")
    return errors


def check_entries_and_sources() -> list[str]:
    errors: list[str] = []
    entries_path = REPO_ROOT / "docs/entries.json"
    if not entries_path.is_file():
        return ["Missing docs/entries.json"]

    data = json.loads(entries_path.read_text(encoding="utf-8"))
    benchmarks = data.get("benchmarks", [])
    entries = data.get("entries", [])
    if len(benchmarks) < 13:
        errors.append(f"Expected >= 13 benchmarks, found {len(benchmarks)}")
    if len(entries) < 90:
        errors.append(f"Expected >= 90 entries, found {len(entries)}")

    seen_ids: set[str] = set()
    bench_ids = {b["id"] for b in benchmarks}
    for e in entries:
        eid = e.get("id")
        if not eid or eid in seen_ids:
            errors.append(f"Invalid or duplicate entry id: {eid}")
        seen_ids.add(eid)
        if e.get("benchmark") not in bench_ids:
            errors.append(f"{eid}: unknown benchmark '{e.get('benchmark')}'")
        for field in ("name", "paradigm", "primary_metric", "size_bytes"):
            val = e.get(field)
            if val is None or (isinstance(val, float) and val != val):
                errors.append(f"{eid}: missing/NaN field '{field}'")
        sf = e.get("source_file", "")
        if sf and not sf.startswith("external://"):
            if not (REPO_ROOT / sf).is_file():
                errors.append(f"{eid}: source_file does not exist: {sf}")

    return errors


def main() -> None:
    # 1. Verify leaderboard builds cleanly with zero external dependencies
    cmd = [
        sys.executable,
        str(REPO_ROOT / "leaderboard/build_leaderboard.py"),
        "--mode", "github",
        "--html-out", str(REPO_ROOT / "docs/index.html"),
        "--json-out", str(REPO_ROOT / "docs/entries.json"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        sys.exit(res.returncode)
    print(res.stdout.strip())

    # 2. Validate AST purity & schema integrity
    errs = check_ast_purity() + check_entries_and_sources()
    if errs:
        for err in errs:
            print(f"[ERROR] {err}", file=sys.stderr)
        sys.exit(1)

    html = (REPO_ROOT / "docs/index.html").read_text(encoding="utf-8")
    if "const DATA =" not in html or len(html) < 20_000:
        print("[ERROR] docs/index.html looks malformed or truncated", file=sys.stderr)
        sys.exit(1)

    print(
        f"[validate_repo] PASS | standalone_code_models={len(STANDALONE_CODE_MODELS)} "
        f"| AST-clean | all source_file links verified | docs/index.html ready"
    )


if __name__ == "__main__":
    main()
