#!/usr/bin/env python3
"""Generate verified `out/entries.json` for Benchmark #14 (`cache_eviction`)."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any, Dict, List

from eval_gate import CAPACITY, REGIMES, evaluate_file
from run_baselines import BASELINES, run_split

BENCH_DIR = Path(__file__).resolve().parent
OUT_DIR = BENCH_DIR / "out"


def _wilson_ci95(p: float, n: int = 100_000) -> List[float]:
    z = 1.959963984540054
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)]


def _mark_pareto(entries: List[Dict[str, Any]]) -> None:
    """Mark size-vs-hit-ratio Pareto frontier entries (smaller size, higher primary_metric)."""
    for e in entries:
        dominated = False
        for o in entries:
            if o["id"] == e["id"]:
                continue
            if o["size_bytes"] <= e["size_bytes"] and o["primary_metric"] >= e["primary_metric"]:
                if o["size_bytes"] < e["size_bytes"] or o["primary_metric"] > e["primary_metric"]:
                    dominated = True
                    break
        e["is_pareto"] = not dominated


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dev_base = run_split("dev")
    test_base = run_split("test")

    dev_by_id = {b["id"]: b for b in dev_base["baselines"]}
    cls_by_id = {bid: cls for bid, _, cls, _ in BASELINES}

    oracle = test_base["belady_min_oracle"]
    oracle_pr = oracle["per_regime"]

    benchmark_meta = {
        "id": "cache_eviction",
        "name": "Cache Eviction (5-Regime)",
        "domain": "systems_cache",
        "domain_group": "systems",
        "domain_label": "Systems · Cache Eviction",
        "primary_label": "Mean Hit Ratio",
        "metric_format": "pct",
        "split_protocol": (
            "Zero-Download Deterministic 5-Regime Traces (C=256, 20k/regime = 100k ops): "
            "Dev (seed=101) / Held-Out Test (seed=2026) with split-seeded key permutations"
        ),
        "dataset_desc": (
            f"5-workload online cache eviction suite (Zipf-1.05, 600-key scan pollution, "
            f"300-key Belady-cliff loop, 5-phase working-set shift, Markov burst + 35% noise; "
            f"offline Belady MIN oracle ceiling = {oracle['mean_hit_ratio']:.4f}: "
            f"zipf={oracle_pr['zipf_heavy']:.4f}, scan={oracle_pr['scan_pollution']:.4f}, "
            f"loop={oracle_pr['looping_ws']:.4f}, phase={oracle_pr['phase_shift']:.4f}, "
            f"burst={oracle_pr['correlated_burst']:.4f})."
        ),
        "latency_unit": "us / op",
        "lit_links": [
            {
                "label": "ARC (Megiddo & Modha, FAST 2003)",
                "url": "https://www.usenix.org/conference/fast-03/arc-self-tuning-low-overhead-replacement-cache",
            },
            {
                "label": "W-TinyLFU (Einziger et al., ACM TOS 2017)",
                "url": "https://arxiv.org/abs/1512.00727",
            },
            {
                "label": "S3-FIFO (Yang et al., SOSP 2023)",
                "url": "https://s3fifo.com/",
            },
        ],
    }

    entries: List[Dict[str, Any]] = []

    # 1. Classic baselines
    baseline_snippets = {
        "cache_trad_fifo": "if key in q: return True; if len(q)>=C: q.popitem(last=False); q[key]=None",
        "cache_trad_lru": "if key in q: q.move_to_end(key); return True; if len(q)>=C: q.popitem(last=False); q[key]=None",
        "cache_trad_lfu": "buckets[min_freq].popitem(last=False); key_freq[key]=1; min_freq=1",
        "cache_trad_arc": "b1 hit -> p=min(c,p+max(1,|b2|/|b1|)); b2 hit -> p=max(0,p-max(1,|b1|/|b2|)); replace(key)",
        "cache_trad_s3fifo": "Small(10%) + Main(90%) + Ghost(90%) FIFO; 2-bit freq counters (0..3), no hit reordering",
    }

    for b in test_base["baselines"]:
        bid = b["id"]
        dev_m = dev_by_id[bid]["mean_hit_ratio"]
        src_bytes = len(inspect.getsource(cls_by_id[bid]).encode("utf-8"))
        pr = b["per_regime"]
        entries.append({
            "id": bid,
            "benchmark": "cache_eviction",
            "domain": "systems_cache",
            "name": b["name"],
            "paradigm": "traditional_ml",
            "verification": "local_verified",
            "description": b["description"],
            "primary_metric": round(b["mean_hit_ratio"], 5),
            "primary_ci95": _wilson_ci95(b["mean_hit_ratio"]),
            "val_metric": round(dev_m, 5),
            "secondary_metrics": {
                "zipf_heavy": round(pr["zipf_heavy"], 5),
                "scan_pollution": round(pr["scan_pollution"], 5),
                "looping_ws": round(pr["looping_ws"], 5),
                "phase_shift": round(pr["phase_shift"], 5),
                "correlated_burst": round(pr["correlated_burst"], 5),
                "worst_regime_delta_vs_s3fifo": round(b["worst_regime_delta_vs_s3fifo"], 5),
                "max_tracked_entries": b["max_tracked_entries"],
                "est_metadata_bytes_per_entry": b["est_metadata_bytes_per_entry"],
            },
            "size_bytes": src_bytes,
            "latency_ms": round(b["latency_us_per_op"], 4),
            "framework": "python-stdlib",
            "code_snippet": baseline_snippets[bid],
            "source_file": "benchmarks/v3_cache_eviction/run_baselines.py",
            "is_pareto": False,
        })

    # 2. Standalone Code-as-Model policies
    code_specs = [
        (
            "cache_code_track_a",
            "candidate_a_policy.py",
            "Track A (sys_heuristic_eng): Lazy-Decay Adaptive S3-FIFO (LDA-S3FIFO)",
            (
                "Zero-weight O(1) structural multi-queue policy (no sketch): adaptive probation FIFO, "
                "2-bit lazy-decay Clock-FIFO main packed as (epoch<<2)|freq, isolated cold/warm ghosts, "
                "and non-stripping cold-ghost probes pinning loops near Belady MIN."
            ),
            "eff = (packed & 3) >> age; cold miss -> small only; g_small hit -> probe 4 eff==0 main tail",
        ),
        (
            "cache_code_track_b",
            "candidate_b_sketch.py",
            "Track B (ml_synth_compact): Doorkeeper-Gated HeavyKeeper Sketch (DG-HK)",
            (
                "Zero-weight O(1) compact frequency-sketch + Doorkeeper policy (zero ghost dict): "
                "4-way set-associative HeavyKeeper (fp24|c8) + 1,536-bit Bloom Doorkeeper + exact "
                "32-bucket min-frequency main cache and adaptive probation window."
            ),
            "hh[set+way] = (fp24<<8)|c8; exact min-bucket duel: (dk_seen or c>=2) and c > vic_c",
        ),
        (
            "cache_code_hybrid",
            "final_policy.py",
            "Final Hybrid (auto_researcher): Regret-Guided HeavyKeeper-Ghost (RHG-Cache)",
            (
                "Fuses Track A reuse-distance ghost telemetry & adaptive burst probation with Track B "
                "4-way HeavyKeeper sketch & exact O(1) 32-bucket min-frequency main cache; 256-op "
                "sliding regret triggers clean phase-shift decay with zero scan/loop false positives."
            ),
            "hh[4-way]=(fp24<<8)|c8; bsig=wh+short_g; if trh>=24 and 3*trh>tmh: decay(8); if c>vic_c: pop_min()",
        ),
    ]

    for eid, fname, name, desc, snippet in code_specs:
        fpath = BENCH_DIR / fname
        dev_rep = evaluate_file(fpath, split="dev")
        test_rep = evaluate_file(fpath, split="test")
        pr = test_rep["per_regime"]
        entries.append({
            "id": eid,
            "benchmark": "cache_eviction",
            "domain": "systems_cache",
            "name": name,
            "paradigm": "code_as_model",
            "verification": "local_verified",
            "description": desc,
            "primary_metric": round(test_rep["mean_hit_ratio"], 5),
            "primary_ci95": _wilson_ci95(test_rep["mean_hit_ratio"]),
            "val_metric": round(dev_rep["mean_hit_ratio"], 5),
            "secondary_metrics": {
                "zipf_heavy": round(pr["zipf_heavy"], 5),
                "scan_pollution": round(pr["scan_pollution"], 5),
                "looping_ws": round(pr["looping_ws"], 5),
                "phase_shift": round(pr["phase_shift"], 5),
                "correlated_burst": round(pr["correlated_burst"], 5),
                "worst_regime_delta_vs_s3fifo": round(test_rep["worst_regime_delta_vs_s3fifo"], 5),
                "max_tracked_entries": test_rep["max_tracked_entries"],
                "est_metadata_bytes_per_entry": test_rep["est_metadata_bytes_per_entry"],
            },
            "size_bytes": test_rep["source_bytes"],
            "file_bytes": test_rep["source_bytes"],
            "latency_ms": round(test_rep["latency_us_per_op"], 4),
            "framework": "python-stdlib",
            "code_snippet": snippet,
            "source_file": f"benchmarks/v3_cache_eviction/{fname}",
            "verified_sha256": test_rep["sha256_16"],
            "verified_delta": 0.0,
            "byte_mode": "exact_file",
            "is_pareto": False,
        })

    _mark_pareto(entries)

    payload = {
        "benchmark": benchmark_meta,
        "belady_min_oracle": oracle,
        "entries": entries,
    }
    out_file = OUT_DIR / "entries.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_file} with {len(entries)} verified entries (capacity={CAPACITY}).")


if __name__ == "__main__":
    main()
