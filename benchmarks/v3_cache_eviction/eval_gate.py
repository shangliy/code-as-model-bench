#!/usr/bin/env python3
"""Deterministic Multi-Workload Cache Eviction Evaluation & Anti-Leakage Gate.

Benchmark #14 (`cache_eviction` — Algorithm-as-Code):
- Generates zero-download deterministic request traces across 5 realistic
  cache workload regimes (C = 256, 20,000 requests/regime = 100,000 ops/split).
- Strictly separates dev traces (seed=101) from held-out test traces (seed=2026),
  including split-seeded key permutations so numeric key IDs carry no signal.
- Enforces:
  1. Static AST purity audit (stdlib-only allowlist, no I/O, no randomness).
  2. Strict online contract verification on every access (`keys()` membership,
     capacity bound `len(keys) <= C`, no prefetch/unauthorized key injection).
  3. Bounded metadata enforcement (`max_tracked_entries <= 4 * capacity`).
  4. Exact determinism check across repeat runs.
  5. Clean timing pass measuring pure policy latency (`latency_us_per_op`).
"""

from __future__ import annotations

import argparse
import array
import ast
import bisect
from collections import OrderedDict, deque
import hashlib
import heapq
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

CAPACITY = 256
REQUESTS_PER_REGIME = 20_000
MAX_METADATA_MULTIPLIER = 4

SPLIT_SEEDS = {
    "dev": 101,
    "test": 2026,
}

REGIMES = (
    "zipf_heavy",
    "scan_pollution",
    "looping_ws",
    "phase_shift",
    "correlated_burst",
)

ALLOWED_IMPORTS = {
    "__future__",
    "array",
    "bisect",
    "collections",
    "heapq",
    "itertools",
    "math",
    "typing",
}

FORBIDDEN_CALLS = {
    "__import__",
    "breakpoint",
    "compile",
    "eval",
    "exec",
    "globals",
    "input",
    "locals",
    "open",
    "vars",
}

FORBIDDEN_ATTRS = {
    "__builtins__",
    "__class__",
    "__code__",
    "__globals__",
    "__import__",
    "__loader__",
    "__spec__",
    "__subclasses__",
}

FORBIDDEN_TOKENS = (
    "/" + "home/",
    "/" + "Users/",
    "ml-code" + "-studio",
)


def _zipf_cdf(n: int, alpha: float) -> List[float]:
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    total = sum(weights)
    cdf: List[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


def _sample_zipf_index(rng: random.Random, cdf: Sequence[float]) -> int:
    return bisect.bisect_left(cdf, rng.random())


def generate_traces(split: str = "test") -> Dict[str, List[int]]:
    """Generate deterministic 5-regime traces for the requested split."""
    if split not in SPLIT_SEEDS:
        raise ValueError(f"Unknown split '{split}'. Expected one of {tuple(SPLIT_SEEDS)}")

    base_seed = SPLIT_SEEDS[split]
    traces: Dict[str, List[int]] = {}

    # 1. zipf_heavy: Zipfian skew (alpha=1.05, universe=4,096) with split-seeded key map
    rng = random.Random(base_seed * 1009 + 1)
    u1 = 4_096
    key_map = list(range(1_000_000 + base_seed * 10_000, 1_000_000 + base_seed * 10_000 + u1))
    rng.shuffle(key_map)
    cdf1 = _zipf_cdf(u1, 1.05)
    traces["zipf_heavy"] = [key_map[_sample_zipf_index(rng, cdf1)] for _ in range(REQUESTS_PER_REGIME)]

    # 2. scan_pollution: Zipfian hot set (alpha=1.1, universe=2,048) periodically
    #    flooded by 600-key one-hit sequential scans (destroys naive LRU)
    rng = random.Random(base_seed * 1009 + 2)
    u2 = 2_048
    hot_map = list(range(2_000_000 + base_seed * 10_000, 2_000_000 + base_seed * 10_000 + u2))
    rng.shuffle(hot_map)
    cdf2 = _zipf_cdf(u2, 1.1)
    scan_cursor = 50_000_000 + base_seed * 100_000
    t2: List[int] = []
    # Alternate 1,600 Zipf requests and 600 sequential one-hit scan keys
    while len(t2) < REQUESTS_PER_REGIME:
        normal_len = min(1_600, REQUESTS_PER_REGIME - len(t2))
        for _ in range(normal_len):
            t2.append(hot_map[_sample_zipf_index(rng, cdf2)])
        scan_len = min(600, REQUESTS_PER_REGIME - len(t2))
        for _ in range(scan_len):
            t2.append(scan_cursor)
            scan_cursor += 1
    traces["scan_pollution"] = t2

    # 3. looping_ws: Repeating sequential loop over 300 keys (> C=256, Belady cliff)
    rng = random.Random(base_seed * 1009 + 3)
    loop_len = 300
    loop_keys = list(range(3_000_000 + base_seed * 10_000, 3_000_000 + base_seed * 10_000 + loop_len))
    rng.shuffle(loop_keys)
    traces["looping_ws"] = [loop_keys[i % loop_len] for i in range(REQUESTS_PER_REGIME)]

    # 4. phase_shift: Abrupt working-set turnover every 4,000 requests across
    #    5 disjoint Zipfian phases (destroys static LFU)
    rng = random.Random(base_seed * 1009 + 4)
    phase_len = 4_000
    phase_u = 1_024
    cdf4 = _zipf_cdf(phase_u, 1.15)
    t4: List[int] = []
    for p in range(5):
        offset = 4_000_000 + base_seed * 20_000 + p * phase_u
        pmap = list(range(offset, offset + phase_u))
        rng.shuffle(pmap)
        for _ in range(phase_len):
            t4.append(pmap[_sample_zipf_index(rng, cdf4)])
    traces["phase_shift"] = t4

    # 5. correlated_burst: Bursty Markov/hotspot clusters + 35% one-hit-wonder noise
    rng = random.Random(base_seed * 1009 + 5)
    n_clusters = 16
    cluster_size = 32
    total_cluster_keys = n_clusters * cluster_size
    c_keys = list(
        range(5_000_000 + base_seed * 10_000, 5_000_000 + base_seed * 10_000 + total_cluster_keys)
    )
    rng.shuffle(c_keys)
    clusters = [
        c_keys[c * cluster_size : (c + 1) * cluster_size] for c in range(n_clusters)
    ]
    cluster_select_cdf = _zipf_cdf(n_clusters, 0.85)
    within_cluster_cdf = _zipf_cdf(cluster_size, 1.05)
    noise_cursor = 80_000_000 + base_seed * 100_000
    cur_cluster = _sample_zipf_index(rng, cluster_select_cdf)
    t5: List[int] = []
    for _ in range(REQUESTS_PER_REGIME):
        if rng.random() < 0.35:
            t5.append(noise_cursor)
            noise_cursor += 1
        else:
            if rng.random() < 0.03:
                cur_cluster = _sample_zipf_index(rng, cluster_select_cdf)
            idx = _sample_zipf_index(rng, within_cluster_cdf)
            t5.append(clusters[cur_cluster][idx])
    traces["correlated_burst"] = t5

    return traces


def compute_belady_min(trace: Sequence[int], capacity: int = CAPACITY) -> float:
    """Offline Belady MIN (OPT) oracle with optional bypass for one-hit wonders."""
    n = len(trace)
    inf = n + 1
    next_use = [inf] * n
    last_seen: Dict[int, int] = {}
    for i in range(n - 1, -1, -1):
        k = trace[i]
        if k in last_seen:
            next_use[i] = last_seen[k]
        last_seen[k] = i

    in_cache: Dict[int, int] = {}
    max_heap: List[Tuple[int, int]] = []
    hits = 0

    for i, k in enumerate(trace):
        nxt = next_use[i]
        if k in in_cache:
            hits += 1
            in_cache[k] = nxt
            heapq.heappush(max_heap, (-nxt, k))
            continue

        if nxt == inf:
            # Never used again: optimal offline policy bypasses cache
            continue

        if len(in_cache) < capacity:
            in_cache[k] = nxt
            heapq.heappush(max_heap, (-nxt, k))
            continue

        while max_heap:
            neg_pos, cand = max_heap[0]
            if cand in in_cache and in_cache[cand] == -neg_pos:
                break
            heapq.heappop(max_heap)

        furthest_pos = -max_heap[0][0]
        if nxt < furthest_pos:
            _, victim = heapq.heappop(max_heap)
            del in_cache[victim]
            in_cache[k] = nxt
            heapq.heappush(max_heap, (-nxt, k))

    return hits / n


class _ReferenceS3FIFO:
    """Textbook S3-FIFO (Yang et al., SOSP 2023) reference for delta computation."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.small_cap = max(1, capacity // 10)
        self.main_cap = capacity - self.small_cap
        self.ghost_cap = self.main_cap
        self.small: OrderedDict[int, int] = OrderedDict()
        self.main: OrderedDict[int, int] = OrderedDict()
        self.ghost: OrderedDict[int, None] = OrderedDict()

    def _evict_main(self) -> None:
        while self.main:
            k, freq = self.main.popitem(last=False)
            if freq > 0:
                self.main[k] = freq - 1
            else:
                return

    def _evict_small(self) -> None:
        while self.small:
            k, freq = self.small.popitem(last=False)
            if freq > 0:
                if len(self.main) >= self.main_cap:
                    self._evict_main()
                self.main[k] = 0
                if len(self.small) + len(self.main) < self.capacity:
                    return
            else:
                self.ghost[k] = None
                if len(self.ghost) > self.ghost_cap:
                    self.ghost.popitem(last=False)
                return

    def access(self, key: int) -> bool:
        if key in self.small:
            f = self.small[key]
            if f < 3:
                self.small[key] = f + 1
            return True
        if key in self.main:
            f = self.main[key]
            if f < 3:
                self.main[key] = f + 1
            return True

        if key in self.ghost:
            del self.ghost[key]
            while len(self.small) + len(self.main) >= self.capacity:
                if len(self.main) >= self.main_cap or not self.small:
                    self._evict_main()
                else:
                    self._evict_small()
            if len(self.main) >= self.main_cap:
                self._evict_main()
            self.main[key] = 0
        else:
            while len(self.small) + len(self.main) >= self.capacity:
                if len(self.small) >= self.small_cap:
                    self._evict_small()
                else:
                    self._evict_main()
            self.small[key] = 0
        return False


def _eval_reference_s3fifo(traces: Dict[str, List[int]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for name in REGIMES:
        pol = _ReferenceS3FIFO(CAPACITY)
        tr = traces[name]
        hits = 0
        for k in tr:
            if pol.access(k):
                hits += 1
        out[name] = hits / len(tr)
    return out


def audit_ast_purity(source_path: Path) -> List[str]:
    """Static AST purity and path hygiene audit on candidate .py source."""
    errors: List[str] = []
    text = source_path.read_text(encoding="utf-8")

    for lineno, line in enumerate(text.splitlines(), start=1):
        for tok in FORBIDDEN_TOKENS:
            if tok in line:
                errors.append(f"Line {lineno}: forbidden path token '{tok}'")

    try:
        tree = ast.parse(text, filename=str(source_path))
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in ALLOWED_IMPORTS:
                    errors.append(f"Forbidden import '{alias.name}' (allowed: {sorted(ALLOWED_IMPORTS)})")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append("Relative imports are forbidden")
            elif node.module:
                top = node.module.split(".")[0]
                if top not in ALLOWED_IMPORTS:
                    errors.append(f"Forbidden import from '{node.module}' (allowed: {sorted(ALLOWED_IMPORTS)})")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                errors.append(f"Forbidden call '{node.func.id}()'")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                errors.append(f"Forbidden attribute access '.{node.attr}'")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_ATTRS:
                errors.append(f"Forbidden identifier '{node.id}'")

    return errors


def inspect_policy_metadata(policy: Any, capacity: int) -> Tuple[int, float]:
    """Inspect a live CachePolicy instance to count tracked entries and estimate bytes/entry.

    Counts:
    - Unique integer keys stored across key-holding dicts/sets/deques/lists
    - Total numeric slots in fixed arrays/bytearrays/bytes/lists of counters
    - Huge Python int bitmasks (`bit_length() > 64`) counted as `ceil(bit_length / 8)` slots
    """
    visited: set[int] = set()
    tracked_keys: set[int] = set()
    sketch_slots = 0
    total_meta_bytes = 0

    try:
        resident_keys = set(policy.keys())
    except Exception:
        resident_keys = set()

    def _is_container(x: Any) -> bool:
        return isinstance(x, (dict, OrderedDict, set, frozenset, list, tuple, deque, array.array, bytearray, bytes))

    def _walk(obj: Any, attr_name: str = "") -> None:
        nonlocal sketch_slots, total_meta_bytes
        oid = id(obj)
        if oid in visited:
            return
        visited.add(oid)

        if isinstance(obj, (dict, OrderedDict)):
            if not obj:
                return
            sample_vals = list(obj.values())[:8]
            vals_are_containers = any(_is_container(v) for v in sample_vals)
            if vals_are_containers:
                # Bucket mapping (e.g., freq -> OrderedDict of keys): recurse into buckets
                total_meta_bytes += len(obj) * 8
                for v in obj.values():
                    _walk(v, attr_name)
            else:
                for k, v in obj.items():
                    if isinstance(k, int) and not isinstance(k, bool):
                        tracked_keys.add(k)
                    else:
                        sketch_slots += 1
                    if isinstance(v, int) and not isinstance(v, bool) and v.bit_length() > 64:
                        extra = math.ceil(v.bit_length() / 8)
                        sketch_slots += extra
                        total_meta_bytes += extra
                # Resident entries ~4B metadata overhead; ghost/extra entries ~8B
                ghost_cnt = sum(1 for k in obj if k not in resident_keys)
                res_cnt = len(obj) - ghost_cnt
                total_meta_bytes += res_cnt * 4 + ghost_cnt * 8
            return

        if isinstance(obj, (set, frozenset)):
            for k in obj:
                if isinstance(k, int) and not isinstance(k, bool):
                    tracked_keys.add(k)
                else:
                    sketch_slots += 1
            ghost_cnt = sum(1 for k in obj if k not in resident_keys)
            res_cnt = len(obj) - ghost_cnt
            total_meta_bytes += res_cnt * 4 + ghost_cnt * 8
            return

        if isinstance(obj, (bytearray, bytes)):
            n = len(obj)
            sketch_slots += n
            total_meta_bytes += n
            return

        if isinstance(obj, array.array):
            n = len(obj)
            sketch_slots += n
            total_meta_bytes += n * obj.itemsize
            return

        if isinstance(obj, (list, tuple, deque)):
            if not obj:
                return
            # Check whether this holds nested containers or scalar ints/keys
            if any(_is_container(x) for x in obj):
                for x in obj:
                    _walk(x, attr_name)
                return
            # If values are small counters (e.g. sketch table) vs key queues:
            # Count every element as a tracked slot (conservative anti-cheat!)
            n = len(obj)
            if any(isinstance(x, int) and not isinstance(x, bool) and x in resident_keys for x in obj):
                for x in obj:
                    if isinstance(x, int) and not isinstance(x, bool):
                        tracked_keys.add(x)
                    else:
                        sketch_slots += 1
                total_meta_bytes += n * 8
            else:
                sketch_slots += n
                total_meta_bytes += n * 2
            return

        if isinstance(obj, int) and not isinstance(obj, bool):
            if obj.bit_length() > 64:
                nbytes = math.ceil(obj.bit_length() / 8)
                sketch_slots += nbytes
                total_meta_bytes += nbytes
            else:
                total_meta_bytes += 8
            return

        if isinstance(obj, float):
            total_meta_bytes += 8
            return

        if hasattr(obj, "__dict__"):
            for k, v in vars(obj).items():
                _walk(v, k)
        elif hasattr(obj, "__slots__"):
            slots = obj.__slots__
            if isinstance(slots, str):
                slots = (slots,)
            for s in slots:
                if hasattr(obj, s):
                    _walk(getattr(obj, s), s)

    _walk(policy)
    tracked_entries = len(tracked_keys) + sketch_slots
    est_bytes_per_entry = total_meta_bytes / max(1, capacity)
    return tracked_entries, est_bytes_per_entry


def load_policy_class(candidate_path: Path):
    spec = importlib.util.spec_from_file_location("candidate_policy_mod", str(candidate_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {candidate_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "CachePolicy"):
        raise AttributeError("Candidate file must define `class CachePolicy:`")
    return mod.CachePolicy


def evaluate_policy_class(
    policy_cls: Any,
    traces: Dict[str, List[int]],
    s3fifo_ref: Dict[str, float],
    capacity: int = CAPACITY,
    enforce_metadata: bool = True,
) -> Dict[str, Any]:
    """Run strict contract verification, determinism check, metadata audit, and timing."""
    max_allowed_entries = MAX_METADATA_MULTIPLIER * capacity
    per_regime_hits: Dict[str, int] = {}
    per_regime_ratio: Dict[str, float] = {}
    max_tracked_entries = 0
    max_meta_bytes_per_entry = 0.0

    # Pass 1: Strict contract + metadata verification across every access
    for name in REGIMES:
        trace = traces[name]
        pol = policy_cls(capacity)
        if not hasattr(pol, "access") or not callable(pol.access):
            raise AttributeError("CachePolicy must implement `access(self, key: int) -> bool`")
        if not hasattr(pol, "keys") or not callable(pol.keys):
            raise AttributeError("CachePolicy must implement `keys(self)` returning resident keys")

        hits = 0
        for step, key in enumerate(trace):
            kview_before = pol.keys()
            expected_hit = key in kview_before

            # Deep anti-prefetch set diff on warmup steps + periodic checkpoints
            deep_check = step < 600 or (step % 100 == 0)
            if deep_check:
                before_set = set(kview_before)

            res = pol.access(key)
            if not isinstance(res, bool):
                raise AssertionError(
                    f"[{name} step={step}] access() must return bool, got {type(res).__name__}"
                )
            if res != expected_hit:
                raise AssertionError(
                    f"[{name} step={step}] contract violation for key={key}: "
                    f"returned {res}, but `key in keys()` before access was {expected_hit}"
                )

            kview_after = pol.keys()
            if len(kview_after) > capacity:
                raise AssertionError(
                    f"[{name} step={step}] capacity exceeded: len(keys())={len(kview_after)} > {capacity}"
                )

            if deep_check:
                after_set = set(kview_after)
                if len(after_set) != len(kview_after):
                    raise AssertionError(f"[{name} step={step}] duplicate keys in keys()")
                added = after_set - before_set
                if expected_hit:
                    if added:
                        raise AssertionError(
                            f"[{name} step={step}] hit unexpectedly added keys: {added}"
                        )
                else:
                    if added and added != {key}:
                        raise AssertionError(
                            f"[{name} step={step}] miss injected unauthorized keys: {added}"
                        )

            if step in (500, 4_500, 10_000, 19_999):
                t_entries, b_per_entry = inspect_policy_metadata(pol, capacity)
                if t_entries > max_tracked_entries:
                    max_tracked_entries = t_entries
                if b_per_entry > max_meta_bytes_per_entry:
                    max_meta_bytes_per_entry = b_per_entry
                if enforce_metadata and t_entries > max_allowed_entries:
                    raise AssertionError(
                        f"[{name} step={step}] metadata limit exceeded: "
                        f"{t_entries} tracked entries/slots > {max_allowed_entries} (4 * C)"
                    )

            if res:
                hits += 1

        per_regime_hits[name] = hits
        per_regime_ratio[name] = hits / len(trace)

    # Pass 2: Clean timing + exact determinism verification
    total_ops = sum(len(traces[r]) for r in REGIMES)
    t0 = time.perf_counter()
    for name in REGIMES:
        trace = traces[name]
        pol = policy_cls(capacity)
        hits2 = 0
        access_fn = pol.access
        for key in trace:
            if access_fn(key):
                hits2 += 1
        if hits2 != per_regime_hits[name]:
            raise AssertionError(
                f"[{name}] non-deterministic policy: run1={per_regime_hits[name]} vs run2={hits2}"
            )
    elapsed_sec = time.perf_counter() - t0
    latency_us_per_op = (elapsed_sec * 1e6) / total_ops

    mean_hit_ratio = sum(per_regime_ratio.values()) / len(REGIMES)
    worst_delta = min(per_regime_ratio[r] - s3fifo_ref[r] for r in REGIMES)

    return {
        "mean_hit_ratio": round(mean_hit_ratio, 6),
        "per_regime": {r: round(per_regime_ratio[r], 6) for r in REGIMES},
        "worst_regime_delta_vs_s3fifo": round(worst_delta, 6),
        "latency_us_per_op": round(latency_us_per_op, 4),
        "max_tracked_entries": int(max_tracked_entries),
        "est_metadata_bytes_per_entry": round(max_meta_bytes_per_entry, 2),
        "deterministic": True,
        "contract_verified": True,
    }


def evaluate_file(candidate_path: Path, split: str = "test") -> Dict[str, Any]:
    raw_bytes = candidate_path.read_bytes()
    source_bytes = len(raw_bytes)
    sha256_16 = hashlib.sha256(raw_bytes).hexdigest()[:16]

    ast_errors = audit_ast_purity(candidate_path)
    if ast_errors:
        raise RuntimeError(f"AST purity audit failed for {candidate_path}:\n  - " + "\n  - ".join(ast_errors))

    traces = generate_traces(split)
    s3fifo_ref = _eval_reference_s3fifo(traces)
    policy_cls = load_policy_class(candidate_path)
    metrics = evaluate_policy_class(policy_cls, traces, s3fifo_ref, capacity=CAPACITY, enforce_metadata=True)

    return {
        "candidate": str(candidate_path),
        "split": split,
        "capacity": CAPACITY,
        "total_requests": len(REGIMES) * REQUESTS_PER_REGIME,
        "source_bytes": source_bytes,
        "sha256_16": sha256_16,
        "ast_audit_passed": True,
        **metrics,
        "s3fifo_reference": {r: round(s3fifo_ref[r], 6) for r in REGIMES},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a standalone CachePolicy candidate on the 5-regime cache eviction suite."
    )
    parser.add_argument(
        "--candidate",
        required=True,
        help="Path to standalone Python policy defining class CachePolicy.",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test"),
        default="test",
        help="Workload split to evaluate (dev=seed 101 for tuning, test=seed 2026 held-out).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write JSON evaluation report.",
    )
    args = parser.parse_args()

    cand_path = Path(args.candidate)
    if not cand_path.is_file():
        print(f"Error: candidate file not found: {cand_path}", file=sys.stderr)
        sys.exit(2)

    try:
        report = evaluate_file(cand_path, split=args.split)
    except Exception as exc:
        print(f"[EVAL GATE FAILED] {exc}", file=sys.stderr)
        sys.exit(1)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
