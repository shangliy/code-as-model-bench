#!/usr/bin/env python3
"""Textbook classic cache eviction baselines + Belady MIN offline oracle.

Evaluates FIFO, LRU, exact O(1) LFU, ARC (Megiddo & Modha FAST 2003), and
S3-FIFO (Yang et al. SOSP 2023) on the exact same `eval_gate.py` harness.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List

from eval_gate import (
    CAPACITY,
    REGIMES,
    compute_belady_min,
    evaluate_policy_class,
    generate_traces,
)


class _TwoDictKeysView:
    """Zero-allocation O(1) resident key view across two disjoint dicts."""

    __slots__ = ("_a", "_b")

    def __init__(self, a: Dict[int, Any], b: Dict[int, Any]) -> None:
        self._a = a
        self._b = b

    def __contains__(self, key: object) -> bool:
        return key in self._a or key in self._b

    def __len__(self) -> int:
        return len(self._a) + len(self._b)

    def __iter__(self) -> Iterator[int]:
        yield from self._a
        yield from self._b


class FIFOPolicy:
    """Classic First-In First-Out (FIFO) eviction policy."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._q: OrderedDict[int, None] = OrderedDict()

    def keys(self):
        return self._q.keys()

    def access(self, key: int) -> bool:
        if key in self._q:
            return True
        if len(self._q) >= self.capacity:
            self._q.popitem(last=False)
        self._q[key] = None
        return False


class LRUPolicy:
    """Classic Least-Recently-Used (LRU) eviction policy."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._q: OrderedDict[int, None] = OrderedDict()

    def keys(self):
        return self._q.keys()

    def access(self, key: int) -> bool:
        if key in self._q:
            self._q.move_to_end(key)
            return True
        if len(self._q) >= self.capacity:
            self._q.popitem(last=False)
        self._q[key] = None
        return False


class LFUPolicy:
    """Exact O(1) Least-Frequently-Used (LFU) with LRU tie-breaking."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._key_freq: Dict[int, int] = {}
        self._buckets: Dict[int, OrderedDict[int, None]] = {}
        self._min_freq = 0

    def keys(self):
        return self._key_freq.keys()

    def access(self, key: int) -> bool:
        if key in self._key_freq:
            f = self._key_freq[key]
            bucket = self._buckets[f]
            del bucket[key]
            if not bucket:
                del self._buckets[f]
                if self._min_freq == f:
                    self._min_freq = f + 1
            nf = f + 1
            self._key_freq[key] = nf
            nb = self._buckets.get(nf)
            if nb is None:
                nb = OrderedDict()
                self._buckets[nf] = nb
            nb[key] = None
            return True

        if len(self._key_freq) >= self.capacity:
            mb = self._buckets[self._min_freq]
            victim, _ = mb.popitem(last=False)
            del self._key_freq[victim]
            if not mb:
                del self._buckets[self._min_freq]

        self._key_freq[key] = 1
        b1 = self._buckets.get(1)
        if b1 is None:
            b1 = OrderedDict()
            self._buckets[1] = b1
        b1[key] = None
        self._min_freq = 1
        return False


class ARCPolicy:
    """Adaptive Replacement Cache (Megiddo & Modha, FAST 2003)."""

    def __init__(self, capacity: int) -> None:
        self.c = capacity
        self.p = 0.0
        self.t1: OrderedDict[int, None] = OrderedDict()
        self.t2: OrderedDict[int, None] = OrderedDict()
        self.b1: OrderedDict[int, None] = OrderedDict()
        self.b2: OrderedDict[int, None] = OrderedDict()

    def keys(self):
        return _TwoDictKeysView(self.t1, self.t2)

    def _replace(self, in_b2: bool) -> None:
        if self.t1 and ((in_b2 and len(self.t1) == int(self.p)) or len(self.t1) > self.p):
            old, _ = self.t1.popitem(last=False)
            self.b1[old] = None
        elif self.t2:
            old, _ = self.t2.popitem(last=False)
            self.b2[old] = None
        elif self.t1:
            old, _ = self.t1.popitem(last=False)
            self.b1[old] = None

    def access(self, key: int) -> bool:
        if key in self.t1:
            del self.t1[key]
            self.t2[key] = None
            return True
        if key in self.t2:
            self.t2.move_to_end(key)
            return True

        if key in self.b1:
            delta = 1.0 if len(self.b1) >= len(self.b2) else (len(self.b2) / len(self.b1))
            self.p = min(float(self.c), self.p + delta)
            self._replace(False)
            del self.b1[key]
            self.t2[key] = None
            return False

        if key in self.b2:
            delta = 1.0 if len(self.b2) >= len(self.b1) else (len(self.b1) / len(self.b2))
            self.p = max(0.0, self.p - delta)
            self._replace(True)
            del self.b2[key]
            self.t2[key] = None
            return False

        l1 = len(self.t1) + len(self.b1)
        if l1 == self.c:
            if len(self.t1) < self.c:
                if self.b1:
                    self.b1.popitem(last=False)
                self._replace(False)
            else:
                self.t1.popitem(last=False)
        else:
            total = l1 + len(self.t2) + len(self.b2)
            if total >= self.c:
                if total == 2 * self.c and self.b2:
                    self.b2.popitem(last=False)
                self._replace(False)

        self.t1[key] = None
        return False


class S3FIFOPolicy:
    """S3-FIFO (Yang et al., SOSP 2023): 10% Small + 90% Main + 90% Ghost FIFO."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.small_cap = max(1, capacity // 10)
        self.main_cap = capacity - self.small_cap
        self.ghost_cap = self.main_cap
        self.small: OrderedDict[int, int] = OrderedDict()
        self.main: OrderedDict[int, int] = OrderedDict()
        self.ghost: OrderedDict[int, None] = OrderedDict()

    def keys(self):
        return _TwoDictKeysView(self.small, self.main)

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


BASELINES = [
    ("cache_trad_fifo", "FIFO (First-In First-Out)", FIFOPolicy,
     "Classic O(1) First-In First-Out ring-buffer eviction baseline."),
    ("cache_trad_lru", "LRU (Least Recently Used)", LRUPolicy,
     "Classic O(1) recency-ordered doubly-linked-list eviction policy."),
    ("cache_trad_lfu", "LFU (Exact O(1) Least Frequently Used)", LFUPolicy,
     "Exact O(1) frequency-bucket LFU with LRU tie-breaking (no aging)."),
    ("cache_trad_arc", "ARC (Megiddo & Modha, FAST 2003)", ARCPolicy,
     "Self-tuning Adaptive Replacement Cache balancing T1/T2 recency vs frequency via B1/B2 ghost lists."),
    ("cache_trad_s3fifo", "S3-FIFO (Yang et al., SOSP 2023)", S3FIFOPolicy,
     "Modern static 3-queue FIFO (10% Small + 90% Main + 90% Ghost) with 2-bit promotion counters."),
]


def run_split(split: str) -> Dict[str, Any]:
    traces = generate_traces(split)
    # Compute S3-FIFO reference first
    s3_tmp = evaluate_policy_class(
        S3FIFOPolicy,
        traces,
        {r: 0.0 for r in REGIMES},
        capacity=CAPACITY,
        enforce_metadata=True,
    )
    s3_ref = s3_tmp["per_regime"]

    belady_per_regime = {
        r: round(compute_belady_min(traces[r], CAPACITY), 6) for r in REGIMES
    }
    belady_mean = round(sum(belady_per_regime.values()) / len(REGIMES), 6)

    results: List[Dict[str, Any]] = []
    for entry_id, name, cls, desc in BASELINES:
        res = evaluate_policy_class(cls, traces, s3_ref, capacity=CAPACITY, enforce_metadata=True)
        results.append({
            "id": entry_id,
            "name": name,
            "description": desc,
            **res,
        })

    return {
        "split": split,
        "capacity": CAPACITY,
        "belady_min_oracle": {
            "mean_hit_ratio": belady_mean,
            "per_regime": belady_per_regime,
        },
        "baselines": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run classic cache eviction baselines.")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    report = run_split(args.split)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"=== Classic Baselines ({args.split} split, C={CAPACITY}) ===")
    oracle = report["belady_min_oracle"]
    print(
        f"{'Belady MIN (Offline Oracle)':38s} | mean={oracle['mean_hit_ratio']:.4f} | "
        + " ".join(f"{r[:5]}={oracle['per_regime'][r]:.4f}" for r in REGIMES)
    )
    print("-" * 120)
    for b in report["baselines"]:
        pr = b["per_regime"]
        print(
            f"{b['name']:38s} | mean={b['mean_hit_ratio']:.4f} | "
            + " ".join(f"{r[:5]}={pr[r]:.4f}" for r in REGIMES)
            + f" | lat={b['latency_us_per_op']:.2f}us | slots={b['max_tracked_entries']}"
        )


if __name__ == "__main__":
    main()
