"""Track A (sys_heuristic_eng): Lazy-Decay Adaptive S3-FIFO (LDA-S3FIFO).

Pure-stdlib O(1) structural cache eviction policy (no frequency sketch):
- Bounded metadata (<= 3 * capacity tracked entries: small + main <= C,
  g_small <= C, g_main <= C).
- Uses an adaptive probation queue (`small`), a 2-bit lazy-decay Clock-FIFO
  protected queue (`main`, bit-packed `(epoch << 2) | freq`), and isolated
  cold/warm ghost FIFOs (`g_small`, `g_main`).
- Differential activity-clock decay is scan-immune (cold misses advance clock 0)
  and non-stripping cold-ghost probes pin looping sets near Belady MIN.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterator


class _DualKeyView:
    __slots__ = ("_a", "_b")

    def __init__(self, a: OrderedDict[int, int], b: OrderedDict[int, int]) -> None:
        self._a = a
        self._b = b

    def __contains__(self, key: object) -> bool:
        return key in self._a or key in self._b

    def __len__(self) -> int:
        return len(self._a) + len(self._b)

    def __iter__(self) -> Iterator[int]:
        yield from self._a
        yield from self._b


class CachePolicy:
    """Lazy-Decay Adaptive S3-FIFO (LDA-S3FIFO) O(1) structural cache policy."""

    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, int(capacity))
        self.min_small = max(2, self.capacity // 128)
        self.max_small = max(self.min_small + 4, self.capacity // 12)
        self.small_cap = max(self.min_small, self.capacity // 16)
        self.ghost_cap = self.capacity

        self.small: OrderedDict[int, int] = OrderedDict()
        self.main: OrderedDict[int, int] = OrderedDict()
        self.g_small: OrderedDict[int, None] = OrderedDict()
        self.g_main: OrderedDict[int, int] = OrderedDict()

        self._epoch = 0
        self._activity = 0
        self._epoch_span = max(256, self.capacity * 5)
        self._e_small_hits = 0
        self._e_main_hits = 0

    def keys(self) -> Any:
        return _DualKeyView(self.small, self.main)

    def _tick(self, weight: int) -> None:
        self._activity += weight
        if self._activity >= self._epoch_span:
            self._activity -= self._epoch_span
            self._epoch += 1
            if self._e_small_hits * 16 > self._e_main_hits + 12:
                self.small_cap = min(self.max_small, self.small_cap + 2)
            elif self._e_small_hits == 0 or self._e_small_hits * 28 < self._e_main_hits:
                self.small_cap = max(self.min_small, self.small_cap - 2)
            self._e_small_hits = 0
            self._e_main_hits = 0

    def _put_g_small(self, key: int) -> None:
        self.g_small.pop(key, None)
        self.g_small[key] = None
        if len(self.g_small) > self.ghost_cap:
            self.g_small.popitem(last=False)

    def _put_g_main(self, key: int) -> None:
        prev = self.g_main.pop(key, 0)
        self.g_main[key] = prev + 1 if prev < 3 else 3
        if len(self.g_main) > self.ghost_cap:
            self.g_main.popitem(last=False)

    def _evict_main(self) -> None:
        main = self.main
        ep = self._epoch
        while main:
            k, packed = main.popitem(last=False)
            age = ep - (packed >> 2)
            eff = (packed & 3) if age <= 0 else (0 if age >= 2 else (packed & 3) >> 1)
            if eff <= 0:
                self._put_g_main(k)
                return
            main[k] = (ep << 2) | (eff - 1)

    def _try_evict_main_cold(self, probes: int = 4) -> bool:
        main = self.main
        n = len(main)
        if n == 0:
            return False
        ep = self._epoch
        for _ in range(probes if probes < n else n):
            k, packed = main.popitem(last=False)
            age = ep - (packed >> 2)
            eff = (packed & 3) if age <= 0 else (0 if age >= 2 else (packed & 3) >> 1)
            if eff <= 0:
                self._put_g_main(k)
                return True
            main[k] = packed
        return False

    def _evict_small(self) -> None:
        small = self.small
        main = self.main
        ep = self._epoch
        main_cap = self.capacity - self.small_cap
        while small:
            k, freq = small.popitem(last=False)
            if freq > 0:
                if len(main) >= main_cap and main:
                    self._evict_main()
                main[k] = (ep << 2) | (1 if freq >= 2 else 0)
                if len(small) + len(main) < self.capacity:
                    return
            else:
                self._put_g_small(k)
                return

    def access(self, key: int) -> bool:
        small = self.small
        main = self.main

        packed = main.get(key)
        if packed is not None:
            self._e_main_hits += 1
            self._tick(1)
            ep = self._epoch
            age = ep - (packed >> 2)
            eff = (packed & 3) if age <= 0 else (0 if age >= 2 else (packed & 3) >> 1)
            main[key] = (ep << 2) | (eff + 1 if eff < 3 else 3)
            return True

        sf = small.get(key)
        if sf is not None:
            self._e_small_hits += 1
            self._tick(14)
            if sf < 3:
                small[key] = sf + 1
            return True

        if len(small) + len(main) < self.capacity:
            if len(main) < self.capacity - self.min_small:
                main[key] = (self._epoch << 2) | 1
            else:
                small[key] = 0
            return False

        gm = self.g_main.pop(key, 0)
        if gm > 0:
            self._tick(2)
            main_cap = self.capacity - self.small_cap
            while len(small) + len(main) >= self.capacity:
                if len(main) >= main_cap or not small:
                    self._evict_main()
                else:
                    self._evict_small()
            if len(main) >= main_cap and main:
                self._evict_main()
            main[key] = (self._epoch << 2) | (1 if gm >= 2 else 0)
            return False

        if key in self.g_small:
            del self.g_small[key]
            self._tick(1)
            if len(small) > self.small_cap:
                self._evict_small()
                if len(small) + len(main) < self.capacity:
                    main[key] = self._epoch << 2
                    return False
            if self._try_evict_main_cold(4):
                main[key] = self._epoch << 2
                return False
            while len(small) + len(main) >= self.capacity:
                if small:
                    self._evict_small()
                else:
                    self._evict_main()
            small[key] = 0
            return False

        while len(small) + len(main) >= self.capacity:
            if len(small) >= self.small_cap and small:
                self._evict_small()
            elif self._try_evict_main_cold(1):
                break
            elif small:
                self._evict_small()
            else:
                self._evict_main()
        small[key] = 0
        return False
