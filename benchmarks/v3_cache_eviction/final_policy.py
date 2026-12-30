"""Final Hybrid (auto_researcher): Regret-Guided HeavyKeeper-Ghost (RHG-Cache).

Fuses Track A (reuse-distance ghost + adaptive burst window) and Track B
(4-way HeavyKeeper sketch + exact O(1) min-freq buckets) within <= 4*C slots.
"""

from __future__ import annotations

import array
from collections import OrderedDict
from typing import Any, Iterator


class _KeysView:
    __slots__ = ("_a", "_b")

    def __init__(self, a: OrderedDict[int, None], b: dict[int, int]) -> None:
        self._a, self._b = a, b

    def __contains__(self, key: object) -> bool:
        return key in self._a or key in self._b

    def __len__(self) -> int:
        return len(self._a) + len(self._b)

    def __iter__(self) -> Iterator[int]:
        yield from self._a
        yield from self._b


class CachePolicy:
    """Regret-Guided HeavyKeeper-Ghost (RHG-Cache) O(1) hybrid eviction policy."""

    def __init__(self, capacity: int) -> None:
        c = max(1, int(capacity))
        self.cap, self.g_cap = c, c
        self.max_w, self.w_cap = max(8, c // 8), max(4, c // 32)
        self.b_dist = max(16, (c * 3) // 16)
        self.win: OrderedDict[int, None] = OrderedDict()
        self._cache: dict[int, int] = {}
        self._bks: list[OrderedDict[int, None]] = [OrderedDict() for _ in range(32)]
        self._min_b = 0
        self._ghost: OrderedDict[int, int] = OrderedDict()
        ns = 1
        while ns * 4 < c * 2:
            ns <<= 1
        if ns * 4 > c * 2:
            ns >>= 1
        self._smask = max(1, ns) - 1
        self._hh = array.array("I", [0] * (max(1, ns) * 4))
        self._ops = self._wops = self._cd = 0
        self._mh = self._rh = self._wh = self._sh = 0
        self._m0 = self._m1 = self._m2 = self._m3 = 64
        self._r0 = self._r1 = self._r2 = self._r3 = 0

    def keys(self) -> Any:
        return _KeysView(self.win, self._cache)

    def _hh_inc(self, key: int, inc: int = 1) -> int:
        hh = self._hh
        h = (key * 0x9E3779B1) & 0xFFFFFFFF
        s = (h & self._smask) << 2
        fp = ((h >> 8) ^ (key * 0x85EBCA6B)) & 0xFFFFFF or 1
        emp, mi, mc = -1, s, 256
        for i in range(s, s + 4):
            v = hh[i]
            if v == 0:
                if emp == -1:
                    emp = i
            elif (v >> 8) == fp:
                c = min(255, (v & 0xFF) + inc)
                hh[i] = (fp << 8) | c
                return c
            else:
                c = v & 0xFF
                if c < mc:
                    mc, mi = c, i
        if emp != -1:
            hh[emp] = (fp << 8) | inc
            return inc
        if mc <= 1:
            hh[mi] = (fp << 8) | inc
            return inc
        if (self._ops & 3) == 0:
            hh[mi] = (hh[mi] & 0xFFFFFF00) | (mc - 1)
        return inc

    def _put_g(self, key: int) -> None:
        g = self._ghost
        g.pop(key, None)
        g[key] = self._ops
        if len(g) > self.g_cap:
            g.popitem(last=False)

    def _ins(self, key: int, c: int) -> None:
        b = c if c <= 16 else min(31, 16 + ((c - 16) >> 3))
        self._cache[key] = (c << 5) | b
        self._bks[b][key] = None
        if b < self._min_b or len(self._cache) == 1:
            self._min_b = b

    def _peek(self) -> int:
        b, bks = self._min_b, self._bks
        while b < 32 and not bks[b]:
            b += 1
        self._min_b = b if b < 32 else 0
        return b

    def _pop(self) -> int:
        b = self._peek()
        vic, _ = self._bks[b].popitem(last=False)
        del self._cache[vic]
        if not self._bks[b]:
            while b < 32 and not self._bks[b]:
                b += 1
            self._min_b = b if b < 32 else 0
        return vic

    def _decay(self, shift: int) -> None:
        hh = self._hh
        for i in range(len(hh)):
            v = hh[i]
            if v:
                nc = (v & 0xFF) >> shift
                hh[i] = ((v & 0xFFFFFF00) | nc) if nc else 0
        nbks: list[OrderedDict[int, None]] = [OrderedDict() for _ in range(32)]
        cache, mb = self._cache, 31
        for bk in self._bks:
            for x in bk:
                nc = (cache[x] >> 5) >> shift
                nb = nc if nc <= 16 else min(31, 16 + ((nc - 16) >> 3))
                cache[x] = (nc << 5) | nb
                nbks[nb][x] = None
                if nb < mb:
                    mb = nb
        self._bks, self._min_b = nbks, mb if cache else 0

    def access(self, key: int) -> bool:
        self._ops += 1
        self._wops += 1
        if self._wops >= 64:
            self._wops = 0
            bsig = self._wh + self._sh
            self._m0, self._m1, self._m2, self._m3 = self._m1, self._m2, self._m3, self._mh
            self._r0, self._r1, self._r2, self._r3 = self._r1, self._r2, self._r3, self._rh + self._wh
            tmh = self._m0 + self._m1 + self._m2 + self._m3
            trh = self._r0 + self._r1 + self._r2 + self._r3
            if self._ops > self.cap * 2 and trh >= 24 and trh * 3 > tmh:
                self._decay(8)
                self._cd = self.cap
                self.w_cap = self.max_w
                self._m0 = self._m1 = self._m2 = self._m3 = 64
                self._r0 = self._r1 = self._r2 = self._r3 = 0
            elif bsig >= 2:
                self.w_cap = min(self.max_w, self.w_cap + 3)
            elif bsig == 0 and self.w_cap > 0:
                self.w_cap = max(0, self.w_cap - 1)
            self._mh = self._rh = self._wh = self._sh = 0

        if self._cd > 0:
            self._cd -= 1

        cache, win = self._cache, self.win
        pk = cache.get(key)
        if pk is not None:
            self._mh += 1
            oc, ob = pk >> 5, pk & 31
            nc = self._hh_inc(key, 1)
            if nc <= oc:
                nc = min(255, oc + 1)
            nb = nc if nc <= 16 else min(31, 16 + ((nc - 16) >> 3))
            del self._bks[ob][key]
            cache[key] = (nc << 5) | nb
            self._bks[nb][key] = None
            if ob == self._min_b and not self._bks[ob]:
                self._min_b = nb
            return True

        if key in win:
            self._wh += 1
            del win[key]
            c = self._hh_inc(key, 2)
            if len(cache) + len(win) < self.cap:
                self._ins(key, c)
                return True
            vc = cache[next(iter(self._bks[self._peek()]))] >> 5
            if c >= vc or vc <= 1 or self._cd > 0:
                self._put_g(self._pop())
                self._ins(key, c)
            else:
                win[key] = None
            return True

        ts = self._ghost.pop(key, None)
        if ts is not None:
            self._rh += 1
            if (self._ops - ts) <= self.b_dist:
                self._sh += 1
        c = self._hh_inc(key, 1)

        if len(cache) + len(win) < self.cap:
            if len(cache) < self.cap - self.w_cap:
                self._ins(key, c)
            else:
                win[key] = None
            return False

        while len(win) > self.w_cap:
            wk, _ = win.popitem(last=False)
            self._ins(wk, 1)

        vc = cache[next(iter(self._bks[self._peek()]))] >> 5
        if c > vc or vc == 0 or (self._cd > 0 and c >= vc):
            self._put_g(self._pop())
            self._ins(key, c)
            return False

        if self.w_cap > 0:
            if len(win) >= self.w_cap:
                wk, _ = win.popitem(last=False)
                self._put_g(wk)
            else:
                self._put_g(self._pop())
            win[key] = None
            return False

        self._put_g(key)
        return False
