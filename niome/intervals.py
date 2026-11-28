"""Minimal sorted-interval sets (half-open, 0-based) keyed by chromosome."""
from __future__ import annotations

import bisect
import gzip
from collections import defaultdict


def _open(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


class Intervals:
    def __init__(self):
        self._raw = defaultdict(list)
        self._starts = {}
        self._ends = {}

    @classmethod
    def from_list(cls, items):
        iv = cls()
        for c, s, e in items:
            iv.add(c, s, e)
        return iv.finalize()

    @classmethod
    def read_bed(cls, path, chroms=None):
        iv = cls()
        with _open(path) as fh:
            for line in fh:
                if line.startswith(("#", "track", "browser")) or not line.strip():
                    continue
                f = line.split("\t", 3)
                if chroms is not None and f[0] not in chroms:
                    continue
                iv.add(f[0], int(f[1]), int(f[2]))
        return iv.finalize()

    def add(self, chrom, start, end):
        if end > start:
            self._raw[chrom].append((start, end))

    def finalize(self):
        for c, lst in self._raw.items():
            lst.sort()
            merged = []
            for s, e in lst:
                if merged and s <= merged[-1][1]:
                    if e > merged[-1][1]:
                        merged[-1][1] = e
                else:
                    merged.append([s, e])
            self._starts[c] = [m[0] for m in merged]
            self._ends[c] = [m[1] for m in merged]
        self._raw = defaultdict(list)
        return self

    def chroms(self):
        return list(self._starts)

    def items(self):
        for c in self._starts:
            for s, e in zip(self._starts[c], self._ends[c]):
                yield c, s, e

    def total(self):
        return sum(e - s for _, s, e in self.items())

    def overlaps(self, chrom, start, end):
        """Any overlap with [start, end); zero-length queries are treated as [start, start+1)."""
        st = self._starts.get(chrom)
        if not st:
            return False
        end = max(end, start + 1)
        i = bisect.bisect_left(st, end) - 1
        return i >= 0 and self._ends[chrom][i] > start

    def overlap_bp(self, chrom, start, end):
        st = self._starts.get(chrom)
        if not st:
            return 0
        en = self._ends[chrom]
        i = max(0, bisect.bisect_right(st, start) - 1)
        tot = 0
        while i < len(st) and st[i] < end:
            tot += max(0, min(en[i], end) - max(st[i], start))
            i += 1
        return tot

    def contains(self, chrom, pos):
        """True if pos (0-based) lies inside one interval."""
        st = self._starts.get(chrom)
        if not st:
            return False
        i = bisect.bisect_right(st, pos) - 1
        return i >= 0 and pos < self._ends[chrom][i]

    def containing(self, chrom, pos):
        st = self._starts.get(chrom)
        if not st:
            return None
        i = bisect.bisect_right(st, pos) - 1
        if i >= 0 and pos < self._ends[chrom][i]:
            return i
        return None

    def same_region(self, chrom, a, b):
        """Both positions inside the same interval (truvari 'includebed' semantics)."""
        i = self.containing(chrom, a)
        return i is not None and i == self.containing(chrom, b)

    def write_bed(self, path):
        with open(path, "w") as fh:
            for c, s, e in self.items():
                fh.write(f"{c}\t{s}\t{e}\n")
