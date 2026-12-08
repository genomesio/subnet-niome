"""Load SV VCFs into light records with truvari-equivalent type/size/boundary semantics."""
from __future__ import annotations

import re
from dataclasses import dataclass

import pysam

pysam.set_verbosity(0)

SYMBOLIC = re.compile(r"^<([A-Z]+)")


class InvalidVCF(Exception):
    pass


@dataclass
class SV:
    chrom: str
    start: int          # 0-based (pysam record.start)
    end: int            # pysam record.stop (uses INFO/END when present)
    svtype: str         # DEL INS DUP INV BND UNK ...
    size: int
    gt_count: int       # number of alleles == 1 (truvari gt_match semantics)
    passed: bool
    rid: int = -1       # index in the source file
    window: int = -1

    @property
    def mtype(self):
        return "INS" if self.svtype == "DUP" else self.svtype

    def boundaries(self, ins_inflate=False):
        if ins_inflate and self.mtype == "INS":
            return self.start - self.size // 2, self.end + self.size // 2
        return self.start, self.end


_RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(s):
    return s.translate(_RC)[::-1].upper()


def _svtype(rec, alt):
    if alt is not None and ("[" in alt or "]" in alt):
        return "BND"
    t = rec.info.get("SVTYPE") if "SVTYPE" in rec.header.info else None
    if isinstance(t, (tuple, list)):
        t = t[0] if t else None
    if t:
        t = str(t).split(":")[0].upper()
        return {"CNV": "UNK", "TRA": "BND"}.get(t, t)
    if alt is not None and not alt.startswith("<"):
        d = len(alt) - len(rec.ref)
        if d == 0 and len(alt) > 2 and _revcomp(alt[1:]) == rec.ref[1:].upper() and alt[0].upper() == rec.ref[0].upper():
            return "INV"   # explicit inversion: anchor base + reverse-complemented span
        return "INS" if d > 0 else "DEL" if d < 0 else "UNK"
    if alt:
        m = SYMBOLIC.match(alt)
        if m:
            return m.group(1)
    return "UNK"


def _size(rec, alt, start, end):
    if "SVLEN" in rec.header.info:
        v = rec.info.get("SVLEN")
        if isinstance(v, (tuple, list)):
            v = v[0] if v else None
        if v is not None:
            try:
                return abs(int(v))
            except (TypeError, ValueError):
                pass
    if alt is not None and alt.startswith("<"):
        return end - start
    r, a = len(rec.ref), len(alt or "")
    if r == a:
        return 0 if r == 1 else r - 1   # explicit inversion: span without the anchor base
    return abs(r - a)


def load_vcf(path, sample=0, max_records=None, chroms=None) -> list[SV]:
    """Parse a VCF/BCF. Multi-allelic records are split per ALT (each keeps the record's GT count
    for that allele index). Raises InvalidVCF on unreadable input or too many records."""
    out: list[SV] = []
    try:
        vf = pysam.VariantFile(path)
    except Exception as e:  # noqa: BLE001
        raise InvalidVCF(f"cannot open VCF: {e}") from e
    try:
        has_sample = len(vf.header.samples) > 0
        for i, rec in enumerate(vf):
            if max_records and i >= max_records:
                raise InvalidVCF(f"more than {max_records} records")
            if chroms is not None and rec.chrom not in chroms:
                continue
            alts = rec.alts
            if not alts or alts[0] in ("*", "."):
                continue
            filt = list(rec.filter.keys())
            passed = len(filt) == 0 or "PASS" in filt
            gt = None
            if has_sample:
                try:
                    gt = rec.samples[sample].get("GT")
                except (KeyError, IndexError, TypeError):
                    gt = None
            for ai, alt in enumerate(alts, start=1):
                if alt in ("*", "."):
                    continue
                t = _svtype(rec, alt)
                start, end = rec.start, rec.stop
                size = _size(rec, alt, start, end)
                cnt = sum(1 for g in (gt or ()) if g == ai) if len(alts) > 1 else \
                    sum(1 for g in (gt or ()) if g == 1)
                out.append(SV(rec.chrom, start, end, t, size, cnt, passed, rid=i))
    except InvalidVCF:
        raise
    except Exception as e:  # noqa: BLE001
        raise InvalidVCF(f"malformed VCF: {e}") from e
    finally:
        vf.close()
    return out
