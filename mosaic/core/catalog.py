"""Deep-sky catalogue (OpenNGC, CC-BY-SA-4.0; see mosaic/data/OPENNGC.md): lookup by name.

Accepts "M42", "m 42", "NGC 1976", "ngc1976", "IC434", "IC 434" and common names ("orion").
Coordinates are J2000 degrees.
"""
from __future__ import annotations

import csv
import functools
import re
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "openngc.csv"
TYPES = {"*": "star", "**": "double star", "*Ass": "association", "OCl": "open cluster", "GCl": "globular cluster",
         "Cl+N": "cluster + nebula", "G": "galaxy", "GPair": "galaxy pair", "GTrpl": "galaxy triplet",
         "GGroup": "galaxy group", "PN": "planetary nebula", "HII": "HII region", "DrkN": "dark nebula",
         "EmN": "emission nebula", "Neb": "nebula", "RfN": "reflection nebula", "SNR": "supernova remnant",
         "Nova": "nova", "Other": "other"}


@dataclass(frozen=True)
class DSO:
    name: str          # "NGC1976"
    messier: str       # "M42" or ""
    type: str
    ra: float
    dec: float
    mag: float | None
    maj: float | None  # arcmin
    min: float | None
    pa: float | None
    common: str

    @property
    def label(self):
        ids = " / ".join(x for x in (self.messier, _pretty(self.name)) if x)
        first_common = self.common.split(",")[0] if self.common else ""
        return f"{ids}  {first_common}".strip()

    @property
    def type_name(self):
        return TYPES.get(self.type, self.type)


def _pretty(name):
    m = re.match(r"^(NGC|IC)0*(\d+)(.*)$", name)
    return f"{m.group(1)} {m.group(2)}{m.group(3)}" if m else name


def _f(v):
    return float(v) if v else None


@functools.lru_cache(maxsize=1)
def load(path: Path = DATA):
    with open(path, newline="", encoding="utf-8") as f:
        return [DSO(r["name"], r["messier"], r["type"], float(r["ra"]), float(r["dec"]), _f(r["mag"]), _f(r["maj"]),
                    _f(r["min"]), _f(r["pa"]), r["common"]) for r in csv.DictReader(f, delimiter=";")]


@functools.lru_cache(maxsize=1)
def _index():
    idx = {}
    for o in load():
        idx.setdefault(_key(o.name), o)
        if o.messier:
            idx[_key(o.messier)] = o
    return idx


def _key(text: str) -> str:
    t = re.sub(r"[\s_]+", "", text.upper())
    m = re.match(r"^(NGC|IC|M|MEL|CR)0*(\d+)([A-Z]?)$", t)
    if m:
        return f"{m.group(1)}{int(m.group(2))}{m.group(3)}"
    return t


def lookup(text: str) -> DSO | None:
    """Exact designation (M/NGC/IC/Mel/Cr), else a unique common-name match."""
    o = _index().get(_key(text))
    if o is not None:
        return o
    hits = search(text, limit=2)
    return hits[0] if len(hits) == 1 else None


def search(text: str, limit=20):
    """Designation prefix or common-name substring, Messier and bright objects first."""
    q = text.strip().lower()
    if not q:
        return []
    k = _key(text)
    exact = _index().get(k)
    out = [exact] if exact else []
    for o in load():
        if o is exact:
            continue
        if _key(o.name).startswith(k) or (o.messier and _key(o.messier).startswith(k)) or q in o.common.lower():
            out.append(o)
    out[1 if exact else 0:] = sorted(out[1 if exact else 0:],
                                     key=lambda o: (not o.messier, o.mag if o.mag is not None else 99))
    return out[:limit]
