"""Session library: what was captured, per night / target / frame type, and how good it is.

Layout (core/storage.py): <root>/<night>/<target or "calibration">/<TYPE>/*.fits.

* A scan reads only FITS headers. Headers are cached in `<root>/.mosaic-library.sqlite`, keyed by
  the path relative to the root and validated by file size and mtime, so a re-scan of unchanged
  files costs one stat() each.
* Per-frame metrics (background, noise, star count, HFR, FWHM, eccentricity) are computed only
  when asked for (`measure()`, `ensure_metrics()`) and cached the same way. `measure()` runs them
  in worker processes: parts of the analysis are Python loops that would hold the GIL against
  the GUI if they ran in a thread. The processes are started with "spawn", which re-imports the
  main module in each worker: a script that calls `measure()` with workers > 0 needs the
  `if __name__ == "__main__":` guard (the `mosaic` entry point has it).
* Grading flags outliers per (night, target, type) group with a reason; the user's decision
  ("accept" / "reject") overrides it. Both are metadata in the cache: this module never moves,
  renames or deletes image files.
* `attach()` follows the Sequencer (`sequence.saved`) and adds new frames as they are written.

Events (see docs/ARCHITECTURE.md): `library.scanned`, `library.changed`, `library.progress`.
"""
from __future__ import annotations

import collections
import datetime as _dt
import json
import logging
import multiprocessing
import os
import queue
import sqlite3
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from qhy178 import analysis

from .fitsio import read_fits, read_fits_header

log = logging.getLogger("mosaic")

CACHE_NAME = ".mosaic-library.sqlite"
FITS_SUFFIXES = (".fits", ".fit", ".fts")
HEADER_KEYS = ("DATE-OBS", "EXPTIME", "GAIN", "OFFSET", "BITDEPTH", "XBINNING", "NAXIS1", "NAXIS2",
               "BITPIX", "OBJECT", "IMAGETYP", "FRAMETYP", "FILTER")
METRICS_VERSION = 1          # bump when the metrics change meaning: cached ones are recomputed
STAR_COUNT_CAP = 2000        # star counting stops here (find_stars max_stars)
STARS_MEASURED = 25          # brightest unsaturated stars measured for HFR / FWHM / eccentricity
DECISIONS = (None, "accept", "reject")


def default_workers():
    """Worker processes for metrics: half the cores, 1..4 (the capture machine has other work)."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


# --- metrics (run in worker processes: module-level and picklable) ------------------------------
def _median(values):
    v = [x for x in values if x is not None and x == x]
    return float(np.median(v)) if v else None


def star_eccentricity(img, star, iterations=6):
    """Eccentricity sqrt(1 - b^2 / a^2) of one star from Gaussian-windowed second moments.

    The window is a circular Gaussian of variance W = s^2 with s from the star's HFR
    (HFR = FWHM / 2 for a Gaussian), re-centred on the windowed centroid. For a Gaussian star of
    covariance C the windowed moments are M = (C^-1 + W^-1)^-1, so C = (M^-1 - W^-1)^-1; then the
    pixel integration (1/12 px^2 per axis) is removed and a^2, b^2 are the eigenvalues of C.
    Exact for Gaussian stars; for other profiles it is an approximation. Returns None when the
    box leaves the image or the moments are not positive definite (noise-dominated).
    """
    if not star.hfr > 0:
        return None
    sw2 = (max(star.hfr, 0.5) * 2.0 / analysis.SIGMA_TO_FWHM) ** 2
    half = int(np.ceil(4.0 * np.sqrt(sw2))) + 2
    h, w = img.shape
    ix, iy = int(round(star.x)), int(round(star.y))
    if ix - half < 0 or iy - half < 0 or ix + half >= w or iy + half >= h:
        return None
    box = img[iy - half:iy + half + 1, ix - half:ix + half + 1].astype(np.float64) - star.bg
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float64)
    cx, cy = star.x - ix, star.y - iy
    for i in range(iterations + 1):
        dx, dy = xx - cx, yy - cy
        f = box * np.exp(-(dx * dx + dy * dy) / (2.0 * sw2))
        s = f.sum()
        if not s > 0:
            return None
        mx, my = (f * dx).sum() / s, (f * dy).sum() / s
        if i == iterations or (abs(mx) < 1e-3 and abs(my) < 1e-3):
            break
        cx, cy = cx + mx, cy + my
    m = np.array([[(f * dx * dx).sum() / s - mx * mx, (f * dx * dy).sum() / s - mx * my],
                  [(f * dx * dy).sum() / s - mx * my, (f * dy * dy).sum() / s - my * my]])
    try:
        p = np.linalg.inv(m) - np.eye(2) / sw2
        if np.linalg.det(p) <= 0 or p[0, 0] <= 0:
            return None
        c = np.linalg.inv(p) - np.eye(2) / 12.0
    except np.linalg.LinAlgError:
        return None
    lo, hi = np.linalg.eigvalsh(c)
    if not lo > 0:
        return None
    return float(np.sqrt(1.0 - lo / hi))


def measure_image(img):
    """Quality metrics of one frame (dict, JSON-serialisable; None where not measurable).

    bg, noise: `analysis.background` (median and 1.4826 * MAD of a strided sample).
    stars: candidates of `analysis.find_stars` at 5 sigma (hot pixels rejected, saturated stars
      counted), capped at STAR_COUNT_CAP (`stars_capped`).
    hfr, fwhm, ecc: medians over the STARS_MEASURED brightest unsaturated stars with SNR >= 20
      (`analysis.measure_field` with the Gaussian fit for FWHM; `star_eccentricity`).
    """
    t0 = time.perf_counter()
    bg, noise = analysis.background(img)
    sat = analysis.saturation_level(img.dtype) if img.dtype.kind == "u" else None
    count = len(analysis.find_stars(img, bg, noise, k=5.0, border=10, max_stars=STAR_COUNT_CAP))
    stars = analysis.measure_field(img, n=STARS_MEASURED, bg=bg, noise=noise, saturation=sat, fit=True)
    return {"bg": float(bg), "noise": float(noise), "stars": int(count), "stars_capped": count >= STAR_COUNT_CAP,
            "measured": len(stars), "hfr": _median([s.hfr for s in stars]),
            "fwhm": _median([s.fwhm for s in stars]),
            "ecc": _median([star_eccentricity(img, s) for s in stars]),
            "ms": round((time.perf_counter() - t0) * 1000, 1)}


def measure_file(path):
    """measure_image() of a FITS file; {"error": ...} if it cannot be read."""
    try:
        img, _hdr = read_fits(path)
        if img.ndim != 2:
            raise ValueError("not a 2-D image")
        return measure_image(img)
    except Exception as e:   # noqa: BLE001 - a bad file is a result, not a crash
        return {"error": f"{type(e).__name__}: {e}"}


# --- grading -------------------------------------------------------------------------------------
@dataclass
class GradingParams:
    k: float = 3.0                   # HFR / background / eccentricity limit: median + k * sigma
    min_star_fraction: float = 0.5   # flag star counts below this fraction of the median
    min_frames: int = 5              # fewer measured frames in a group: no statistical flags
    hfr_rel_floor: float = 0.05      # sigma of the HFR is taken as at least this fraction of the median
    ecc_floor: float = 0.6           # eccentricities below this are never flagged


def _robust(values):
    a = np.asarray(values, dtype=np.float64)
    med = float(np.median(a))
    return med, 1.4826 * float(np.median(np.abs(a - med)))


def grade(frames, params=None):
    """Automatic flags {path: [reason, ...]} for frames of ONE group (same night/target/type).

    Every frame: unreadable header or metrics. LIGHT frames, when at least `min_frames` have
    metrics, are compared with the group's robust statistics (median, sigma = 1.4826 * MAD):
      * HFR > median + k * max(sigma, hfr_rel_floor * median)
      * star count < min_star_fraction * median
      * background > median + k * max(sigma, median frame noise): a jump up (clouds, light,
        dawn); a lower background alone never makes a frame worse
      * eccentricity > max(median + k * sigma, ecc_floor)
      * no measurable star while the group median has some
    Other frame types get no statistical flags (star metrics mean nothing on calibration frames).
    """
    p = params or GradingParams()
    out = {f.path: [] for f in frames}
    for f in frames:
        if f.error:
            out[f.path].append(f"unreadable: {f.error}")
        elif f.metrics and f.metrics.get("error"):
            out[f.path].append(f"not measurable: {f.metrics['error']}")
    good = [f for f in frames if f.frame_type == "LIGHT" and not f.error and f.metrics and not f.metrics.get("error")]
    if len(good) < max(p.min_frames, 1):
        return out

    def col(name):
        return [(f, f.metrics.get(name)) for f in good if f.metrics.get(name) is not None]

    hfr = col("hfr")
    if len(hfr) >= p.min_frames:
        med, sig = _robust([v for _, v in hfr])
        lim = med + p.k * max(sig, p.hfr_rel_floor * med)
        for f, v in hfr:
            if v > lim:
                out[f.path].append(f"HFR {v:.2f} > {lim:.2f} px (median {med:.2f})")
    med_stars = float(np.median([f.metrics.get("stars", 0) for f in good]))
    for f in good:
        n = f.metrics.get("stars", 0)
        if n < p.min_star_fraction * med_stars:
            out[f.path].append(f"{n} stars < {p.min_star_fraction:.0%} of median {med_stars:.0f}")
        elif f.metrics.get("hfr") is None and hfr:
            out[f.path].append("no measurable star")
    bg = col("bg")
    med, sig = _robust([v for _, v in bg])
    noise = float(np.median([f.metrics.get("noise") or 0.0 for f in good]))
    lim = med + p.k * max(sig, noise)
    for f, v in bg:
        if v > lim:
            out[f.path].append(f"background {v:.0f} > {lim:.0f} (median {med:.0f})")
    ecc = col("ecc")
    if len(ecc) >= p.min_frames:
        med, sig = _robust([v for _, v in ecc])
        lim = max(med + p.k * sig, p.ecc_floor)
        for f, v in ecc:
            if v > lim:
                out[f.path].append(f"eccentricity {v:.2f} > {lim:.2f} (median {med:.2f})")
    return out


# --- frames ----------------------------------------------------------------------------------------
def _parse_time(value):
    """DATE-OBS (UTC, as written by qhy178.io.fits_header) -> Unix time, or None."""
    if not isinstance(value, str) or not value:
        return None
    try:
        t = _dt.datetime.fromisoformat(value.strip().rstrip("Z"))
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=_dt.timezone.utc)
    return t.timestamp()


@dataclass(eq=False)
class FrameInfo:
    path: str                    # absolute
    rel: str                     # relative to the library root, "/"-separated
    night: str
    target: str                  # folder name ("calibration" for darks and bias)
    frame_type: str
    size: int
    mtime_ns: int
    header: dict = field(default_factory=dict)
    error: str | None = None     # header unreadable or file truncated
    metrics: dict | None = None
    decision: str | None = None  # the user's: "accept", "reject" or None (automatic)
    flags: list = field(default_factory=list)   # automatic grading reasons
    time: float = 0.0            # Unix time: DATE-OBS, else the file's mtime

    def __post_init__(self):
        self.time = _parse_time(self.header.get("DATE-OBS")) or self.mtime_ns / 1e9

    @property
    def key(self):
        return (self.night, self.target, self.frame_type)

    @property
    def rejected(self):
        return self.decision == "reject" or (self.decision is None and bool(self.flags))

    @property
    def status(self):
        """"rejected" / "accepted" (the user's), "flagged" / "ok" (automatic)."""
        if self.decision == "reject":
            return "rejected"
        if self.decision == "accept":
            return "accepted"
        return "flagged" if self.flags else "ok"

    @property
    def exposure_s(self):
        return self.header.get("EXPTIME")

    @property
    def gain(self):
        return self.header.get("GAIN")

    @property
    def stamp(self):
        return (self.size, self.mtime_ns)


def _read_info(path, size):
    """(header subset, error) of a FITS file: only the header blocks are read."""
    try:
        hdr, off, n = read_fits_header(path)
    except (OSError, ValueError, KeyError) as e:
        return {}, f"{type(e).__name__}: {e}"
    sub = {k: hdr[k] for k in HEADER_KEYS if k in hdr}
    if size < off + n:
        return sub, f"truncated: {max(size - off, 0)} of {n} data bytes"
    return sub, None


def _walk(root: Path):
    """(rel, night, target, type, abs path, size, mtime_ns) of every FITS file at depth 4."""
    def dirs(p):
        try:
            with os.scandir(p) as it:
                return sorted((e for e in it if e.is_dir() and not e.name.startswith(".")), key=lambda e: e.name)
        except OSError:
            return []
    for night in dirs(root):
        for target in dirs(night.path):
            for ftype in dirs(target.path):
                try:
                    with os.scandir(ftype.path) as it:
                        entries = [e for e in it if e.name.lower().endswith(FITS_SUFFIXES) and e.is_file()]
                except OSError:
                    continue
                for e in entries:
                    try:
                        st = e.stat()
                    except OSError:
                        continue
                    yield (f"{night.name}/{target.name}/{ftype.name}/{e.name}", night.name, target.name,
                           ftype.name, e.path, st.st_size, st.st_mtime_ns)


# --- cache ----------------------------------------------------------------------------------------
class _Cache:
    """sqlite file under the root (in memory if the root is not writable). Callers hold the lock."""
    SCHEMA = 1

    def __init__(self, root: Path):
        self.persistent = True
        try:
            self.db = self._open(str(root / CACHE_NAME))
        except sqlite3.Error as e:
            log.warning("library cache not writable under %s (%s): keeping it in memory", root, e)
            self.persistent = False
            self.db = self._open(":memory:")

    def _open(self, where):
        db = sqlite3.connect(where, check_same_thread=False, timeout=5)
        if where != ":memory:":
            db.execute("PRAGMA journal_mode=WAL")       # cheap commits while capturing
            db.execute("PRAGMA synchronous=NORMAL")
        db.execute("""CREATE TABLE IF NOT EXISTS frames (rel TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER,
                      header TEXT, error TEXT, metrics TEXT, metrics_version INTEGER, decision TEXT)""")
        db.execute(f"PRAGMA user_version={self.SCHEMA}")
        db.commit()
        return db

    def rows(self):
        out = {}
        for rel, size, mtime, hdr, err, met, mver, dec in self.db.execute("SELECT * FROM frames"):
            out[rel] = dict(size=size, mtime_ns=mtime, header=json.loads(hdr or "{}"), error=err,
                            metrics=json.loads(met) if met and mver == METRICS_VERSION else None, decision=dec)
        return out

    def upsert(self, frames):
        self.db.executemany(
            "INSERT OR REPLACE INTO frames VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(f.rel, f.size, f.mtime_ns, json.dumps(f.header), f.error,
              json.dumps(f.metrics) if f.metrics is not None else None, METRICS_VERSION, f.decision)
             for f in frames])
        self.db.commit()

    def set_metrics(self, rel, metrics):
        self.db.execute("UPDATE frames SET metrics=?, metrics_version=? WHERE rel=?",
                        (json.dumps(metrics), METRICS_VERSION, rel))
        self.db.commit()

    def set_decision(self, rels, decision):
        self.db.executemany("UPDATE frames SET decision=? WHERE rel=?", [(decision, r) for r in rels])
        self.db.commit()

    def delete(self, rels):
        self.db.executemany("DELETE FROM frames WHERE rel=?", [(r,) for r in rels])
        self.db.commit()

    def close(self):
        self.db.close()


@dataclass
class ScanStats:
    files: int = 0       # FITS files found
    read: int = 0        # headers read (new or changed files)
    reused: int = 0      # taken from the cache after a stat()
    removed: int = 0     # cache rows of files that are gone
    errors: int = 0      # unreadable or truncated files
    elapsed_s: float = 0.0


# --- library ---------------------------------------------------------------------------------------
class Library:
    """The frames under one storage root. Thread-safe; see the module docstring."""

    def __init__(self, root=None, bus=None, workers=None, params=None):
        self.bus = bus
        self.params = params or GradingParams()
        self.workers = default_workers() if workers is None else int(workers)   # 0: measure in a thread
        self.auto_measure = True        # measure frames added from `sequence.saved`
        self.root = None
        self._lock = threading.RLock()
        self._frames = {}               # rel -> FrameInfo
        self._groups = collections.defaultdict(dict)    # (night, target, type) -> {rel: FrameInfo}
        self._dirty = set()             # groups to re-grade
        self._cache = None
        self._gen = 0                   # bumped by set_root(): results for an old root are dropped
        self._unsub = None
        # the worker thread (adds from the sequencer, measuring) and its state (owned by it)
        self._q = queue.Queue()
        self._jobs = 0                  # posted and not yet finished (guarded by _idle)
        self._idle = threading.Condition()
        self._thread = None
        self._pool = None
        self._pending = collections.deque()
        self._inflight = set()          # rels being measured by worker processes
        self._done = self._total = 0
        if root is not None:
            self.set_root(root)

    def _emit(self, topic, **data):
        if self.bus is not None:
            self.bus.emit(topic, **data)

    # --- root and cache ----------------------------------------------------------------------
    def set_root(self, root):
        """Switch to another storage root (drops the in-memory model; call scan() next)."""
        root = Path(root).expanduser().resolve()
        with self._lock:
            if root == self.root:
                return
            self._gen += 1
            if self._cache is not None:
                self._cache.close()
            self._cache = None
            self.root = root
            self._frames.clear()
            self._groups.clear()
            self._dirty.clear()
        self.cancel_measure()

    def _db(self):
        """The cache, opened when the root exists (never creates the root). Hold the lock."""
        if self._cache is None and self.root is not None and self.root.is_dir():
            self._cache = _Cache(self.root)
        return self._cache

    @property
    def cache_path(self):
        return None if self.root is None else self.root / CACHE_NAME

    # --- scanning ------------------------------------------------------------------------------
    def scan(self) -> ScanStats:
        """Bring the model in line with the files on disk (blocking: run it off the GUI thread)."""
        t0 = time.perf_counter()
        st = ScanStats()
        with self._lock:
            root, gen = self.root, self._gen
        if root is None or not root.is_dir():
            # a missing root (unplugged disk) changes nothing in the cache
            st.elapsed_s = time.perf_counter() - t0
            self._emit("library.scanned", root=str(root), **st.__dict__)
            return st
        found = list(_walk(root))
        with self._lock:
            db = self._db()
            rows = db.rows() if db else {}
        new, changed = {}, []
        for rel, night, target, ftype, path, size, mtime in found:
            row = rows.get(rel)
            fresh = row is not None and row["size"] == size and row["mtime_ns"] == mtime
            if fresh:
                hdr, err, met = row["header"], row["error"], row["metrics"]
                st.reused += 1
            else:
                (hdr, err), met = _read_info(path, size), None
                st.read += 1
            # the user's decision survives a rewrite of the file (e.g. a header edit by another tool)
            fi = FrameInfo(path, rel, night, target, ftype, size, mtime, hdr, err, met,
                           row["decision"] if row else None)
            new[rel] = fi
            st.errors += err is not None
            if not fresh:
                changed.append(fi)
        with self._lock:
            if gen != self._gen:
                return st
            # rows of vanished files go, except the user's decisions (cheap; protects them while a
            # folder is temporarily moved away)
            gone = [rel for rel, row in rows.items() if rel not in new and row["decision"] is None]
            st.removed = len(gone)
            for rel, old in self._frames.items():
                fi = new.get(rel)
                if fi is None:
                    if os.path.exists(old.path):     # added by the sequencer while we were walking
                        new[rel] = old
                elif fi.stamp == old.stamp:          # metrics / decisions set while we were reading
                    fi.metrics = old.metrics if old.metrics is not None else fi.metrics
                    fi.decision = old.decision
            if db:
                db.upsert(changed)
                db.delete(gone)
            self._frames = new
            self._groups.clear()
            for rel, fi in new.items():
                self._groups[fi.key][rel] = fi
            self._dirty = set(self._groups)
        st.files = len(found)
        st.elapsed_s = time.perf_counter() - t0
        self._emit("library.scanned", root=str(root), **st.__dict__)
        return st

    def add_file(self, path):
        """Add (or refresh) one file under the root; returns its FrameInfo, None if outside the layout."""
        path = Path(path).resolve()
        with self._lock:
            root, gen = self.root, self._gen
        try:
            parts = path.relative_to(root).parts if root else ()
        except ValueError:
            parts = ()
        if len(parts) != 4 or not path.name.lower().endswith(FITS_SUFFIXES):
            log.info("library: %s is not under %s/<night>/<target>/<type>/, not added", path, root)
            return None
        try:
            s = path.stat()
        except OSError:
            return None
        hdr, err = _read_info(path, s.st_size)
        rel = "/".join(parts)
        with self._lock:
            if gen != self._gen:
                return None
            old = self._frames.get(rel)
            keep = old is not None and old.stamp == (s.st_size, s.st_mtime_ns)
            fi = FrameInfo(str(path), rel, *parts[:3], s.st_size, s.st_mtime_ns, hdr, err,
                           old.metrics if keep else None, old.decision if old else None)
            self._frames[rel] = fi
            self._groups[fi.key][rel] = fi
            self._dirty.add(fi.key)
            db = self._db()
            if db:
                db.upsert([fi])
        self._emit("library.changed", paths=[fi.path], reason="added")
        if self.auto_measure and fi.metrics is None and fi.error is None:
            self.measure([fi.path])
        return fi

    def attach(self, bus=None):
        """Follow the Sequencer: frames from `sequence.saved` are added (and measured if
        auto_measure) on the library's worker thread, never on the sequencer's."""
        self.bus = bus or self.bus
        if self._unsub is None:
            self._unsub = self.bus.subscribe("sequence.saved", lambda _t, path, **_: self._post("add", path))

    # --- queries -------------------------------------------------------------------------------
    def _regrade(self):
        for key in self._dirty:
            fs = list(self._groups.get(key, {}).values())
            res = grade(fs, self.params)
            for f in fs:
                f.flags = res[f.path]
        self._dirty.clear()

    def set_params(self, params: GradingParams):
        with self._lock:
            self.params = params
            self._dirty = set(self._groups)

    def frames(self, night=None, target=None, frame_type=None):
        """Frames matching the given parts of the group key (None: any), sorted by time."""
        with self._lock:
            self._regrade()
            out = [f for key, g in self._groups.items()
                   if (night is None or key[0] == night) and (target is None or key[1] == target)
                   and (frame_type is None or key[2] == frame_type) for f in g.values()]
        return sorted(out, key=lambda f: (f.time, f.rel))

    def _rel(self, path):
        try:
            return Path(path).resolve().relative_to(self.root).as_posix()
        except (ValueError, TypeError):
            return None

    def frame(self, path):
        """The FrameInfo of an absolute path (None if unknown)."""
        with self._lock:
            self._regrade()
            return self._frames.get(self._rel(path))

    def groups(self):
        """{(night, target, type): (frames, rejected)}, sorted."""
        with self._lock:
            self._regrade()
            return {k: (len(g), sum(f.rejected for f in g.values())) for k, g in sorted(self._groups.items()) if g}

    def __len__(self):
        return len(self._frames)

    # --- decisions -----------------------------------------------------------------------------
    def set_decision(self, paths, decision):
        """The user's verdict for frames: "accept", "reject" or None (back to automatic)."""
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}")
        with self._lock:
            hit = [f for f in (self._frames.get(self._rel(p)) for p in paths) if f is not None]
            for f in hit:
                f.decision = decision
            db = self._db()
            if db and hit:
                db.set_decision([f.rel for f in hit], decision)
        if hit:
            self._emit("library.changed", paths=[f.path for f in hit], reason="decision")
        return len(hit)

    # --- metrics -------------------------------------------------------------------------------
    def _store_metrics(self, rel, gen, stamp, metrics):
        with self._lock:
            fi = self._frames.get(rel)
            if gen != self._gen or fi is None or fi.stamp != stamp:
                return None       # another root, or the file changed while it was measured
            fi.metrics = metrics
            self._dirty.add(fi.key)
            db = self._db()
            if db:
                db.set_metrics(rel, metrics)
        self._emit("library.changed", paths=[fi.path], reason="metrics")
        return fi

    def ensure_metrics(self, path):
        """The frame's metrics, computed now (in the calling thread) if not cached."""
        fi = self.frame(path)
        if fi is None:
            raise KeyError(path)
        if fi.metrics is None:
            with self._lock:
                gen = self._gen
            self._store_metrics(fi.rel, gen, fi.stamp, measure_file(fi.path))
        return fi.metrics

    def measure(self, paths=None, force=False, first=False):
        """Queue metrics for the given frames (all if None) that have none yet (or all with
        force) on the worker thread / processes; `first` puts them ahead of the queue.
        Progress: `library.progress`. Returns the number of frames asked for."""
        with self._lock:
            if paths is None:
                fs = list(self._frames.values())
            else:
                fs = [f for f in (self._frames.get(self._rel(p)) for p in paths) if f is not None]
            todo = [f.rel for f in fs if f.error is None and (force or f.metrics is None)]
            gen = self._gen
        if todo:
            self._post("measure", todo, gen, force, first)
        return len(todo)

    def cancel_measure(self):
        """Drop queued measurements (the ones already running finish and are kept)."""
        if self._thread is not None:
            self._post("cancel")

    def wait_idle(self, timeout=None):
        """Block until the worker thread has nothing queued or running (for tests and scripts)."""
        with self._idle:
            return self._idle.wait_for(lambda: not (self._jobs or self.busy), timeout)

    @property
    def busy(self):
        return bool(self._pending or self._inflight)

    def close(self):
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
        t = self._thread
        if t is not None:
            self._post("stop")
            t.join(30)
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        with self._lock:
            if self._cache is not None:
                self._cache.close()
                self._cache = None

    # --- worker thread ---------------------------------------------------------------------------
    def _post(self, *job):
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                if job[0] == "stop":
                    return
                self._thread = threading.Thread(target=self._loop, name="mosaic-library", daemon=True)
                self._thread.start()
        self._put(job)

    def _put(self, job):
        with self._idle:
            self._jobs += 1
        self._q.put(job)

    def _executor(self):
        if self._pool is None:
            # spawn: forking a process that runs Qt and other threads is not safe
            self._pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
        return self._pool

    def _progress(self):
        running = self.busy
        self._emit("library.progress", done=self._done, total=self._total, running=running)
        if not running:
            self._done = self._total = 0

    def _loop(self):
        while True:
            job = self._q.get()
            kind = job[0]
            try:
                if kind == "stop":
                    return
                if kind == "add":
                    self.add_file(job[1])
                    continue
                if kind == "measure":
                    _, rels, gen, force, first = job
                    if first:              # move the ones already queued to the front too
                        want, n = set(rels), len(self._pending)
                        self._pending = collections.deque(p for p in self._pending if p[0] not in want)
                        self._total -= n - len(self._pending)
                    busy = {r for r, _, _ in self._pending} | self._inflight
                    new = [(r, gen, force) for r in rels if r not in busy]
                    if first:
                        self._pending.extendleft(reversed(new))
                    else:
                        self._pending.extend(new)
                    self._total += len(new)
                elif kind == "result":
                    _, rel, gen, stamp, fut = job
                    self._inflight.discard(rel)
                    try:
                        metrics = fut.result()
                    except Exception as e:     # noqa: BLE001 - a dead worker process
                        metrics = {"error": f"worker failed: {type(e).__name__}: {e}"}
                        self._pool = None
                    self._store_metrics(rel, gen, stamp, metrics)
                    self._done += 1
                elif kind == "cancel":
                    self._total -= len(self._pending)
                    self._pending.clear()
                self._fill()
                self._progress()
            except Exception:
                log.exception("library worker: %s failed", kind)
            finally:
                with self._idle:
                    self._jobs -= 1
                    self._idle.notify_all()

    def _fill(self):
        """Start queued measurements: up to 2 per worker process, or one inline (workers=0)."""
        while self._pending and len(self._inflight) < 2 * max(self.workers, 1):
            rel, gen, force = self._pending.popleft()
            with self._lock:
                fi = self._frames.get(rel) if gen == self._gen else None
            if fi is None or (fi.metrics is not None and not force):
                self._total -= 1
                continue
            if self.workers == 0:
                self._store_metrics(rel, gen, fi.stamp, measure_file(fi.path))
                self._done += 1
                if self._pending:
                    self._put(("fill",))      # one at a time: cancel and adds stay responsive
                return
            try:
                fut = self._executor().submit(measure_file, fi.path)
            except Exception as e:      # noqa: BLE001 - broken pool: report, start a new one next time
                self._pool = None
                self._store_metrics(rel, gen, fi.stamp, {"error": f"worker failed: {type(e).__name__}: {e}"})
                self._done += 1
                continue
            self._inflight.add(rel)
            fut.add_done_callback(lambda f, rel=rel, gen=gen, stamp=fi.stamp:
                                  self._put(("result", rel, gen, stamp, f)))
