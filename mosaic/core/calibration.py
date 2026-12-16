"""Calibration frames: master bias/dark/dark-flat/flat building, a library of masters, matching
masters to light frames, and applying them.

Masters are combined per pixel in row strips: only `strip_rows x width x n_frames` input pixels
(plus the finished master) are ever in memory, so the frame count does not bound memory.
Combining is per pixel and independent of the strip height, so strip processing gives exactly
the same master as processing the whole array at once (tested).

The QHY5III178 has no temperature sensor: darks cannot be matched by temperature, so every master
carries the time its frames were taken and matching reports its age (and warns past a limit).
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .fitsio import read_fits, read_header

MASTER_TYPES = ("BIAS", "DARK", "DARKFLAT", "FLAT")
DARK_LIKE = ("DARK", "DARKFLAT")          # matched by exposure too
METHODS = ("sigma-clip", "median")
EXPOSURE_TOL = 0.01                       # darks: exposures equal within 1%
DEFAULT_MAX_AGE_H = {"BIAS": None, "DARK": 6.0, "DARKFLAT": 6.0, "FLAT": None}   # None: never warn
DEFAULT_MEMORY_MB = 128                   # measured: 50 full frames peak at ~186 MB RSS, faster than 256
_FITS_DTYPES = {8: "u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}


class CalibrationError(ValueError):
    """Inputs that cannot be combined or applied (the message names the offending file)."""


class Cancelled(Exception):
    pass


# --- acquisition mode ------------------------------------------------------------------------------
@dataclass(frozen=True)
class Mode:
    """Everything that must be identical between a master and the frames it calibrates."""
    width: int
    height: int
    bits: int
    bin: int
    x0: int                     # ROI origin on the unbinned sensor image (XORGSUBF/YORGSUBF)
    y0: int
    gain: int
    offset: int

    def describe(self):
        return (f"{self.width}x{self.height} {self.bits}-bit bin{self.bin} at ({self.x0},{self.y0}) "
                f"gain {self.gain} offset {self.offset}")

    def differences(self, other: "Mode"):
        """Human-readable list of fields that differ ("gain 20 != 30")."""
        out = []
        for f in dataclasses.fields(self):
            a, b = getattr(self, f.name), getattr(other, f.name)
            if a != b:
                out.append(f"{f.name} {a} != {b}")
        return out


def mode_from_header(hdr: dict) -> Mode:
    """Mode of a FITS header written by mosaic/qhy178 (BITDEPTH falls back to |BITPIX| for raw
    integer data; a missing key raises CalibrationError)."""
    try:
        bits = hdr.get("BITDEPTH")
        if bits is None:
            bits = abs(int(hdr["BITPIX"])) if int(hdr["BITPIX"]) > 0 else None
        return Mode(width=int(hdr["NAXIS1"]), height=int(hdr["NAXIS2"]), bits=int(bits),
                    bin=int(hdr.get("XBINNING", 1)), x0=int(hdr.get("XORGSUBF", 0)),
                    y0=int(hdr.get("YORGSUBF", 0)), gain=int(hdr["GAIN"]), offset=int(hdr["OFFSET"]))
    except (KeyError, TypeError, ValueError) as e:
        raise CalibrationError(f"header lacks acquisition keywords ({e})") from None


def mode_from_settings(settings) -> Mode:
    """Mode a qhy178.Settings produces (image size after binning, as raw_to_array computes it)."""
    from qhy178.camera import geometry
    g = geometry(settings.roi)
    b = int(settings.bin)
    return Mode(width=g.w // b, height=g.h // b, bits=int(settings.bits), bin=b, x0=g.x, y0=g.y,
                gain=int(settings.gain), offset=int(settings.offset))


def mode_from_frame(frame) -> Mode:
    return mode_from_settings(frame.settings)


# --- FITS input in row strips ------------------------------------------------------------------------
class FitsRows:
    """A 2-D FITS image read a few rows at a time (values as float32, BZERO/BSCALE applied)."""

    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            head = b""
            while True:
                block = f.read(2880 * 4)
                if not block:
                    raise CalibrationError(f"{self.path.name}: truncated FITS header")
                head += block
                try:
                    self.header, self.data_offset = read_header(head)
                    break
                except ValueError:
                    continue
        h = self.header
        if h.get("SIMPLE") is not True or h.get("NAXIS") != 2 or h.get("BITPIX") not in _FITS_DTYPES:
            raise CalibrationError(f"{self.path.name}: not a 2-D FITS image")
        self.width, self.height = int(h["NAXIS1"]), int(h["NAXIS2"])
        self.dtype = np.dtype(_FITS_DTYPES[h["BITPIX"]])
        self.bzero, self.bscale = h.get("BZERO", 0), h.get("BSCALE", 1)
        need = self.data_offset + self.width * self.height * self.dtype.itemsize
        if self.path.stat().st_size < need:
            raise CalibrationError(f"{self.path.name}: truncated FITS data")
        self._f = None

    def rows(self, r0, r1) -> np.ndarray:
        if self._f is None:
            self._f = open(self.path, "rb")
        n = (r1 - r0) * self.width
        self._f.seek(self.data_offset + r0 * self.width * self.dtype.itemsize)
        raw = np.fromfile(self._f, self.dtype, n).reshape(r1 - r0, self.width)
        out = raw.astype(np.float32)
        if self.bscale != 1:
            out *= np.float32(self.bscale)
        if self.bzero:
            out += np.float32(self.bzero)       # exact for 16-bit data (|values| < 2^24)
        return out

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None


# --- validation ------------------------------------------------------------------------------------
def _exposure(hdr):
    v = hdr.get("EXPTIME", hdr.get("EXPOSURE"))
    return None if v is None else float(v)


def _frame_time(hdr) -> Optional[float]:
    """Unix time of DATE-OBS (UTC), or None."""
    v = hdr.get("DATE-OBS")
    if not isinstance(v, str) or not v:
        return None
    try:
        t = _dt.datetime.fromisoformat(v.replace("Z", ""))
    except ValueError:
        return None
    return t.replace(tzinfo=_dt.timezone.utc).timestamp() if t.tzinfo is None else t.timestamp()


def validate_inputs(kind: str, headers: list, names: list) -> tuple:
    """Check that every frame shares shape, bit depth, binning, ROI, gain and offset (and, for
    darks/dark-flats, exposure within 1%). Each property is compared with the value most frames
    have, so the error names the odd file. Returns (Mode, exposure_s of the first frame)."""
    if kind not in MASTER_TYPES:
        raise CalibrationError(f"unknown master type {kind}")
    if not headers:
        raise CalibrationError("no input frames")
    modes = []
    for hdr, name in zip(headers, names):
        try:
            modes.append(mode_from_header(hdr))
        except CalibrationError as e:
            raise CalibrationError(f"{name}: {e}") from None
        if hdr.get("MASTER") is True:
            raise CalibrationError(f"{name} is already a master")
        ftype = hdr.get("FRAMETYP")
        if isinstance(ftype, str) and ftype and ftype != kind:
            raise CalibrationError(f"{name} is a {ftype} frame, not {kind}")
    labels = {"width": "width", "height": "height", "bits": "bit depth", "bin": "binning", "x0": "ROI x (XORGSUBF)",
              "y0": "ROI y (YORGSUBF)", "gain": "gain", "offset": "offset"}
    for f, label in labels.items():
        values = [getattr(m, f) for m in modes]
        common = Counter(values).most_common(1)[0][0]
        for v, name in zip(values, names):
            if v != common:
                raise CalibrationError(f"{name}: {label} is {v}, the other frames have {common}")
    exps = [_exposure(h) for h in headers]
    if kind in DARK_LIKE:
        for e, name in zip(exps, names):
            if e is None:
                raise CalibrationError(f"{name}: no EXPTIME (darks are matched by exposure)")
        ref = float(np.median(exps))
        for e, name in zip(exps, names):
            if abs(e - ref) > EXPOSURE_TOL * ref:
                raise CalibrationError(f"{name}: exposure {e:g} s differs from the others ({ref:g} s) by more than 1%")
    return modes[0], (exps[0] if exps[0] is not None else 0.0)


# --- per-pixel combination ------------------------------------------------------------------------
def combine_stack(stack: np.ndarray, method="sigma-clip", kappa=3.0, iterations=5):
    """Combine `stack` (n, rows, cols) along axis 0. Returns (float32 image, kept counts).

    sigma-clip: iterative kappa-sigma with the median of the kept values as centre and their
    standard deviation as sigma; values outside centre +- kappa*sigma are rejected, until nothing
    changes or `iterations` rounds; the result is the mean of the kept values. Because the kept
    set is always an interval of the sorted values, it is tracked as [lo, hi) indices into the
    per-pixel sorted stack and sums come from cumulative sums (float64).
    median: plain per-pixel median.
    """
    if method not in METHODS:
        raise CalibrationError(f"method must be one of {', '.join(METHODS)}")
    n = stack.shape[0]
    s = np.sort(stack, axis=0)
    if method == "median":
        med = 0.5 * (s[(n - 1) // 2].astype(np.float64) + s[n // 2])
        return med.astype(np.float32), np.full(stack.shape[1:], n, np.int32)
    cs = np.empty((n + 1,) + s.shape[1:])
    cs[0] = 0
    np.cumsum(s, axis=0, dtype=np.float64, out=cs[1:])
    cs2 = np.empty_like(cs)
    cs2[0] = 0
    np.square(s, out=cs2[1:], dtype=np.float64)
    np.cumsum(cs2[1:], axis=0, out=cs2[1:])
    lo = np.zeros(s.shape[1:], np.int64)
    hi = np.full(s.shape[1:], n, np.int64)
    if n >= 3:                                   # fewer frames: plain mean, nothing to clip against
        for _ in range(int(iterations)):
            cnt = hi - lo
            m1 = np.take_along_axis(s, (lo + (cnt - 1) // 2)[None], 0)[0].astype(np.float64)
            m2 = np.take_along_axis(s, (lo + cnt // 2)[None], 0)[0]
            centre = 0.5 * (m1 + m2)
            mean = (_take(cs, hi) - _take(cs, lo)) / cnt
            var = (_take(cs2, hi) - _take(cs2, lo)) / cnt - mean * mean
            sigma = np.sqrt(np.maximum(var, 0.0))
            low, high = centre - kappa * sigma, centre + kappa * sigma
            new_lo = np.maximum(lo, (s < low).sum(axis=0))
            new_hi = np.minimum(hi, (s <= high).sum(axis=0))
            bad = new_hi - new_lo < 1          # cannot happen (centre is kept), but never divide by 0
            new_lo[bad], new_hi[bad] = lo[bad], hi[bad]
            if np.array_equal(new_lo, lo) and np.array_equal(new_hi, hi):
                break
            lo, hi = new_lo, new_hi
    cnt = hi - lo
    mean = (_take(cs, hi) - _take(cs, lo)) / cnt
    return mean.astype(np.float32), cnt.astype(np.int32)


def _take(a, idx):
    return np.take_along_axis(a, idx[None], 0)[0]


def strip_rows_for(n_frames, width, memory_mb=DEFAULT_MEMORY_MB):
    """Rows per strip so the combine stays within about `memory_mb`: the working set is about
    26 bytes per stacked pixel (float32 stack and sorted copy, two float64 cumulative sums,
    boolean temporaries); 32 leaves room for the per-pixel index arrays."""
    per_row = max(1, n_frames) * width * 32
    return max(1, int(memory_mb * 1024 * 1024 // per_row))


# --- building masters ------------------------------------------------------------------------------
@dataclass
class BuildOptions:
    method: str = "sigma-clip"
    kappa: float = 3.0
    iterations: int = 5
    memory_mb: float = DEFAULT_MEMORY_MB
    strip_rows: Optional[int] = None     # None: derived from memory_mb
    normalize_flat_frames: bool = True   # flats: scale every frame to median 1 before combining

    def validate(self):
        if self.method not in METHODS:
            raise CalibrationError(f"method must be one of {', '.join(METHODS)}")
        if not self.kappa > 0:
            raise CalibrationError("kappa must be > 0")
        if self.iterations < 1:
            raise CalibrationError("iterations must be >= 1")
        return self


def _load_master(path):
    img, hdr = read_fits(path)
    return img.astype(np.float32, copy=False), hdr


def build_master(kind: str, paths, out_path, options: BuildOptions | None = None, bias=None, dark=None,
                 progress: Callable[[float, str], None] | None = None,
                 cancelled: Callable[[], bool] | None = None) -> dict:
    """Combine `paths` into a float32 master FITS at `out_path` and return its library record.

    kind BIAS: plain combination. DARK/DARKFLAT: `bias` (path of a master bias) is subtracted
    from every frame first if given. FLAT: `dark` (a master dark-flat of the flats' exposure)
    or else `bias` is subtracted, each frame is scaled to median 1 (`normalize_flat_frames`),
    and the combined master is normalised to its median.
    """
    opt = (options or BuildOptions()).validate()
    paths = [Path(p) for p in paths]
    names = [p.name for p in paths]
    progress = progress or (lambda f, m: None)
    cancelled = cancelled or (lambda: False)
    t0 = time.perf_counter()
    readers = [FitsRows(p) for p in paths]
    try:
        mode, exposure = validate_inputs(kind, [r.header for r in readers], names)
        sub, sub_rec = None, None
        if kind == "FLAT" and dark is not None:       # a dark-flat only fits flats of its own exposure
            for r, name in zip(readers, names):
                e = _exposure(r.header)
                if e is None or abs(e - exposure) > EXPOSURE_TOL * exposure:
                    raise CalibrationError(f"{name}: exposure {e} s differs from the first flat ({exposure:.4g} s); "
                                           f"one dark-flat cannot fit them all (subtract the bias instead)")
        if kind != "BIAS":
            use_dark = kind == "FLAT" and dark is not None
            src = dark if use_dark else bias
            if src is not None:
                sub, sub_hdr = _load_master(src)
                _check_master_fits(sub_hdr, mode, Path(src).name, "DARKFLAT" if use_dark else "BIAS",
                                   exposure if use_dark else None)
                sub_rec = {"type": sub_hdr.get("FRAMETYP", "?"), "file": Path(src).name}
        n, w, h = len(readers), mode.width, mode.height
        scales = np.ones(n, np.float64)
        levels = []
        if kind == "FLAT" and opt.normalize_flat_frames:
            for i, r in enumerate(readers):
                if cancelled():
                    raise Cancelled
                img = r.rows(0, h)
                if sub is not None:
                    img -= sub
                med = float(np.median(img))
                if not med > 0:
                    raise CalibrationError(f"{names[i]}: median {med:g} after subtraction (not a flat?)")
                scales[i] = 1.0 / med
                levels.append(med)
                progress(0.3 * (i + 1) / n, f"measuring {names[i]}")
                del img
        rows = opt.strip_rows or strip_rows_for(n, w, opt.memory_mb)
        master = np.empty((h, w), np.float32)
        rejected = 0
        f0 = 0.3 if kind == "FLAT" and opt.normalize_flat_frames else 0.0
        for r0 in range(0, h, rows):
            if cancelled():
                raise Cancelled
            r1 = min(h, r0 + rows)
            stack = np.empty((n, r1 - r0, w), np.float32)
            for i, r in enumerate(readers):
                stack[i] = r.rows(r0, r1)
                if sub is not None:
                    stack[i] -= sub[r0:r1]
                if scales[i] != 1.0:
                    stack[i] *= np.float32(scales[i])
            master[r0:r1], kept = combine_stack(stack, opt.method, opt.kappa, opt.iterations)
            rejected += int(n * kept.size - kept.sum())
            del stack, kept
            progress(f0 + (1 - f0) * r1 / h, f"combined rows {r1}/{h}")
    finally:
        for r in readers:
            r.close()
    norm = None
    if kind == "FLAT":
        norm = float(np.median(master))
        if not norm > 0:
            raise CalibrationError(f"flat master median is {norm:g}")
        master /= np.float32(norm)
    times = [t for t in (_frame_time(r.header) for r in readers) if t is not None]
    rec = {
        "id": uuid.uuid4().hex[:12], "type": kind, "file": Path(out_path).name, **dataclasses.asdict(mode),
        "exposure_s": exposure, "nframes": n, "method": opt.method,
        "kappa": opt.kappa if opt.method == "sigma-clip" else None,
        "iterations": opt.iterations if opt.method == "sigma-clip" else None,
        "rejected_fraction": rejected / float(n * w * h),
        "subtracted": sub_rec, "flat_median": norm, "flat_level": float(np.mean(levels)) if levels else None,
        "frames_start": min(times) if times else None, "frames_end": max(times) if times else None,
        "created": time.time(), "build_seconds": round(time.perf_counter() - t0, 3),
        "sources": [str(p) for p in paths],
    }
    _write_master(out_path, master, rec, readers[0].header)
    progress(1.0, "written")
    return rec


def _check_master_fits(hdr, mode, name, kind, exposure=None):
    """A master to subtract must be a master of `kind` with the frames' mode (and exposure);
    a dark-flat must still contain the bias, as it is the only thing subtracted from the flats."""
    if hdr.get("MASTER") is not True or hdr.get("FRAMETYP") != kind:
        raise CalibrationError(f"{name} is not a master {kind.lower()}")
    diff = mode_from_header(hdr).differences(mode)
    if diff:
        raise CalibrationError(f"master {name} does not fit these frames: {', '.join(diff)}")
    e = _exposure(hdr)
    if exposure is not None and (e is None or abs(e - exposure) > EXPOSURE_TOL * exposure):
        raise CalibrationError(f"master {name} has exposure {e} s, the frames {exposure:.4g} s")
    if kind == "DARKFLAT" and "CALSUB" in hdr:
        raise CalibrationError(f"master {name} is bias-subtracted; subtract a raw dark-flat or the bias instead")


_TITLES = {"BIAS": "Bias", "DARK": "Dark", "DARKFLAT": "Dark Flat", "FLAT": "Flat"}


def _iso(t):
    return _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") if t else None


def _write_master(out_path, master, rec, first_header):
    from qhy178.io import write_fits
    out_path = Path(out_path)
    hdr = {}
    for k in ("INSTRUME", "XPIXSZ", "YPIXSZ"):
        if k in first_header:
            hdr[k] = first_header[k]
    hdr.update({
        "IMAGETYP": f"Master {_TITLES[rec['type']]}", "FRAMETYP": rec["type"],
        "MASTER": True, "EXPTIME": (float(rec["exposure_s"]), "[s]"), "GAIN": rec["gain"],
        "OFFSET": rec["offset"], "XBINNING": rec["bin"], "YBINNING": rec["bin"], "XORGSUBF": rec["x0"],
        "YORGSUBF": rec["y0"], "BITDEPTH": (rec["bits"], "of the source frames"),
        "NCOMBINE": (rec["nframes"], "frames combined"), "COMBMETH": rec["method"],
    })
    if rec["kappa"] is not None:
        hdr["CLIPKAPP"] = (float(rec["kappa"]), "kappa-sigma rejection")
        hdr["CLIPITER"] = (int(rec["iterations"]), "max clipping iterations")
        hdr["CLIPREJ"] = (float(round(rec["rejected_fraction"], 6)), "fraction of values rejected")
    if rec["subtracted"]:
        hdr["CALSUB"] = (rec["subtracted"]["file"][:60], f"{rec['subtracted']['type']} subtracted")
    if rec["flat_median"] is not None:
        hdr["FLATNORM"] = (float(rec["flat_median"]), "median the flat was divided by")
    if rec["flat_level"] is not None:
        hdr["FLATLEVL"] = (float(rec["flat_level"]), "[ADU] mean median of the input flats")
    if rec["frames_start"]:
        hdr["DATE-OBS"] = (_iso(rec["frames_start"]), "UTC start of the first frame")
        hdr["DATE-END"] = (_iso(rec["frames_end"]), "UTC start of the last frame")
    hdr["DATE"] = (_iso(rec["created"]), "UTC master creation")
    hdr["MASTERID"] = rec["id"]
    for i, src in enumerate(rec["sources"][:999], 1):
        hdr[f"IMCMB{i:03d}"] = Path(src).name
    hdr["SWCREATE"] = "mosaic calibration"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".part")
    write_fits(tmp, master, hdr)
    tmp.replace(out_path)
    side = out_path.with_suffix(".json")
    side.write_text(json.dumps(rec, indent=2))


# --- library ---------------------------------------------------------------------------------------
def library_dir(storage_root) -> Path:
    return Path(storage_root).expanduser() / "calibration" / "masters"


@dataclass
class Candidate:
    record: dict
    ok: bool
    reasons: list = field(default_factory=list)     # why it does not match (ok False)
    warnings: list = field(default_factory=list)
    age_h: Optional[float] = None
    scale: float = 1.0                              # dark scaling factor (1 unless scaling allowed)


@dataclass
class MatchResult:
    kind: str
    best: Optional[Candidate]
    candidates: list                                # every library entry of this kind, best first

    @property
    def record(self):
        return self.best.record if self.best else None


class Library:
    """Masters under <storage_root>/calibration/masters with a JSON index (index.json).

    `storage_root` is a path or a callable returning the current one (e.g. reading the profile),
    so the library follows a storage root changed later; every operation resolves the root once
    and works on that root only. The index is rewritten atomically; one Library object per
    process should own writes. A missing or unreadable index is rebuilt from the masters'
    sidecar JSON files.
    """

    def __init__(self, storage_root, max_age_h: dict | None = None):
        self._root_of = storage_root if callable(storage_root) else (lambda: storage_root)
        self.max_age_h = dict(DEFAULT_MAX_AGE_H, **(max_age_h or {}))
        self._lock = threading.Lock()
        self._entries, self._entries_root = None, None

    @property
    def root(self) -> Path:
        return library_dir(self._root_of())

    @property
    def index_path(self):
        return self.root / "index.json"

    def _load(self, root) -> list:
        """The entries of `root` (cached; call with the lock held)."""
        if self._entries is None or self._entries_root != root:
            try:
                masters = json.loads((root / "index.json").read_text()).get("masters")
                if not isinstance(masters, list):
                    raise ValueError("no master list")
            except (OSError, ValueError, AttributeError):
                masters = self._scan_sidecars(root)
            self._entries, self._entries_root = [m for m in masters if isinstance(m, dict) and "id" in m], root
        return self._entries

    @staticmethod
    def _scan_sidecars(root):
        out = []
        for side in sorted(Path(root).glob("*.json")):
            if side.name == "index.json":
                continue
            try:
                rec = json.loads(side.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(rec, dict) and "id" in rec and (root / str(rec.get("file", ""))).is_file():
                out.append(rec)
        return out

    def entries(self) -> list:
        with self._lock:
            return [dict(e) for e in self._load(self.root)]

    def reload(self):
        with self._lock:
            self._entries = None
        return self.entries()

    def _save(self, root, entries):
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / "index.tmp"
        tmp.write_text(json.dumps({"version": 1, "masters": entries}, indent=2))
        tmp.replace(root / "index.json")
        self._entries, self._entries_root = entries, root

    def new_path(self, kind, mode: Mode, exposure_s) -> Path:
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        exp = f"_{exposure_s:g}s" if kind in DARK_LIKE or kind == "FLAT" else ""
        name = (f"master_{kind.lower()}{exp}_g{mode.gain}_o{mode.offset}_{mode.bits}b_bin{mode.bin}_"
                f"{mode.width}x{mode.height}_{stamp}")
        root = self.root
        p, i = root / f"{name}.fits", 1
        while p.exists():
            p, i = root / f"{name}_{i}.fits", i + 1
        return p

    def path_of(self, record) -> Path:
        return self.root / record["file"]

    def register(self, record: dict, root=None):
        """Add `record` to the index of `root` (default: the current one; a build passes the
        folder its master was written to, so file and index stay together)."""
        with self._lock:
            root = Path(root) if root is not None else self.root
            self._save(root, [e for e in self._load(root) if e["id"] != record["id"]] + [dict(record)])

    def remove(self, master_id, delete_files=True):
        with self._lock:
            root = self.root
            entries = self._load(root)
            gone = [e for e in entries if e["id"] == master_id]
            self._save(root, [e for e in entries if e["id"] != master_id])
        if delete_files:
            for e in gone:
                p = root / e["file"]
                for q in (p, p.with_suffix(".json")):
                    try:
                        q.unlink()
                    except FileNotFoundError:
                        pass
        return bool(gone)

    # matching
    def age_hours(self, record, now=None):
        t = record.get("frames_end") or record.get("created")
        return None if t is None else ((now or time.time()) - t) / 3600.0

    def match(self, kind, mode: Mode, exposure_s=None, now=None, allow_dark_scaling=False) -> MatchResult:
        """Best master of `kind` for frames of `mode` (and `exposure_s` for darks).

        Required: identical Mode. Darks/dark-flats: exposure within 1%, unless
        `allow_dark_scaling` is set, in which case a bias-subtracted dark of another exposure
        is accepted with scale = exposure_s / its exposure (only if no exact one exists).
        Among acceptable masters the most recent (by the time its frames were taken) wins.
        """
        now = now or time.time()
        cands = []
        root = self.root
        for rec in self.entries():
            if rec.get("type") != kind:
                continue
            c = Candidate(rec, True, age_h=self.age_hours(rec, now))
            rec_mode = Mode(**{f.name: rec[f.name] for f in dataclasses.fields(Mode)})
            c.reasons += rec_mode.differences(mode)
            if kind in DARK_LIKE and exposure_s is not None:
                e = float(rec["exposure_s"])
                if abs(e - exposure_s) > EXPOSURE_TOL * exposure_s:
                    if allow_dark_scaling and rec.get("subtracted") and e > 0:
                        c.scale = exposure_s / e
                        c.warnings.append(f"scaled from {e:.4g} s by {c.scale:.3g}")
                    else:
                        why = "" if not allow_dark_scaling else " (not bias-subtracted, cannot scale)"
                        c.reasons.append(f"exposure {e:.4g} s != {exposure_s:.4g} s{why}")
            if not (root / rec["file"]).exists():
                c.reasons.append("file missing")
            limit = self.max_age_h.get(kind)
            if limit is not None and c.age_h is not None and c.age_h > limit:
                c.warnings.append(f"{c.age_h:.1f} h old (limit {limit:g} h; no sensor temperature to compare)")
            c.ok = not c.reasons
            cands.append(c)
        cands.sort(key=lambda c: (not c.ok, c.scale != 1.0, c.age_h if c.age_h is not None else 1e18))
        best = cands[0] if cands and cands[0].ok else None
        return MatchResult(kind, best, cands)

    def plan(self, mode: Mode, exposure_s, now=None, allow_dark_scaling=False) -> "CalibrationPlan":
        """Which masters calibrate a light of `mode`/`exposure_s`.

        Dark: the best acceptable one. A dark built without bias subtraction contains the bias
        and is used alone; a bias-subtracted (or scaled) dark is used as bias + scale * dark and
        so needs a matching bias. No usable dark: the bias alone. Flat: the best matching one.
        """
        dark = self.match("DARK", mode, exposure_s, now, allow_dark_scaling)
        bias = self.match("BIAS", mode, None, now)
        flat = self.match("FLAT", mode, None, now)
        notes = []
        use_dark = use_bias = None
        for c in dark.candidates:
            if not c.ok:
                break
            if not c.record.get("subtracted"):
                use_dark = c
                break
            if bias.best is not None:
                use_dark, use_bias = c, bias.best
                break
            notes.append(f"{c.record['file']} is bias-subtracted but no matching bias exists")
        if use_dark is None:
            use_bias = bias.best
            notes.append("no matching dark: subtracting bias only" if use_bias else "no matching dark or bias")
        if flat.best is None:
            notes.append("no matching flat")
        return CalibrationPlan(dark=use_dark, bias=use_bias, flat=flat.best,
                               matches={"DARK": dark, "BIAS": bias, "FLAT": flat}, notes=notes)


@dataclass
class CalibrationPlan:
    dark: Optional[Candidate]
    bias: Optional[Candidate]
    flat: Optional[Candidate]
    matches: dict
    notes: list

    @property
    def empty(self):
        return self.dark is None and self.bias is None and self.flat is None

    def ids(self):
        return tuple(c.record["id"] if c else None for c in (self.dark, self.bias, self.flat))

    def describe(self):
        sub = []
        if self.bias:
            sub.append("bias")
        if self.dark:
            sub.append(f"dark {self.dark.record['exposure_s']:.4g} s" +
                       (f" x{self.dark.scale:.3g}" if self.dark.scale != 1 else ""))
        text = " + ".join(sub) if sub else ""
        if self.flat:
            text = f"({text or 'raw'}) / flat" if text else "/ flat"
        return text or "none"


# --- applying ---------------------------------------------------------------------------------------
FLAT_FLOOR = 0.05


def safe_flat(flat: np.ndarray, floor=FLAT_FLOOR):
    """Flat ready to divide by: non-finite pixels and pixels below `floor` (dead, or outside
    the illuminated area) become 1.0, i.e. those pixels are left unflattened. Returns
    (flat float32, mask of replaced pixels)."""
    f = np.asarray(flat, np.float32)
    bad = ~np.isfinite(f) | (f < floor)
    if bad.any():
        f = f.copy()
        f[bad] = 1.0
    return f, bad


def calibrate(light, dark=None, bias=None, flat=None, dark_scale=1.0, flat_floor=FLAT_FLOOR):
    """(light - bias - dark_scale * dark) / flat as float32, a new array; negative results are kept.

    Pass `dark` alone for a dark that still contains the bias, `bias` and `dark` for a
    bias-subtracted dark (the only kind that may be scaled), `bias` alone when there is no dark.
    `flat` is a normalised master flat; see safe_flat for its zeros and negatives."""
    out = np.array(light, dtype=np.float32, copy=True)
    if bias is not None:
        out -= bias
    if dark is not None:
        out -= dark if dark_scale == 1.0 else np.float32(dark_scale) * dark
    if flat is not None:
        out /= safe_flat(flat, flat_floor)[0]
    return out


def hot_pixel_map(master_dark, k=5.0):
    """Pixels more than k robust sigma (1.4826 * MAD; the standard deviation if the MAD is 0, as
    for a noiseless synthetic dark) above the dark's median."""
    d = np.asarray(master_dark, np.float32)
    med = float(np.median(d))
    sigma = 1.4826 * float(np.median(np.abs(d - med)))
    if sigma <= 0:
        sigma = float(np.std(d)) or 1.0
    return d > med + k * sigma


def cosmetic_correct(image, mask):
    """Replace masked pixels by the median of their unmasked 3x3 neighbours (pixels whose
    neighbours are all masked are left alone). Returns a float32 copy."""
    img = np.asarray(image, np.float32).copy()
    if not mask.any():
        return img
    nan = img.copy()
    nan[mask] = np.nan
    pad = np.pad(nan, 1, mode="constant", constant_values=np.nan)
    ys, xs = np.nonzero(mask)
    win = np.stack([pad[ys + dy, xs + dx] for dy in range(3) for dx in range(3)], axis=1)
    ok = ~np.isnan(win).all(axis=1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(win[ok], axis=1) if ok.any() else np.empty(0, np.float32)
    img[ys[ok], xs[ok]] = med
    return img


class Calibrator:
    """Applies a CalibrationPlan; master arrays are loaded once per plan and cached."""

    def __init__(self, library: Library, plan: CalibrationPlan, cosmetic_k: float | None = None):
        self.plan = plan
        load = lambda c: _load_master(library.path_of(c.record))[0] if c else None   # noqa: E731
        self.dark, self.bias = load(plan.dark), load(plan.bias)
        flat = load(plan.flat)
        self.flat = safe_flat(flat)[0] if flat is not None else None
        self.dark_scale = plan.dark.scale if plan.dark else 1.0
        self.hot = hot_pixel_map(self.dark, cosmetic_k) if cosmetic_k and self.dark is not None else None

    def apply(self, image):
        out = calibrate(image, self.dark, self.bias, None, self.dark_scale)   # flat already made safe
        if self.flat is not None:
            out /= self.flat
        if self.hot is not None:
            out = cosmetic_correct(out, self.hot)
        return out


# --- building from a finished sequence step and in a worker process ------------------------------------
class StepTracker:
    """Collects the files each DARK/BIAS/FLAT/DARKFLAT sequence step saved and announces a
    finished step with `calibration.step_ready` (kind, paths, step_index, complete), so the GUI
    can offer "build master now". Uses only the Sequencer's documented events."""

    def __init__(self, bus):
        self.bus = bus
        self.ready = []                 # announced steps, newest last
        self._cur = None                # (step_index, kind, [paths])
        self._last_saved = None
        bus.subscribe("sequence.saved", self._on_saved)
        bus.subscribe("sequence.progress", self._on_progress)
        bus.subscribe("sequence.finished", self._on_finished)

    def _on_saved(self, topic, path, frame_type, **_):
        self._last_saved = (path, frame_type)

    def _on_progress(self, topic, step_index, **_):
        saved, self._last_saved = self._last_saved, None
        if saved is None:
            return
        if self._cur is not None and self._cur[0] != step_index:
            self._flush(True)
        if self._cur is None:
            self._cur = (step_index, saved[1], [])
        self._cur[2].append(saved[0])

    def _on_finished(self, topic, completed, **_):
        self._flush(completed)

    def _flush(self, complete):
        cur, self._cur = self._cur, None
        if cur is None or cur[1] not in MASTER_TYPES:
            return
        step = {"step_index": cur[0], "kind": cur[1], "paths": list(cur[2]), "complete": complete}
        self.ready.append(step)
        self.bus.emit("calibration.step_ready", **step)


DEFAULT_SUBTRACT = {"BIAS": False, "DARK": False, "DARKFLAT": False, "FLAT": True}


def auto_inputs(library: Library, kind, paths, subtract=None):
    """Masters to subtract while building `kind` from `paths` (`subtract` None: DEFAULT_SUBTRACT,
    i.e. only flats): a matching bias for darks and dark-flats; for flats a dark-flat of the
    flats' exposure that still contains the bias, else a bias. Returns (bias, dark-flat, notes)
    with paths or None."""
    subtract = DEFAULT_SUBTRACT[kind] if subtract is None else subtract
    if kind == "BIAS" or not subtract or not paths:
        return None, None, []
    hdr = FitsRows(paths[0]).header
    mode, exp = mode_from_header(hdr), _exposure(hdr)
    exps = [_exposure(FitsRows(p).header) for p in paths] if kind == "FLAT" else []
    same_exp = exp is not None and all(e is not None and abs(e - exp) <= EXPOSURE_TOL * exp for e in exps)
    if kind == "FLAT" and same_exp:
        for c in library.match("DARKFLAT", mode, exp).candidates:
            if c.ok and not c.record.get("subtracted"):
                return None, str(library.path_of(c.record)), [f"subtracting dark-flat {c.record['file']}"]
    b = library.match("BIAS", mode)
    if b.best:
        return str(library.path_of(b.record)), None, [f"subtracting bias {b.record['file']}"]
    return None, None, [f"no matching master to subtract from the {kind.lower()} frames"]


def _peak_rss_mb():
    """Peak RSS of this process, or None where it cannot be read. Linux: VmHWM, which starts
    afresh at exec; ru_maxrss would carry over the parent's peak into a spawned worker (it
    survives fork + exec). `resource` is POSIX-only (Windows has none): imported here, guarded."""
    try:
        with open("/proc/self/status") as f:
            return int(next(ln for ln in f if ln.startswith("VmHWM")).split()[1]) / 1024
    except (OSError, StopIteration, ValueError):
        pass
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _build_entry(kind, paths, out_path, options, bias, dark, q, cancel_event, measure=False):
    """Worker entry: progress and the result go through `q`. With `measure` (own process only),
    the record gets the worker's peak RSS and peak numpy/Python allocations (tracemalloc)."""
    try:                       # everything: a worker that dies before reporting looks like a crash
        import tracemalloc
        if measure:
            tracemalloc.start()
        rec = build_master(kind, paths, out_path, options, bias, dark,
                           progress=lambda f, m: q.put(("progress", f, m)), cancelled=cancel_event.is_set)
        if measure:
            rec["peak_traced_mb"] = round(tracemalloc.get_traced_memory()[1] / 2**20, 1)
            rss = _peak_rss_mb()
            if rss is not None:
                rec["peak_rss_mb"] = round(rss, 1)
        q.put(("done", rec, None))
    except Cancelled:
        q.put(("cancelled", None, None))
    except BaseException as e:   # noqa: BLE001 - reported to the parent
        q.put(("failed", None, f"{type(e).__name__}: {e}" if not isinstance(e, CalibrationError) else str(e)))


class MasterBuilder:
    """Builds masters in a worker process (one at a time) and registers them in the library.

    Events: `calibration.build` (state "running"/"done"/"failed"/"cancelled", kind, message,
    record), `calibration.progress` (fraction, message), `calibration.library` (entries) after
    every change of the library.
    """

    def __init__(self, bus, library: Library, use_process=True):
        self.bus, self.library, self.use_process = bus, library, use_process
        self._thread = None
        self._cancel = None
        self._proc = None
        self._helper = None             # the build thread when use_process is False

    @property
    def busy(self):
        return self._thread is not None

    def start(self, kind, paths, options: BuildOptions | None = None, subtract=None, bias=None, dark=None):
        """Validate quickly (headers only) and start building. Raises CalibrationError at once
        for bad inputs, RuntimeError if a build is already running."""
        if self._thread is not None:
            raise RuntimeError("a master is already being built")
        paths = [str(p) for p in paths]
        opt = (options or BuildOptions()).validate()
        mode, exp = validate_inputs(kind, [FitsRows(p).header for p in paths], [Path(p).name for p in paths])
        notes = []
        if bias is None and dark is None:
            bias, dark, notes = auto_inputs(self.library, kind, paths, subtract)
        out = self.library.new_path(kind, mode, exp)
        self.bus.emit("calibration.build", state="running", kind=kind, message=f"building master {kind.lower()} "
                      f"from {len(paths)} frames" + (f" ({'; '.join(notes)})" if notes else ""), record=None)
        if self.use_process:       # made here, not in _run: a cancel() right after start() must not get lost
            import multiprocessing as mp
            self._mp = mp.get_context("spawn")
            self._cancel = self._mp.Event()
        else:
            self._cancel = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(kind, paths, out, opt, bias, dark),
                                        name="mosaic-calibration", daemon=True)
        self._thread.start()
        return out

    def cancel(self):
        ev = self._cancel                  # _run may clear it concurrently
        if ev is not None:
            ev.set()

    def wait(self, timeout=None):
        t = self._thread
        if t is not None:
            t.join(timeout)
        return self._thread is None

    def _run(self, kind, paths, out, opt, bias, dark):
        import queue as _queue
        state, rec, msg = "failed", None, ""
        try:
            if self.use_process:
                q = self._mp.Queue()
                proc = self._mp.Process(target=_build_entry, args=(kind, paths, out, opt, bias, dark, q, self._cancel, True),
                                    name="mosaic-calibration-worker", daemon=True)
                proc.start()
                self._proc = proc              # only a started process is joined below
            else:
                q = _queue.Queue()
                self._helper = threading.Thread(target=_build_entry, args=(kind, paths, out, opt, bias, dark, q,
                                                                           self._cancel), daemon=True)
                self._helper.start()
            while True:
                try:
                    what, a, b = q.get(timeout=0.5)
                except _queue.Empty:
                    worker = self._proc if self._proc is not None else self._helper
                    if worker is None or worker.is_alive():
                        continue
                    try:                       # it may have sent its result just before exiting
                        what, a, b = q.get(timeout=1.0)
                    except _queue.Empty:
                        what, a, b = "failed", None, (f"worker process died (exit code {self._proc.exitcode})"
                                                      if self._proc is not None else
                                                      "worker thread died without reporting")
                if what == "progress":
                    self.bus.emit("calibration.progress", fraction=a, message=b)
                    continue
                if what == "done":
                    try:
                        self.library.register(a, root=out.parent)
                    except Exception as e:
                        msg = f"master {kind.lower()} built but not added to the library index: {type(e).__name__}: {e}"
                        break
                    rec, state = a, "done"
                    msg = (f"master {kind.lower()} built from {rec['nframes']} frames in {rec['build_seconds']:.2f} s"
                           f" ({rec['file']})")
                elif what == "cancelled":
                    state, msg = "cancelled", f"master {kind.lower()} build cancelled"
                else:
                    msg = f"master {kind.lower()} build failed: {b}"
                break
        except Exception as e:
            msg = f"master {kind.lower()} build failed: {type(e).__name__}: {e}"
        finally:
            if self._proc is not None:
                self._proc.join(5)
                if self._proc.is_alive():     # a worker that ignored cancel or hangs on I/O
                    self._proc.terminate()
                    self._proc.join(5)
                self._proc = None
            if state != "done":           # never leave a half-built master behind
                for p in (out, out.with_suffix(".part"), out.with_suffix(".json")):
                    try:
                        p.unlink()
                    except OSError:
                        pass
            self._cancel = None
            self._helper = None
            self._thread = None
            self.bus.log(msg, {"done": "info", "cancelled": "warning"}.get(state, "error"))
            self.bus.emit("calibration.build", state=state, kind=kind, message=msg, record=rec)
            if state == "done":
                self.bus.emit("calibration.library", entries=self.library.entries())

    def delete(self, master_id):
        if self.library.remove(master_id):
            self.bus.log(f"master {master_id} deleted")
        self.bus.emit("calibration.library", entries=self.library.entries())


class LiveCalibration:
    """Display-only calibration of live frames. When enabled, every `camera.frame` with
    source "live" is handed to a worker thread (newest frame wins; never queues) that emits
    `calibration.frame` (frame, image, source, plan, applied). The original frame and image are
    never modified; saved files are untouched (the sequencer saves before it emits)."""

    def __init__(self, bus, library: Library, allow_dark_scaling=False, cosmetic_k=None):
        self.bus, self.library = bus, library
        self.allow_dark_scaling = allow_dark_scaling
        self.cosmetic_k = cosmetic_k        # None: no hot-pixel correction; else hot_pixel_map(dark, k)
        self.enabled = False
        self._slot = None
        self._cond = threading.Condition()
        self._cache_key, self._calibrator, self._plan = None, None, None
        self._generation = 0                # bumped by every library change; part of the cache key
        self._thread = threading.Thread(target=self._loop, name="mosaic-live-calibration", daemon=True)
        self._stop = False
        self._thread.start()
        bus.subscribe("camera.frame", self._on_frame)
        bus.subscribe("calibration.library", self._invalidate)

    def set_enabled(self, on):
        self.enabled = bool(on)
        self.bus.emit("calibration.live", enabled=self.enabled)

    def close(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    def _invalidate(self, topic, **_):
        with self._cond:
            self._generation += 1           # a plan being computed right now is not reused afterwards

    def _on_frame(self, topic, frame, image, source, **_):
        if not self.enabled or source != "live":
            return
        with self._cond:
            self._slot = (frame, image)
            self._cond.notify_all()

    def calibrator_for(self, frame):
        mode = mode_from_frame(frame)
        exp = frame.exposure_us / 1e6
        key = (mode, round(exp, 6), self.cosmetic_k, self.allow_dark_scaling, self._generation)
        if key != self._cache_key:
            plan = self.library.plan(mode, exp, allow_dark_scaling=self.allow_dark_scaling)
            self._calibrator = None if plan.empty else Calibrator(self.library, plan, self.cosmetic_k)
            self._cache_key, self._plan = key, plan
        return self._calibrator, self._plan

    def _loop(self):
        while True:
            with self._cond:
                while self._slot is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                (frame, image), self._slot = self._slot, None
            try:
                cal, plan = self.calibrator_for(frame)
                out = cal.apply(image) if cal is not None else image
                self.bus.emit("calibration.frame", frame=frame, image=out, source="live", plan=plan,
                              applied=cal is not None)
            except Exception as e:
                self._cache_key = None
                self.bus.log(f"live calibration failed: {type(e).__name__}: {e}", "error")
                self.bus.emit("calibration.frame", frame=frame, image=image, source="live", plan=None, applied=False)
