"""Deep-sky stacking: calibrate, register and combine light frames into one float32 image.

Steps (`stack`):

1. Frames the session library marks rejected (`FrameInfo.rejected`: the user's "reject", or
   automatic grading flags the user did not overrule) are skipped unless `include_rejected`.
   Frames that are not LIGHT frames, or have another size or binning than most, are refused.
2. Prepare (worker processes, one task per frame): read the raw file (never modified),
   calibrate it with the calibration library's plan for its mode and exposure
   (`calibration.Library.plan` + `Calibrator`), detect stars (`registration.detect_stars`),
   and write the calibrated frame to a work folder.
3. Reference: the user's choice, else the frame with the smallest median HFR among frames with
   enough stars.
4. Register and warp (worker processes): each frame is registered to the reference and
   resampled onto its grid; pixels the frame does not cover are stored as NaN, so they do not
   count. A frame that cannot be registered is left out, with the reason.
5. Normalisation per frame (x -> a x + b): "additive" matches the background (median) to the
   reference's; "additive+scale" also multiplies by the photometric scale, the median of the
   reference / frame flux ratios of the matched stars (falls back to 1 with a note when fewer
   than 3 pairs). Weights: "noise" 1 / (a * noise)^2, "hfr" 1 / HFR^2, or "none"; scaled so the
   largest is 1.
6. Combine (worker processes, in row strips of `strip_rows`): average (weighted mean), median
   (weights ignored), kappa-sigma (iterative clipping around the median, weighted mean of the
   kept values) or winsorized (as kappa-sigma, with sigma from a winsorized standard deviation).
   Every output pixel depends only on its own column through the stack, so strips give
   exactly the same result as the whole array (tested).
7. Output: the float32 stack, a weight map (sum of the weights of the values kept per pixel;
   0 where nothing covered it) and a JSON sidecar with the provenance of every frame.

Memory: only the prepared frames on disk (4 bytes per pixel per frame in the work folder,
removed afterwards) and, per worker, one strip of the stack are needed; `memory_mb` bounds the
strips of all workers together.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from qhy178 import analysis

from .calibration import Calibrator, Cancelled, FitsRows, Library, Mode, mode_from_header
from .fitsio import read_fits
from .registration import (INTERPOLATIONS, MODELS, Registrar, RegistrationOptions, StarList, detect_stars,
                           flux_scale, identity, warp)

METHODS = ("average", "median", "kappa-sigma", "winsorized")
WEIGHTINGS = ("noise", "hfr", "none")
NORMALIZATIONS = ("additive+scale", "additive", "none")
DEFAULT_MEMORY_MB = 256
BYTES_PER_STACKED_PIXEL = 64       # combine(): measured <= 52 B (sorted copy, order, weights, sums) + float32 stack
WINSOR_CUT = 1.5                   # winsorization at +-1.5 sigma; 1.134 corrects the sigma of a normal distribution
WINSOR_CORR = 1.134


class StackError(ValueError):
    """Inputs or options that cannot be stacked (the message names the offending file)."""


def default_workers():
    """Worker processes: half the cores, 1..4 (the capture machine has other work)."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


@dataclass
class StackOptions:
    method: str = "kappa-sigma"
    kappa_low: float = 3.0
    kappa_high: float = 3.0
    iterations: int = 5
    weighting: str = "noise"
    normalization: str = "additive+scale"
    interpolation: str = "lanczos4"
    reference: Optional[str] = None          # path of the reference frame; None: best HFR
    calibrate: bool = True
    allow_dark_scaling: bool = False
    cosmetic_k: Optional[float] = None       # hot-pixel correction from the master dark (calibration.hot_pixel_map)
    include_rejected: bool = False           # also stack frames the session library rejected
    registration: RegistrationOptions = field(default_factory=RegistrationOptions)
    max_stars: int = 150                     # stars detected per frame
    memory_mb: float = DEFAULT_MEMORY_MB     # combine strips, all workers together
    strip_rows: Optional[int] = None         # None: from memory_mb
    workers: Optional[int] = None            # None: default_workers(); 0: in this process

    def validate(self):
        for name, value, allowed in (("method", self.method, METHODS), ("weighting", self.weighting, WEIGHTINGS),
                                     ("normalization", self.normalization, NORMALIZATIONS),
                                     ("interpolation", self.interpolation, tuple(INTERPOLATIONS)),
                                     ("registration model", self.registration.model, MODELS)):
            if value not in allowed:
                raise StackError(f"{name} must be one of {', '.join(allowed)}")
        if not (self.kappa_low > 0 and self.kappa_high > 0):
            raise StackError("kappa must be > 0")
        if self.iterations < 1:
            raise StackError("iterations must be >= 1")
        if self.strip_rows is not None and self.strip_rows < 1:
            raise StackError("strip_rows must be >= 1")
        self.registration.validate()
        return self

    @property
    def clipping(self):
        return self.method in ("kappa-sigma", "winsorized")


# --- per-pixel combination -------------------------------------------------------------------------
def combine(stack, weights, method="kappa-sigma", kappa_low=3.0, kappa_high=3.0, iterations=5):
    """Combine `stack` (n, rows, cols) float32 along axis 0; NaN marks a value that does not count
    (not covered). `weights` (n,) per frame.

    Returns (image float32, weight sum float32, kept count int32, rejected per frame (n,) int64).
    Pixels with no value are NaN with weight 0.

    The values of each pixel are sorted (NaN last). Clipping always keeps an interval of the
    sorted values, tracked as [lo, hi) indices; sums over it come from cumulative sums (float64).
    kappa-sigma: centre = median of the kept values, sigma = their standard deviation; values
    below centre - kappa_low sigma or above centre + kappa_high sigma are dropped, until nothing
    changes or `iterations` rounds. winsorized: the same, but sigma is computed once from all the
    values winsorized at centre +- 1.5 sigma (iterated, times 1.134); recomputing it from the kept
    values would shrink it each round (a truncated sample) and reject ever more (measured: up to
    5 of 8 pure-noise values). Clipping needs 3 or more values.
    The result is the weighted mean of the kept values (median: the plain median).
    """
    if method not in METHODS:
        raise StackError(f"method must be one of {', '.join(METHODS)}")
    stack = np.asarray(stack, np.float32)
    n = stack.shape[0]
    w = np.asarray(weights, np.float64)
    order = np.argsort(stack, axis=0, kind="stable")
    s = np.take_along_axis(stack, order, 0)
    nvalid = n - np.count_nonzero(np.isnan(stack), axis=0)
    k = np.arange(n).reshape((n,) + (1,) * (stack.ndim - 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        if method == "median":
            m1 = _take(s, np.maximum((nvalid - 1) // 2, 0)).astype(np.float64)
            m2 = _take(s, np.minimum(nvalid // 2, n - 1))
            img = np.where(nvalid > 0, 0.5 * (m1 + m2), np.nan)
            wsum = np.where(k < nvalid, w[order], 0.0).sum(axis=0)
            return img.astype(np.float32), wsum.astype(np.float32), nvalid.astype(np.int32), np.zeros(n, np.int64)
        lo = np.zeros(nvalid.shape, np.int64)
        hi = nvalid.astype(np.int64)
        if method in ("kappa-sigma", "winsorized") and n >= 3:
            cs = _cumsum(s)
            cs2 = _cumsum(np.square(s, dtype=np.float64))
            wsig = None
            for _ in range(int(iterations)):
                cnt = hi - lo
                active = cnt >= 3
                if not active.any():
                    break
                centre = 0.5 * (_take(s, lo + np.maximum(cnt - 1, 0) // 2).astype(np.float64) +
                                _take(s, np.minimum(lo + cnt // 2, n - 1)))
                mean = (_take(cs, hi) - _take(cs, lo)) / cnt
                sigma = np.sqrt(np.maximum((_take(cs2, hi) - _take(cs2, lo)) / cnt - mean * mean, 0.0))
                if method == "winsorized":
                    if wsig is None:                # once, from every value: winsorizing tames the outliers
                        wsig = _winsorized_sigma(s, k, lo, hi, cnt, centre, sigma)
                    sigma = wsig
                low, high = centre - kappa_low * sigma, centre + kappa_high * sigma
                new_lo = np.maximum(lo, (s < low).sum(axis=0))
                new_hi = np.minimum(hi, (s <= high).sum(axis=0))
                keep_old = ~active | (new_hi - new_lo < 1)
                new_lo = np.where(keep_old, lo, new_lo)
                new_hi = np.where(keep_old, hi, new_hi)
                if np.array_equal(new_lo, lo) and np.array_equal(new_hi, hi):
                    break
                lo, hi = new_lo, new_hi
            del cs, cs2
        ws = w[order]
        csw = _cumsum(ws)
        cswx = _cumsum(np.where(k < nvalid, ws * s, 0.0))
        wsum = _take(csw, hi) - _take(csw, lo)
        img = (_take(cswx, hi) - _take(cswx, lo)) / wsum
        img = np.where(hi > lo, img, np.nan)
        rej_mask = (k < lo) | ((k >= hi) & (k < nvalid))
        rejected = np.bincount(order[rej_mask], minlength=n).astype(np.int64)
    return img.astype(np.float32), wsum.astype(np.float32), (hi - lo).astype(np.int32), rejected


def _take(a, idx):
    return np.take_along_axis(a, idx[None], 0)[0]


def _cumsum(a):
    out = np.empty((a.shape[0] + 1,) + a.shape[1:])
    out[0] = 0
    np.cumsum(a, axis=0, dtype=np.float64, out=out[1:])
    return out


def _winsorized_sigma(s, k, lo, hi, cnt, centre, sigma, rounds=10):
    """Sample standard deviation of the kept values [lo, hi) after winsorizing them at
    centre +- 1.5 sigma, times 1.134 (unbiased for normal data), iterated until it changes by
    less than 0.05%."""
    inside = (k >= lo) & (k < hi)
    for _ in range(rounds):
        x = np.clip(s, centre - WINSOR_CUT * sigma, centre + WINSOR_CUT * sigma)
        x = np.where(inside, x, 0.0)
        m = x.sum(axis=0) / cnt
        var = ((x * x).sum(axis=0) / cnt - m * m) * cnt / np.maximum(cnt - 1, 1)     # sample variance
        new = WINSOR_CORR * np.sqrt(np.maximum(var, 0.0))
        done = not np.any(np.abs(new - sigma) > 5e-4 * sigma)      # NaN (no values) counts as done
        sigma = new
        if done:
            break
    return sigma


def strip_rows_for(n_frames, width, memory_mb=DEFAULT_MEMORY_MB):
    """Rows per strip so one combine() stays within about `memory_mb`."""
    per_row = max(1, n_frames) * width * BYTES_PER_STACKED_PIXEL
    return max(1, int(memory_mb * 1024 * 1024 // per_row))


# --- input selection ---------------------------------------------------------------------------------
@dataclass
class FrameIn:
    path: str
    header: dict
    mode: Mode
    exposure_s: float


def select_frames(paths, session_library=None, include_rejected=False):
    """(kept paths, skipped [(path, reason)]): frames the session library rejects are skipped
    unless include_rejected. Frames the library does not know are kept."""
    kept, skipped = [], []
    for p in paths:
        f = session_library.frame(p) if session_library is not None else None
        if f is not None and f.rejected and not include_rejected:
            why = "rejected in Sessions" if f.decision == "reject" else f"flagged in Sessions ({'; '.join(f.flags)})"
            skipped.append((str(p), why))
        else:
            kept.append(str(p))
    return kept, skipped


def read_inputs(paths):
    """Headers of the light frames; refuses non-LIGHT frames, masters and stacks, and frames of
    another size or binning than most (the message names the file)."""
    frames = []
    for p in paths:
        name = Path(p).name
        try:
            hdr = FitsRows(p).header
        except (OSError, ValueError) as e:
            raise StackError(f"{name}: {e}") from None
        if hdr.get("MASTER") is True or hdr.get("STACKED") is True:
            raise StackError(f"{name} is a master or a stack, not a light frame")
        ftype = hdr.get("FRAMETYP")
        if isinstance(ftype, str) and ftype and ftype != "LIGHT":
            raise StackError(f"{name} is a {ftype} frame, not LIGHT")
        try:
            mode = mode_from_header(hdr)
        except ValueError:
            mode = Mode(int(hdr["NAXIS1"]), int(hdr["NAXIS2"]), 0, int(hdr.get("XBINNING", 1)), 0, 0, 0, 0)
        exp = hdr.get("EXPTIME", hdr.get("EXPOSURE"))
        frames.append(FrameIn(str(p), hdr, mode, float(exp) if exp is not None else 0.0))
    if not frames:
        raise StackError("no frames to stack")
    for attr, label in (("width", "width"), ("height", "height"), ("bin", "binning")):
        values = [getattr(f.mode, attr) for f in frames]
        common = Counter(values).most_common(1)[0][0]
        for f, v in zip(frames, values):
            if v != common:
                raise StackError(f"{Path(f.path).name}: {label} is {v}, the other frames have {common}")
    return frames


def calibration_plans(frames, calib_library: Library | None, allow_dark_scaling=False):
    """{(mode, exposure): plan or None} for the frames' acquisition modes (None: no library, a
    header without acquisition keywords, or nothing matched)."""
    plans = {}
    for f in frames:
        key = (f.mode, round(f.exposure_s, 6))
        if key in plans:
            continue
        plan = None
        if calib_library is not None and f.mode.bits:
            plan = calib_library.plan(f.mode, f.exposure_s, allow_dark_scaling=allow_dark_scaling)
            if plan.empty:
                plan = None
        plans[key] = plan
    return plans


# --- worker tasks (module level: they run in spawned processes) ----------------------------------------
_CALIBRATORS = {}
_REGISTRARS = {}


def _calibrator(calib):
    """A cached Calibrator for (storage root, plan, cosmetic_k), or None."""
    if calib is None:
        return None
    root, plan, k = calib
    key = (root, plan.ids(), k)
    if key not in _CALIBRATORS:
        _CALIBRATORS.clear()
        _CALIBRATORS[key] = Calibrator(Library(root), plan, k)
    return _CALIBRATORS[key]


def prepare_frame(index, path, work, calib, max_stars):
    """Calibrate one frame, detect its stars, store it in `work`. Returns a dict (with "error"
    instead of "stars" when the frame cannot be read or calibrated)."""
    t0 = time.perf_counter()
    try:
        raw, _hdr = read_fits(path)
        if raw.ndim != 2:
            raise StackError("not a 2-D image")
    except (OSError, ValueError) as e:
        return {"index": index, "stars": None, "error": f"cannot read: {e}"}
    cal = _calibrator(calib)
    data = cal.apply(raw) if cal is not None else raw.astype(np.float32)
    sat = analysis.saturation_level(raw.dtype) if raw.dtype.kind == "u" else None
    stars = detect_stars(data, max_stars=max_stars, saturation=sat, sat_img=raw if sat is not None else None)
    np.save(Path(work) / f"cal_{index:04d}.npy", data)
    return {"index": index, "stars": stars, "ms": round((time.perf_counter() - t0) * 1000, 1)}


def register_frame(index, work, stars, ref_key, ref_stars, reg_options, interpolation, is_ref):
    """Register a prepared frame to the reference, warp it onto the reference grid (NaN where it
    does not cover) and store it in `work`. Returns a dict (registration, photometric scale)."""
    t0 = time.perf_counter()
    cal_path = Path(work) / f"cal_{index:04d}.npy"
    if is_ref:
        reg = identity(stars)
    else:
        if _REGISTRARS.get("key") != ref_key:
            _REGISTRARS.clear()
            _REGISTRARS.update(key=ref_key, registrar=Registrar(ref_stars, reg_options))
        reg = _REGISTRARS["registrar"].register(stars)
    out = {"index": index, "registration": reg.to_dict(), "scale": None, "coverage": 0.0}
    if reg.ok:
        data = np.load(cal_path)
        if not is_ref:
            data, cov = warp(data, reg.matrix, ref_stars.shape, interpolation)
            data[~cov] = np.nan
            out["coverage"] = float(cov.mean())
        else:
            out["coverage"] = 1.0
        tmp = Path(work) / f"reg_{index:04d}.part.npy"
        np.save(tmp, data)
        tmp.replace(Path(work) / f"reg_{index:04d}.npy")
        out["scale"] = flux_scale(stars, ref_stars, reg)
    cal_path.unlink(missing_ok=True)
    out["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


def combine_rows(work, items, r0, r1, method, kappa_low, kappa_high, iterations):
    """combine() of rows r0:r1 of the registered frames; items: [(index, a, b, weight)], each frame
    normalised as a x + b first."""
    stack = None
    for j, (i, a, b, _w) in enumerate(items):
        mm = np.load(Path(work) / f"reg_{i:04d}.npy", mmap_mode="r")
        if stack is None:
            stack = np.empty((len(items), r1 - r0, mm.shape[1]), np.float32)
        stack[j] = mm[r0:r1]
        del mm
        if a != 1.0:
            stack[j] *= np.float32(a)
        if b != 0.0:
            stack[j] += np.float32(b)
    weights = np.array([it[3] for it in items], np.float64)
    img, wsum, kept, rej = combine(stack, weights, method, kappa_low, kappa_high, iterations)
    return r0, img, wsum, kept, rej


def _worker_init():
    try:
        import cv2
        cv2.setNumThreads(2)        # several workers: do not oversubscribe the cores
    except Exception:   # noqa: BLE001 - best effort
        pass


class _Runner:
    """Runs tasks in a spawned process pool (workers > 0) or inline; yields results as they
    complete, checking `cancelled` in between."""

    def __init__(self, workers, cancelled):
        self.cancelled = cancelled
        self.pool = None
        if workers:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            self.pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_worker_init)

    def run(self, fn, jobs):
        if self.pool is None:
            for job in jobs:
                if self.cancelled():
                    raise Cancelled
                yield fn(*job)
            return
        from concurrent.futures import FIRST_COMPLETED, wait
        pending = {self.pool.submit(fn, *job) for job in jobs}
        try:
            while pending:
                done, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                if self.cancelled():
                    raise Cancelled
                for fut in done:
                    yield fut.result()
        finally:
            for fut in pending:
                fut.cancel()

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None


# --- the whole stack ----------------------------------------------------------------------------------
def stack(paths, out_path, options: StackOptions | None = None, calib_library: Library | None = None,
          session_library=None, progress: Callable[[float, str], None] | None = None,
          cancelled: Callable[[], bool] | None = None, work_dir=None):
    """Stack `paths` into a float32 FITS at `out_path`. Returns (record dict, image).

    Also written: `<out>_weights.fits` (weight map) and `<out>.json` (the record). Raises
    StackError for bad inputs, Cancelled when cancelled.
    """
    opt = (options or StackOptions()).validate()
    progress = progress or (lambda f, m: None)
    cancelled = cancelled or (lambda: False)
    t0 = time.perf_counter()
    out_path = Path(out_path)
    kept_paths, skipped = select_frames([str(p) for p in paths], session_library, opt.include_rejected)
    frames = read_inputs(kept_paths)
    if opt.reference is not None and str(opt.reference) not in kept_paths:
        why = " (it is rejected in Sessions)" if any(p == str(opt.reference) for p, _ in skipped) else ""
        raise StackError(f"the reference {Path(opt.reference).name} is not among the frames to stack{why}")
    plans = calibration_plans(frames, calib_library if opt.calibrate else None, opt.allow_dark_scaling)
    storage_root = str(calib_library.root.parent.parent) if calib_library is not None else None
    n = len(frames)
    h, w = frames[0].mode.height, frames[0].mode.width
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".mosaic-stack-", dir=work_dir or out_path.parent))
    workers = default_workers() if opt.workers is None else int(opt.workers)
    need = (n + max(1, workers)) * h * w * 4         # every calibrated frame, then registered (replacing it)
    free = shutil.disk_usage(work).free
    runner = None
    try:
        if free < need:
            raise StackError(f"not enough disk space in {work.parent}: the work files need about "
                             f"{need / 2**30:.1f} GiB, {free / 2**30:.1f} GiB free")
        runner = _Runner(min(workers, n), cancelled)
        # 1. calibrate + stars
        jobs = []
        for i, f in enumerate(frames):
            plan = plans[(f.mode, round(f.exposure_s, 6))]
            jobs.append((i, f.path, str(work), (storage_root, plan, opt.cosmetic_k) if plan else None, opt.max_stars))
        prepared = {}
        for r in runner.run(prepare_frame, jobs):
            prepared[r["index"]] = r
            progress(0.35 * len(prepared) / n, f"calibrated and measured {len(prepared)}/{n}")
        unreadable = [(frames[i].path, p["error"]) for i, p in sorted(prepared.items()) if p["stars"] is None]
        if len(unreadable) == n:
            raise StackError(f"no frame could be read ({Path(unreadable[0][0]).name}: {unreadable[0][1]})")
        # 2. reference
        ref_i = _pick_reference(frames, prepared, opt)
        ref_stars = prepared[ref_i]["stars"]
        if len(ref_stars) < opt.registration.min_stars:
            raise StackError(f"the reference {Path(frames[ref_i].path).name} has only {len(ref_stars)} stars "
                             f"(need {opt.registration.min_stars})")
        # 3. register + warp
        ref_key = f"{frames[ref_i].path}:{uuid.uuid4().hex}"
        readable = [i for i in range(n) if prepared[i]["stars"] is not None]
        jobs = [(i, str(work), prepared[i]["stars"], ref_key, ref_stars, opt.registration, opt.interpolation,
                 i == ref_i) for i in readable]
        registered = {}
        for r in runner.run(register_frame, jobs):
            registered[r["index"]] = r
            progress(0.35 + 0.25 * len(registered) / len(readable), f"registered {len(registered)}/{len(readable)}")
        used = [i for i in readable if registered[i]["registration"]["ok"]]
        failed = unreadable + [(frames[i].path, f"registration: {registered[i]['registration']['reason']}")
                               for i in readable if i not in used]
        # 4. normalisation and weights
        norm, notes = _normalisation(frames, prepared, registered, used, ref_i, opt)
        # 5. combine in strips
        rows = opt.strip_rows or strip_rows_for(len(used), w, opt.memory_mb / max(1, min(workers, n)))
        items = [(i, *norm[i]) for i in used]
        image = np.empty((h, w), np.float32)
        wmap = np.empty((h, w), np.float32)
        rejected = np.zeros(len(used), np.int64)
        kept_values = 0
        jobs = [(str(work), items, r0, min(h, r0 + rows), opt.method, opt.kappa_low, opt.kappa_high, opt.iterations)
                for r0 in range(0, h, rows)]
        done_rows = 0
        for r0, img, wsum, kept, rej in runner.run(combine_rows, jobs):
            image[r0:r0 + len(img)] = img
            wmap[r0:r0 + len(img)] = wsum
            rejected += rej
            kept_values += int(kept.sum())
            done_rows += len(img)
            progress(0.6 + 0.37 * done_rows / h, f"combined rows {done_rows}/{h}")
    finally:
        if runner is not None:
            runner.close()
        shutil.rmtree(work, ignore_errors=True)
    uncovered = ~np.isfinite(image)
    image[uncovered] = 0.0
    wmap[uncovered] = 0.0
    rec = _record(frames, prepared, registered, norm, used, ref_i, rejected, kept_values, skipped, failed, notes,
                  plans, opt, out_path, h, w, t0, int(uncovered.sum()))
    _write_stack(out_path, image, wmap, rec, frames[ref_i].header)
    progress(1.0, "written")
    return rec, image


def _pick_reference(frames, prepared, opt):
    if opt.reference is not None:
        i = next(i for i, f in enumerate(frames) if f.path == str(opt.reference))
        if prepared[i]["stars"] is None:
            raise StackError(f"the reference {Path(frames[i].path).name}: {prepared[i]['error']}")
        return i
    good = [i for i, p in prepared.items()
            if p["stars"] is not None and len(p["stars"]) >= opt.registration.min_stars]
    if not good:
        best = max(len(p["stars"]) for p in prepared.values() if p["stars"] is not None)
        raise StackError(f"no frame has enough stars to be the reference (most: {best}, need "
                         f"{opt.registration.min_stars})")
    return min(good, key=lambda i: (prepared[i]["stars"].median_hfr, -len(prepared[i]["stars"]), i))


def _normalisation(frames, prepared, registered, used, ref_i, opt):
    """{index: (a, b, weight)} with the frame normalised as a x + b, and notes."""
    notes = []
    ref = prepared[ref_i]["stars"]
    out, raw_w = {}, {}
    for i in used:
        st = prepared[i]["stars"]
        a = 1.0
        if opt.normalization == "additive+scale" and i != ref_i:
            sc = registered[i]["scale"]
            if sc is None or not sc > 0:
                notes.append(f"{Path(frames[i].path).name}: too few matched stars for the photometric scale; "
                             f"scale 1 used")
            else:
                a = sc
        b = 0.0 if opt.normalization == "none" else ref.bg - a * st.bg
        if opt.weighting == "noise":
            raw_w[i] = 1.0 / max(a * st.noise, 1e-12) ** 2
        elif opt.weighting == "hfr":
            hfr = st.median_hfr
            raw_w[i] = 1.0 / hfr ** 2 if hfr == hfr and hfr > 0 else 0.0
        else:
            raw_w[i] = 1.0
        out[i] = (a, b)
    top = max(raw_w.values()) or 1.0
    return {i: (a, b, raw_w[i] / top) for i, (a, b) in out.items()}, notes


def _record(frames, prepared, registered, norm, used, ref_i, rejected, kept_values, skipped, failed, notes,
            plans, opt, out_path, h, w, t0, uncovered):
    rej_of = dict(zip(used, rejected.tolist()))
    per = []
    for i, f in enumerate(frames):
        st = prepared[i]["stars"]
        plan = plans[(f.mode, round(f.exposure_s, 6))]
        e = {"path": f.path, "used": i in norm, "exposure_s": f.exposure_s,
             "calibration": plan.describe() if plan else "none"}
        if st is None:
            e["error"] = prepared[i]["error"]
            per.append(e)
            continue
        e.update(stars=len(st), hfr=st.median_hfr, bg=st.bg, noise=st.noise,
                 registration=registered[i]["registration"], coverage=registered[i]["coverage"])
        if i in norm:
            a, b, wt = norm[i]
            e.update(scale=a, offset=b, weight=wt, rejected_fraction=rej_of[i] / float(h * w))
        per.append(e)
    total_values = sum(registered[i]["coverage"] for i in used) * h * w
    times = [t for t in (_frame_time(f.header) for f in frames) if t is not None]
    return {
        "id": uuid.uuid4().hex[:12], "file": out_path.name, "weights_file": _weights_path(out_path).name,
        "width": w, "height": h, "binning": frames[ref_i].mode.bin, "reference": frames[ref_i].path, "nframes": len(used),
        "ninput": len(frames) + len(skipped),
        "method": opt.method, "kappa_low": opt.kappa_low if opt.clipping else None,
        "kappa_high": opt.kappa_high if opt.clipping else None,
        "iterations": opt.iterations if opt.clipping else None, "weighting": opt.weighting,
        "normalization": opt.normalization, "interpolation": opt.interpolation,
        "registration_model": opt.registration.model, "mirror": opt.registration.mirror,
        "rejected_fraction": 1.0 - kept_values / total_values if total_values else 0.0,
        "uncovered_pixels": uncovered,
        "total_exposure_s": float(sum(frames[i].exposure_s for i in used)),
        "frames": per, "skipped": [{"path": p, "reason": r} for p, r in skipped + failed], "notes": notes,
        "frames_start": min(times) if times else None, "frames_end": max(times) if times else None,
        "created": time.time(), "seconds": round(time.perf_counter() - t0, 2),
    }


def _frame_time(hdr):
    v = hdr.get("DATE-OBS")
    if not isinstance(v, str) or not v:
        return None
    try:
        t = _dt.datetime.fromisoformat(v.replace("Z", ""))
    except ValueError:
        return None
    return t.replace(tzinfo=_dt.timezone.utc).timestamp() if t.tzinfo is None else t.timestamp()


def _iso(t):
    return _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") if t else None


def _weights_path(out_path):
    p = Path(out_path)
    return p.with_name(p.stem + "_weights" + p.suffix)


def _write_stack(out_path, image, wmap, rec, ref_header):
    from qhy178.io import write_fits
    out_path = Path(out_path)
    hdr = {k: ref_header[k] for k in ("OBJECT", "INSTRUME", "TELESCOP", "FOCALLEN", "APTDIA", "XPIXSZ", "YPIXSZ",
                                       "GAIN", "OFFSET", "XBINNING", "YBINNING", "XORGSUBF", "YORGSUBF", "BITDEPTH",
                                       "SITELAT", "SITELONG", "OBSERVER", "OBJCTRA", "OBJCTDEC") if k in ref_header}
    # the mosaic keywords (MOSPLAN, MOSPANEL, MOSPRA/MOSPDEC, ...: which panel this is and where it
    # was planned) and the reference frame's celestial WCS: the stack is on the reference's pixel
    # grid, so that WCS describes the stack too
    from .assembly import WCS_KEY, has_celestial_wcs
    hdr.update({k: v for k, v in ref_header.items() if str(k).startswith("MOS")})
    if has_celestial_wcs(ref_header):
        hdr.update({k: v for k, v in ref_header.items() if WCS_KEY.match(str(k))})
    used = [f for f in rec["frames"] if f["used"]]
    hdr.update({
        "IMAGETYP": "Light Frame", "FRAMETYP": "LIGHT", "STACKED": (True, "registered and combined by mosaic"),
        "NCOMBINE": (rec["nframes"], "frames combined"), "COMBMETH": rec["method"],
        "TOTALEXP": (rec["total_exposure_s"], "[s] sum of the exposures combined"),
        "NORMMETH": rec["normalization"], "WGHTMETH": rec["weighting"], "REGMODEL": rec["registration_model"],
        "INTERP": rec["interpolation"], "REFFRAME": Path(rec["reference"]).name[:68],
        "CLIPREJ": (float(round(rec["rejected_fraction"], 6)), "fraction of values rejected"),
    })
    if ref_header.get("EXPTIME") is not None:
        hdr["EXPTIME"] = (float(ref_header["EXPTIME"]), "[s] of the reference frame")
    if rec["kappa_low"] is not None:
        hdr["CLIPKAPL"] = (float(rec["kappa_low"]), "low rejection kappa")
        hdr["CLIPKAPH"] = (float(rec["kappa_high"]), "high rejection kappa")
        hdr["CLIPITER"] = (int(rec["iterations"]), "max clipping iterations")
    if rec["frames_start"]:
        hdr["DATE-OBS"] = (_iso(rec["frames_start"]), "UTC start of the first frame")
        hdr["DATE-END"] = (_iso(rec["frames_end"]), "UTC start of the last frame")
    hdr["DATE"] = (_iso(rec["created"]), "UTC stack creation")
    hdr["STACKID"] = rec["id"]
    for i, f in enumerate(used[:999], 1):
        hdr[f"IMCMB{i:03d}"] = Path(f["path"]).name[:68]
    hdr["SWCREATE"] = "mosaic stacking"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".part")
    write_fits(tmp, image, hdr)
    tmp.replace(out_path)
    wp = _weights_path(out_path)
    whdr = {"IMAGETYP": "Weight Map", "STACKID": rec["id"], "SWCREATE": "mosaic stacking",
            "WMAPDEF": ("sum of weights kept", "normalised frame weights; 0: not covered")}
    tmp = wp.with_suffix(".part")
    write_fits(tmp, wmap, whdr)
    tmp.replace(wp)
    out_path.with_suffix(".json").write_text(json.dumps(rec, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    raise TypeError(type(o).__name__)


def default_output(storage_root, target, method, nframes, when=None) -> Path:
    """<storage root>/stacks/<target>_<method>_<n>x_<yyyymmdd_hhmmss>.fits (never an existing file)."""
    from .storage import safe_name
    when = when or _dt.datetime.now()
    base = Path(storage_root).expanduser() / "stacks"
    name = f"{safe_name(target or 'stack')}_{method}_{nframes}x_{when.strftime('%Y%m%d_%H%M%S')}"
    p, i = base / f"{name}.fits", 1
    while p.exists():
        p, i = base / f"{name}_{i}.fits", i + 1
    return p


# --- running it for the GUI -------------------------------------------------------------------------
class StackRunner:
    """Runs one stack at a time: a thread here drives worker processes (StackOptions.workers).

    Events: `stack.state` (state "running"/"done"/"failed"/"cancelled", message, record, image)
    and `stack.progress` (fraction, message).
    """

    def __init__(self, bus, calib_library: Library | None = None, session_library=None):
        self.bus, self.calib_library, self.session_library = bus, calib_library, session_library
        self._thread = None
        self._cancel = None
        self.last = None            # (record, image) of the last finished stack

    @property
    def busy(self):
        return self._thread is not None

    def start(self, paths, out_path, options: StackOptions | None = None):
        """Check the options and headers now (StackError at once), then stack in the background."""
        if self._thread is not None:
            raise RuntimeError("a stack is already running")
        opt = (options or StackOptions()).validate()
        kept, _skipped = select_frames([str(p) for p in paths], self.session_library, opt.include_rejected)
        read_inputs(kept)
        self._cancel = threading.Event()
        self.bus.emit("stack.state", state="running", message=f"stacking {len(kept)} frames ({opt.method})",
                      record=None, image=None)
        self._thread = threading.Thread(target=self._run, args=(list(paths), Path(out_path), opt, self._cancel),
                                        name="mosaic-stack", daemon=True)
        self._thread.start()
        return Path(out_path)

    def cancel(self):
        ev = self._cancel
        if ev is not None:
            ev.set()

    def wait(self, timeout=None):
        t = self._thread
        if t is not None:
            t.join(timeout)
        return self._thread is None

    def _run(self, paths, out, opt, cancel):
        state, rec, image, msg = "failed", None, None, ""
        try:
            rec, image = stack(paths, out, opt, self.calib_library, self.session_library,
                               progress=lambda f, m: self.bus.emit("stack.progress", fraction=f, message=m),
                               cancelled=cancel.is_set)
            state = "done"
            msg = (f"stacked {rec['nframes']} of {rec['ninput']} frames ({rec['method']}) in {rec['seconds']:.1f} s"
                   f" -> {out.name}")
            if rec["skipped"]:
                msg += f"; {len(rec['skipped'])} left out"
            self.last = (rec, image)
        except Cancelled:
            state, msg = "cancelled", "stacking cancelled"
        except StackError as e:
            msg = f"stacking failed: {e}"
        except Exception as e:   # noqa: BLE001 - reported on the bus
            msg = f"stacking failed: {type(e).__name__}: {e}"
        finally:
            self._cancel = None
            self._thread = None
            self.bus.log(msg, {"done": "info", "cancelled": "warning"}.get(state, "error"))
            self.bus.emit("stack.state", state=state, message=msg, record=rec, image=image)
