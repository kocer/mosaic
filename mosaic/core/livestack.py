"""Live stacking (EAA): every LIGHT frame the sequencer saves is calibrated, registered to the
first good frame and added to a running weighted mean, shown while the sequence runs.

`LiveStacker` follows `sequence.saved` (LIGHT frames only) and works on its own thread; frames
queue up (paths only) and are all processed in order. Per frame: read the saved file (never
modified), calibrate with the calibration library's plan (as `stacking` does), detect stars,
register to the reference (the first frame with enough stars), warp onto its grid, normalise
(background, and photometric scale from the matched stars) and add it.

Outlier guard: per pixel the running weighted mean and variance (weighted Welford update). Once
`guard_after` frames are in, a value further than kappa * sigma from the running mean is left
out for that pixel, sigma being the running standard deviation but at least the frame's own
background noise (early variances are unreliable). Frames are refused, with a reason, when they
cannot be read or registered, have another size than the reference, or their median HFR is
above `max_hfr_ratio` x the reference's.

Events: `stack.live` (image, frames_used, frames_rejected, rejected, last, reference, pending,
total_exposure_s, binning) after every frame, `stack.live_state` (enabled, frames_used) on enable,
disable and reset.
"""
from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from qhy178 import analysis

from .calibration import Calibrator, Library, mode_from_header
from .fitsio import read_fits
from .registration import Registrar, RegistrationOptions, detect_stars, flux_scale, warp
from .stacking import NORMALIZATIONS, WEIGHTINGS, StackError


@dataclass
class LiveStackOptions:
    kappa: float = 3.0
    guard_after: int = 3                    # frames in the stack before the per-pixel guard starts
    weighting: str = "noise"                # "noise", "hfr" or "none" (as in stacking)
    normalization: str = "additive+scale"   # as in stacking
    interpolation: str = "lanczos4"
    calibrate: bool = True
    allow_dark_scaling: bool = False
    cosmetic_k: Optional[float] = None
    max_hfr_ratio: Optional[float] = 2.0    # refuse frames whose HFR is above this x the reference's
    max_stars: int = 150
    reset_on_start: bool = True             # a new sequence (idle -> running) starts a new stack
    keep_rejected: int = 50                 # rejected frames listed in `stack.live`, newest last
    registration: RegistrationOptions = field(default_factory=RegistrationOptions)

    def validate(self):
        if self.weighting not in WEIGHTINGS:
            raise StackError(f"weighting must be one of {', '.join(WEIGHTINGS)}")
        if self.normalization not in NORMALIZATIONS:
            raise StackError(f"normalization must be one of {', '.join(NORMALIZATIONS)}")
        if not self.kappa > 0:
            raise StackError("kappa must be > 0")
        self.registration.validate()
        return self


class LiveStacker:
    def __init__(self, bus, calib_library: Library | None = None, options: LiveStackOptions | None = None):
        self.bus, self.calib_library = bus, calib_library
        self.options = (options or LiveStackOptions()).validate()
        self.enabled = False
        self._lock = threading.Lock()           # the stack state (worker thread vs reset())
        self._cal_key, self._cal = None, None
        self._cal_generation = 0
        self._q = collections.deque()         # paths; None: reset (a new sequence started)
        self._cond = threading.Condition()
        self._busy = False
        self._stop = False
        self._seq_state = "idle"
        self._clear()
        self._thread = threading.Thread(target=self._loop, name="mosaic-live-stack", daemon=True)
        self._thread.start()
        self._unsubs = [bus.subscribe("sequence.saved", self._on_saved),
                        bus.subscribe("sequence.state", self._on_state),
                        bus.subscribe("calibration.library", self._invalidate)]

    # --- control ------------------------------------------------------------------------------------
    def set_enabled(self, on):
        self.enabled = bool(on)
        self.bus.emit("stack.live_state", enabled=self.enabled, frames_used=self.frames_used)

    def reset(self):
        """Drop the stack; the next good frame becomes the reference."""
        with self._lock:
            self._clear()
        self.bus.emit("stack.live_state", enabled=self.enabled, frames_used=0)

    def close(self):
        for u in self._unsubs:
            u()
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    def wait_idle(self, timeout=None):
        """True once every queued frame has been processed."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._q or self._busy:
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._cond.wait(left)
        return True

    @property
    def image(self):
        """A copy of the current stack (float32), or None."""
        with self._lock:
            return None if self._mean is None else self._mean.copy()

    def _clear(self):
        self._ref = None                # dict: path, stars, registrar, shape, hfr, bg, noise
        self._mean = self._m2 = self._wsum = None
        self.frames_used = 0
        self.rejected = []              # [{"path", "reason"}]
        self.n_rejected = 0
        self.total_exposure_s = 0.0
        self.last = None

    # --- events ---------------------------------------------------------------------------------------
    def _on_saved(self, topic, path, frame_type, **_):
        if not self.enabled or frame_type != "LIGHT":
            return
        with self._cond:
            self._q.append(str(path))
            self._cond.notify_all()

    def _on_state(self, topic, state, **_):
        prev, self._seq_state = self._seq_state, state
        if prev == "idle" and state == "running" and self.enabled and self.options.reset_on_start:
            with self._cond:            # queued: frames of the previous sequence still go to the old stack
                self._q.append(None)
                self._cond.notify_all()

    def _invalidate(self, topic, **_):
        self._cal_generation += 1

    def _loop(self):
        while True:
            with self._cond:
                while not self._q and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                path = self._q.popleft()
                self._busy = True
            try:
                if path is None:
                    self.reset()
                else:
                    self.add(path)
            except Exception as e:   # noqa: BLE001 - never kill the thread
                self.bus.log(f"live stack failed on {Path(path).name}: {type(e).__name__}: {e}", "error")
            finally:
                with self._cond:
                    self._busy = False
                    self._cond.notify_all()

    # --- one frame ------------------------------------------------------------------------------------
    def _calibrator(self, hdr):
        if not self.options.calibrate or self.calib_library is None:
            return None, "not calibrated"
        try:
            mode = mode_from_header(hdr)
        except ValueError:
            return None, "not calibrated (no acquisition keywords)"
        exp = float(hdr.get("EXPTIME", 0.0))
        key = (mode, round(exp, 6), self.options.cosmetic_k, self.options.allow_dark_scaling, self._cal_generation)
        if key != self._cal_key:
            plan = self.calib_library.plan(mode, exp, allow_dark_scaling=self.options.allow_dark_scaling)
            self._cal = (None if plan.empty else Calibrator(self.calib_library, plan, self.options.cosmetic_k),
                         plan.describe())
            self._cal_key = key
        return self._cal

    def add(self, path):
        """Process one saved frame now (on the calling thread) and publish `stack.live`.
        Returns the frame's record (path, accepted, reason, registration summary, timings)."""
        opt = self.options
        t0 = time.perf_counter()
        rec = {"path": str(path), "accepted": False, "reason": ""}
        with self._lock:
            try:
                raw, hdr = read_fits(path)
                if raw.ndim != 2:
                    raise StackError("not a 2-D image")
                cal, rec["calibration"] = self._calibrator(hdr)
                data = cal.apply(raw) if cal is not None else raw.astype(np.float32)
                sat = analysis.saturation_level(raw.dtype) if raw.dtype.kind == "u" else None
                stars = detect_stars(data, max_stars=opt.max_stars, saturation=sat,
                                     sat_img=raw if sat is not None else None)
                rec.update(stars=len(stars), hfr=stars.median_hfr)
                exp = float(hdr.get("EXPTIME", 0.0) or 0.0)
                if self._ref is None:
                    self._start(path, data, stars, rec)
                    if self._ref is not None:
                        self._ref["binning"] = _binning(hdr)
                else:
                    self._add(data, stars, rec)
                if rec["accepted"]:
                    self.total_exposure_s += exp
            except Exception as e:   # noqa: BLE001 - a bad frame is a rejection, not a crash
                rec["reason"] = f"{type(e).__name__}: {e}"
            if not rec["accepted"]:
                self.n_rejected += 1
                self.rejected = (self.rejected + [{"path": str(path), "reason": rec["reason"]}])[-opt.keep_rejected:]
            rec["ms"] = round((time.perf_counter() - t0) * 1000, 1)
            self.last = rec
            image = None if self._mean is None else self._mean.copy()
            data = dict(image=image, frames_used=self.frames_used, frames_rejected=self.n_rejected,
                        rejected=list(self.rejected), last=dict(rec),
                        reference=self._ref["path"] if self._ref else None, pending=self._pending(),
                        total_exposure_s=self.total_exposure_s,
                        binning=self._ref.get("binning") if self._ref else None)
        if not rec["accepted"]:
            self.bus.log(f"live stack: {Path(path).name} left out: {rec['reason']}", "warning")
        self.bus.emit("stack.live", **data)
        return rec

    def _pending(self):
        with self._cond:
            return sum(p is not None for p in self._q)

    def _weight(self, stars, a):
        if self.options.weighting == "noise":
            return 1.0 / max(a * stars.noise, 1e-12) ** 2
        if self.options.weighting == "hfr":
            h = stars.median_hfr
            return 1.0 / h ** 2 if h == h and h > 0 else 0.0
        return 1.0

    def _start(self, path, data, stars, rec):
        opt = self.options
        if len(stars) < opt.registration.min_stars:
            rec["reason"] = f"too few stars for a reference ({len(stars)}, need {opt.registration.min_stars})"
            return
        self._ref = {"path": str(path), "stars": stars, "registrar": Registrar(stars, opt.registration),
                     "shape": data.shape, "hfr": stars.median_hfr, "bg": stars.bg}
        self._w0 = self._weight(stars, 1.0)
        self._mean = np.array(data, np.float32)
        self._m2 = np.zeros(data.shape, np.float32)
        self._wsum = np.ones(data.shape, np.float32)        # weights relative to the reference's
        self.frames_used = 1
        rec.update(accepted=True, reference=True, registration="reference", scale=1.0, weight=1.0,
                   rejected_pixels=0)

    def _add(self, data, stars, rec):
        opt, ref = self.options, self._ref
        if data.shape != ref["shape"]:
            rec["reason"] = f"size {data.shape[1]}x{data.shape[0]} differs from the reference's"
            return
        if opt.max_hfr_ratio and stars.median_hfr > opt.max_hfr_ratio * ref["hfr"]:
            rec["reason"] = (f"HFR {stars.median_hfr:.2f} px above {opt.max_hfr_ratio:g} x the reference's "
                             f"{ref['hfr']:.2f} px")
            return
        reg = ref["registrar"].register(stars)
        rec["registration"] = reg.summary()
        if not reg.ok:
            rec["reason"] = f"registration: {reg.reason}"
            return
        a = 1.0
        if opt.normalization == "additive+scale":
            a = flux_scale(stars, ref["stars"], reg) or 1.0
        b = 0.0 if opt.normalization == "none" else ref["bg"] - a * stars.bg
        warped, cov = warp(data, reg.matrix, ref["shape"], opt.interpolation)
        if a != 1.0:
            warped *= np.float32(a)
        if b:
            warped += np.float32(b)
        w = np.float32(self._weight(stars, a) / self._w0)
        rejected_px = self._accumulate(warped, cov, w, a * stars.noise)
        self.frames_used += 1
        rec.update(accepted=True, scale=a, weight=float(w), rejected_pixels=int(rejected_px),
                   coverage=float(cov.mean()))

    def _accumulate(self, x, use, w, noise):
        """Weighted Welford update of mean/m2/wsum with x where `use`, after the outlier guard."""
        mean, m2, wsum = self._mean, self._m2, self._wsum
        delta = x - mean
        rejected = 0
        if self.frames_used >= self.options.guard_after:
            var = m2 / np.maximum(wsum, np.float32(1e-12))
            np.maximum(var, np.float32(noise * noise), out=var)
            bad = np.square(delta) > np.float32(self.options.kappa ** 2) * var
            bad &= use
            rejected = int(np.count_nonzero(bad))
            use = use & ~bad
        wu = np.where(use, w, np.float32(0))
        wsum += wu
        step = wu / np.maximum(wsum, np.float32(1e-12))
        step *= delta
        mean += step                                       # mean_new = mean + w / W * delta
        delta -= step                                      # x - mean_new
        m2 += wu * (x - mean + step) * delta               # w * (x - mean_old) * (x - mean_new)
        return rejected


def _binning(hdr):
    """XBINNING of a frame header, or None if it has none."""
    try:
        return max(1, int(hdr["XBINNING"]))
    except (KeyError, TypeError, ValueError):
        return None
