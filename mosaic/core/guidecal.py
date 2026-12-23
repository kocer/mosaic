"""Guide calibration: how the stars move on the sensor when the mount's axes are turned.

`Calibration` holds two vectors, in unbinned sensor pixels per second of guiding: how far the
image moves per second east (`ra`) and per second north (`dec`). Everything else follows from
them: the angles of the axes on the image, their rates, the orthogonality error, and whether the
image is mirrored. An image error is turned into guide times by solving
`east_s * ra + north_s * dec = -error`.

`Calibrator` measures them. It moves the mount in steps and takes a frame after each:

  RA:  N steps east, N steps west. The track is fitted by p0 + ra * east_s + drift * t, so steady
       drift (polar misalignment, the slope of the periodic error) does not enter the rate: it
       pushes both legs the same way, the guide moves push them opposite ways.
  Dec: steps north until two in a row move the image equally (the gears are engaged), N such steps,
       then south until the image has come back. The same fit, with the play in the gears as one
       more unknown: after the reversal the first `backlash_s` seconds do not move the image.

A calibration belongs to the binning, the camera rotation and the guide method it was made with.
Rotation: the direction of the RA axis on the image gives the rotation the calibration stands for
(`implied_rotation`), so a later plate solution that finds another rotation can turn the
calibration instead of a new one being made (`rotated`). RA rates are scaled by cos(dec).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from . import registration
from .mount import GUIDE_METHODS, SIDEREAL_ARCSEC_S
from .planetary import detect_disc


class GuideError(RuntimeError):
    pass


class LostTarget(GuideError):
    """The stars, the star or the planet could not be found or matched in a frame."""


class GuideAborted(GuideError):
    pass


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


# --- measuring where the image went ---------------------------------------------------------------
class FieldMeasurer:
    """Image shift of a star field against the first frame (star registration)."""

    def __init__(self, max_stars=80):
        self.max_stars = max_stars
        self._registrar = None
        self._shape = None

    def measure(self, image, frame=None) -> np.ndarray:
        """(dx, dy) the stars moved since the first frame, unbinned pixels, at the frame's centre."""
        binning = _binning(frame)
        stars = registration.detect_stars(image, max_stars=self.max_stars)
        if self._registrar is None:
            need = registration.RegistrationOptions().min_stars
            if len(stars) < need:
                raise LostTarget(f"too few stars for guiding ({len(stars)}, need {need})")
            self._registrar, self._shape = registration.Registrar(stars), stars.shape
            return np.zeros(2)
        if stars.shape != self._shape:
            raise GuideError("the frame size changed")
        reg = self._registrar.register(stars)
        if not reg.ok:
            raise LostTarget(reg.reason)
        c = np.array([(stars.shape[1] - 1) / 2, (stars.shape[0] - 1) / 2])
        here = np.linalg.solve(reg.matrix[:, :2], c - reg.matrix[:, 2])    # the reference's centre, in this frame
        return (here - c) * binning


class CentroidMeasurer:
    """Position of one target, in unbinned sensor pixels: the "planet" disc, or a "star" (the
    brightest of the first frame, then the one nearest to where it was)."""
    SEARCH_PX = 40.0              # a star may move this far between two frames
    MIN_FLUX = 0.2                # of its median flux so far: less is a cloud, or another star

    def __init__(self, kind="planet"):
        if kind not in ("planet", "star"):
            raise ValueError("the target is 'planet' or 'star'")
        self.kind = kind
        self._last = None
        self._fluxes = []

    def position(self, image, frame=None) -> np.ndarray:
        b = _binning(frame)
        origin = (frame.geom.x, frame.geom.y) if frame is not None else (0, 0)
        xy = self._planet(image) if self.kind == "planet" else self._star(image, origin, b)
        return np.asarray(origin, float) + (np.asarray(xy, float) + 0.5) * b - 0.5

    def _planet(self, image):
        d = detect_disc(image)
        if d is None:
            raise LostTarget("no planet in the frame")
        self._check_flux(d.signal * d.radius ** 2)
        return d.cx, d.cy

    def _star(self, image, origin, b):
        stars = registration.detect_stars(image, max_stars=30)
        if not len(stars):
            raise LostTarget("no star in the frame")
        i = 0
        if self._last is not None:
            dist = np.linalg.norm(np.asarray(origin) + stars.xy * b - self._last, axis=1)
            i = int(np.argmin(dist))
            if dist[i] > self.SEARCH_PX:
                raise LostTarget("the guide star is gone")
        self._check_flux(float(stars.flux[i]))
        self._last = np.asarray(origin) + stars.xy[i] * b
        return stars.xy[i]

    def _check_flux(self, flux):
        if self._fluxes and flux < self.MIN_FLUX * float(np.median(self._fluxes)):
            raise LostTarget("the target faded")
        self._fluxes = (self._fluxes + [flux])[-50:]


class CentroidShift:
    """A CentroidMeasurer with the interface of FieldMeasurer: movement since the first frame."""

    def __init__(self, kind):
        self._m, self._first = CentroidMeasurer(kind), None

    def measure(self, image, frame=None):
        p = self._m.position(image, frame)
        self._first = p if self._first is None else self._first
        return p - self._first


def _binning(frame):
    return max(1, int(frame.settings.bin)) if frame is not None else 1


# --- the result --------------------------------------------------------------------------------------
@dataclass
class Calibration:
    ra: Tuple[float, float]                 # image shift per second of guiding east, unbinned px/s
    dec: Tuple[float, float]                # ... north
    binning: int = 1
    method: str = "pulse"
    dec_deg: Optional[float] = None         # declination it was measured at (RA rates go with its cosine)
    backlash_s: float = 0.0                 # guide time the Dec gears need after a reversal
    flipped: Optional[bool] = None          # of the plate solution it was matched to (None: none yet)
    rms_px: float = 0.0                     # residual of the fit
    drift_px_s: Tuple[float, float] = (0.0, 0.0)
    created: str = ""

    def validate(self):
        self.ra, self.dec = tuple(float(v) for v in self.ra), tuple(float(v) for v in self.dec)
        self.drift_px_s = tuple(float(v) for v in self.drift_px_s)
        if self.method not in GUIDE_METHODS or len(self.ra) != 2 or len(self.dec) != 2:
            raise ValueError("not a guide calibration")
        if not all(map(math.isfinite, self.ra + self.dec)) or abs(math.sin(math.radians(self._between))) < 0.5:
            raise ValueError("the axes of the guide calibration are not independent")
        return self

    # --- what it says
    @property
    def ra_rate(self):
        return math.hypot(*self.ra)

    @property
    def dec_rate(self):
        return math.hypot(*self.dec)

    @property
    def ra_angle(self):
        """Direction the stars move on the image for a move east: degrees from +x towards +y."""
        return math.degrees(math.atan2(self.ra[1], self.ra[0]))

    @property
    def dec_angle(self):
        return math.degrees(math.atan2(self.dec[1], self.dec[0]))

    @property
    def _between(self):
        return wrap180(self.dec_angle - self.ra_angle)

    @property
    def ortho_error_deg(self):
        return abs(abs(self._between) - 90.0)

    @property
    def reversed_parity(self):
        """The axes turn the other way round than on an unmirrored image: the image is mirrored
        (Solution.flipped), or the mount's north moves south (Dec reversed, e.g. after a flip)."""
        return self._between > 0

    @property
    def dec_reversed(self):
        """Dec moves are reversed (known once a plate solution told whether the image is mirrored)."""
        return self.flipped is not None and self.flipped != self.reversed_parity

    def implied_rotation(self, flipped=None):
        """Camera rotation (Solution.rotation_deg: position angle of +y) that puts the RA axis
        where it was measured."""
        flipped = self.reversed_parity if flipped is None else flipped
        east = -np.asarray(self.ra)                    # moving east shifts the stars to the west
        return math.degrees(math.atan2(east[1], east[0] if flipped else -east[0]))

    # --- adapting it
    def rotated(self, rotation_deg, flipped) -> "Calibration":
        """The calibration for a camera turned to `rotation_deg` (from a plate solution)."""
        turn = math.radians(wrap180(rotation_deg - self.implied_rotation(flipped)) * (1 if flipped else -1))
        c, s = math.cos(turn), math.sin(turn)
        r = np.array([[c, -s], [s, c]])
        return dataclasses.replace(self, ra=tuple(map(float, r @ self.ra)), dec=tuple(map(float, r @ self.dec)),
                                   flipped=bool(flipped))

    def why_invalid(self, binning, method):
        """Why it does not fit frames of `binning` guided by `method` ("" if it does)."""
        if binning != self.binning:
            return f"the calibration is for bin {self.binning}, the frames are bin {binning}: calibrate again"
        if method != self.method:
            return f"the calibration was made with the {self.method} method: calibrate again"
        return ""

    def matrix(self, dec_deg=None):
        """2x2 matrix (east_s, north_s) -> image shift, at a declination (None: where it was made)."""
        k = 1.0
        if dec_deg is not None and self.dec_deg is not None:
            k = max(0.05, math.cos(math.radians(dec_deg))) / max(0.05, math.cos(math.radians(self.dec_deg)))
        return np.column_stack([np.asarray(self.ra) * k, self.dec])

    def split(self, error_px, dec_deg=None):
        """An image error as ((east_s, north_s) of guiding it amounts to, (RA px, Dec px) signed the
        same way). Guiding by minus the times removes it."""
        m = self.matrix(dec_deg)
        t = np.linalg.solve(m, np.asarray(error_px, float))
        return t, t * np.linalg.norm(m, axis=0)

    def to_dict(self):
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known}).validate()

    def summary(self, scale_arcsec=None):
        def rate(v):
            return f"{v:.2f} px/s" + (f' ({v * scale_arcsec:.2f}"/s)' if scale_arcsec else "")
        text = (f"RA {self.ra_angle:+.1f} deg, {rate(self.ra_rate)}; Dec {self.dec_angle:+.1f} deg, "
                f"{rate(self.dec_rate)}; off square by {self.ortho_error_deg:.1f} deg; Dec backlash "
                f"{self.backlash_s * 1000:.0f} ms")
        if self.dec_reversed:
            return text + "; Dec reversed"
        return text + ("; mirrored" if self.reversed_parity else "")


# --- fits --------------------------------------------------------------------------------------------
def fit_track(t, travel, xy):
    """Least squares xy ~ p0 + v * travel + w * t. Returns (v, w, rms)."""
    t, travel, xy = np.asarray(t, float), np.asarray(travel, float), np.asarray(xy, float)
    a = np.column_stack([np.ones(len(t)), travel, t - t[0]])
    sol, *_ = np.linalg.lstsq(a, xy, rcond=None)
    r = xy - a @ sol
    return sol[1], sol[2], float(np.sqrt((r ** 2).sum(axis=1).mean()))


def fit_dec(t, north, south, xy):
    """Fit of a Dec track: `north` and `south` are the seconds guided each way before each point,
    south after north. Returns (v, w, backlash_s, rms); backlash is found by its residual."""
    north, south = np.asarray(north, float), np.asarray(south, float)

    def at(b):
        return fit_track(t, north - np.maximum(0.0, south - b), xy)
    lo, hi = 0.0, 0.95 * float(south.max())
    for _ in range(4):                                       # a grid, refined around its best point
        grid = np.linspace(lo, hi, 41)
        best = float(grid[int(np.argmin([at(b)[2] for b in grid]))])
        step = grid[1] - grid[0]
        lo, hi = max(0.0, best - step), best + step
    v, w, rms = at(best)
    return v, w, best, rms


class Calibrator:
    """The calibration moves (see the module docstring). `take()` returns the image shift since the
    first call; `guide(ra_ms, dec_ms)` moves and returns when done; `now()` is the clock the drift
    is fitted against; `report(stage, step, steps, shift)` is told about every step."""
    MIN_MOVE_PX = 1.5             # a step that moves the image less did not move the mount
    MAX_CLEAR_STEPS = 12

    def __init__(self, take, guide, now, step_ms, steps=4, report=None):
        self.take, self.guide, self.now = take, guide, now
        self.step_ms, self.steps = int(step_ms), steps
        self.report = report or (lambda *a: None)

    def run(self) -> Calibration:
        ra, w_ra, rms_ra = self._ra()
        dec, _, backlash, rms_dec = self._dec()
        return Calibration(tuple(map(float, ra)), tuple(map(float, dec)), backlash_s=backlash, rms_px=max(rms_ra, rms_dec),
                           drift_px_s=tuple(map(float, w_ra))).validate()

    def _step(self, stage, i, n, ra=0, dec=0):
        if ra or dec:
            self.guide(ra * self.step_ms, dec * self.step_ms)
        p = self.take()
        self.report(stage, i, n, p)
        return self.now(), p

    def _ra(self):
        s = self.step_ms / 1000.0
        track, east = [self._step("reference", 0, 1)], [0.0]
        for stage, sign in (("east", 1), ("west", -1)):
            for i in range(self.steps):
                track.append(self._step(stage, i + 1, self.steps, ra=sign))
                east.append(east[-1] + sign * s)
        t, xy = zip(*track)
        v, w, rms = fit_track(t, east, xy)
        if np.linalg.norm(v) * s < self.MIN_MOVE_PX:
            raise GuideError("the stars did not move when the mount was guided in RA; the controller may not know "
                             "this guide method (try the other one), or the steps are too short")
        return v, w, rms

    def _dec(self):
        n = self.steps
        track = [self._step("north", 0, n)]
        first = None                                  # index of the point where the gears were engaged
        while first is None or len(track) <= first + n:
            i = len(track)
            if first is None and i > self.MAX_CLEAR_STEPS:
                raise GuideError("the stars did not move steadily when the mount was guided north; Dec does not "
                                 "respond (backlash too large, or a loose clutch?)")
            track.append(self._step("north", i, n, dec=1))
            if first is None and i >= 2 and self._steady(track[-3:]):
                first = i - 2
        track = track[first:]
        north_end = len(track) - 1
        unit = np.asarray(track[-1][1]) - track[0][1]
        reach = np.linalg.norm(unit)
        unit = unit / reach
        while True:                                   # south, until most of the way is back
            j = len(track) - north_end
            if j > n + self.MAX_CLEAR_STEPS:
                raise GuideError("the stars did not come back when the mount was guided south; Dec does not respond")
            track.append(self._step("south", j, n, dec=-1))
            if (np.asarray(track[north_end][1]) - track[-1][1]) @ unit >= 0.7 * reach:
                break
        s = self.step_ms / 1000.0
        k = np.arange(len(track))
        t, xy = zip(*track)
        return fit_dec(t, np.minimum(k, north_end) * s, np.maximum(0, k - north_end) * s, xy)

    def _steady(self, points):
        a, b, c = (np.asarray(p[1]) for p in points)
        d1, d2 = b - a, c - b
        return min(np.linalg.norm(d1), np.linalg.norm(d2)) >= self.MIN_MOVE_PX and \
            np.linalg.norm(d2 - d1) <= 0.2 * np.linalg.norm(d2)


def step_for(scale_arcsec, guide_rate, dec_deg=None, step_px=6.0):
    """Guide time (ms) that should move the image by `step_px` unbinned pixels; 1000 ms when the
    image scale is unknown."""
    if not scale_arcsec:
        return 1000
    c = max(0.2, math.cos(math.radians(dec_deg))) if dec_deg is not None else 1.0
    ms = 1000.0 * step_px * scale_arcsec / (max(guide_rate, 0.05) * SIDEREAL_ARCSEC_S * c)
    return int(min(5000, max(200, ms)))
