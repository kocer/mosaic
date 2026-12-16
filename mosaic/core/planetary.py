"""Lucky imaging of planets from SER videos: rank, align, stack.

`process_ser` runs these passes over a memory-mapped SER (core/ser.py); no pass holds more than
one frame per worker process in memory, so a 20 000-frame, 6 GB video needs no more RAM than a
short one:

1. Scan (worker processes, chunks of frames): find the planet in every frame (`detect_disc`:
   Gaussian smoothing, threshold at 25% between the background and the peak, largest connected
   component (refused unless its mean is 5 sigma of the sky noise above the background), its
   binary centroid; a disc cut by the frame edge is located by a least-squares
   circle through its limb points that do not lie on the edge) and measure its quality
   (`frame_quality`).
   Quality metric: the mean squared Laplacian of the lightly smoothed image (Gaussian sigma
   1.5 px, which keeps pixel noise from dominating) over the disc and a 5% margin around it,
   divided by the square of the disc's mean signal above the background. Seeing blur lowers it;
   a uniform change of brightness (haze, transparency) scales the Laplacian and the signal
   alike and leaves it unchanged.
2. Selection: frames without a planet, with a disc more than 15% off the median radius, or
   darker than 40% of the median signal (cloud) are rejected with a reason; of the rest the
   best `keep_percent` (or `keep_frames`) by quality are kept.
3. Reference: the best `reference_frames` kept frames, each cut out around its centroid and
   registered to the best one (`Registrar`: FFT cross-correlation refined on a 1/20 px grid by an
   upsampled DFT),
   averaged; then registered and averaged once more against that first average.
4. Global alignment of every kept frame: `Registrar.shift` of its centred cut-out against
   the reference gives a sub-pixel offset.
5. Multi-point alignment (unless `ap_size` is 0): a grid of square alignment points (APs) with half
   their size as spacing, kept where they lie on the disc and the reference shows structure
   (RMS contrast >= `ap_min_contrast` of the disc signal). For every frame and AP, normalised
   cross-correlation (cv2.matchTemplate) of the reference box within +-`ap_search` px gives a
   local shift, refined to sub-pixel by a parabola through the peak; shifts with a weak peak
   (< `ap_min_correlation`), at the search limit, or more than 1.5 px from the median of
   their neighbours are dropped. The remaining shifts are interpolated into a smooth field
   (normalised Gaussian convolution on the AP grid, then a cubic spline up to every pixel) and
   the frame is resampled once (cv2.remap, bicubic) with global offset + local field.
6. Stacking: mean of the kept frames (optionally brightness-normalised to the reference:
   (v - background) * signal_ref / signal + background_ref); with `sigma_clip` a second pass
   leaves out values more than `kappa` standard deviations from the per-pixel mean of the
   first. Pixels no frame covered are 0 (and counted in the record).

Output: float32 FITS of the stack (a square cut-out centred on the planet) with the mean time of
the kept frames as DATE-AVG (what derotation needs; DATE-OBS and DATE-END are the first and the
last), and a JSON record. Sharpening and 16-bit
export are in core/sharpen.py. `PlanetaryRunner` runs one job at a time from a thread with
progress and cancel (events `planetary.state`, `planetary.progress`).
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .calibration import Cancelled
from .ser import SerReader

QUALITY_BLUR_SIGMA = 1.5
DETECT_BLUR_SIGMA = 2.0
DETECT_THRESHOLD = 0.25            # fraction between background and peak
RADIUS_TOLERANCE = 0.15
MIN_SIGNAL_FRACTION = 0.4
INTERPOLATION = {"cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR, "lanczos4": cv2.INTER_LANCZOS4}


class PlanetaryError(ValueError):
    """Inputs or options that cannot be processed."""


@dataclass
class PlanetaryOptions:
    keep_percent: float = 25.0
    keep_frames: Optional[int] = None         # overrides keep_percent
    ap_size: Optional[int] = None              # alignment-point box (px); None: automatic; 0: global only
    ap_search: Optional[int] = None            # +- search (px); None: box size // 6, at least 4
    ap_min_contrast: float = 0.01
    ap_min_correlation: float = 0.5
    ap_smooth: float = 0.5                     # Gaussian sigma of the shift field, in AP spacings
    reference_frames: Optional[int] = None     # None: 10% of the kept frames, 5..50
    sigma_clip: bool = False
    kappa: float = 2.5
    normalize: bool = True
    interpolation: str = "cubic"
    crop: Optional[int] = None                 # output side (px); None: 2.5 planet radii + 16
    workers: Optional[int] = None              # None: stacking.default_workers(); 0: in this process
    chunk: int = 64                            # frames per worker task
    target: str = ""

    def validate(self):
        if self.keep_frames is not None and self.keep_frames < 1:
            raise PlanetaryError("keep at least one frame")
        if not 0 < self.keep_percent <= 100:
            raise PlanetaryError("keep_percent must be within (0, 100]")
        if self.ap_size and not 16 <= self.ap_size <= 512:
            raise PlanetaryError("ap_size must be 0 (global only) or 16..512 px")
        if self.ap_search is not None and not 1 <= self.ap_search <= 64:
            raise PlanetaryError("ap_search must be 1..64 px")
        if self.kappa <= 0:
            raise PlanetaryError("kappa must be > 0")
        if self.interpolation not in INTERPOLATION:
            raise PlanetaryError(f"interpolation must be one of {', '.join(INTERPOLATION)}")
        if self.crop is not None and self.crop < 32:
            raise PlanetaryError("crop must be >= 32 px")
        if self.chunk < 1:
            raise PlanetaryError("chunk must be >= 1")
        return self

    def box(self, radius):
        """The AP size for a disc of `radius` px: `ap_size`, or radius / 3 rounded to 8 px, 24..96."""
        if self.ap_size is not None:
            return int(self.ap_size)
        return int(min(96, max(24, round(radius / 3 / 8) * 8)))

    def search_for(self, box):
        return self.ap_search if self.ap_search is not None else max(4, box // 6)


# --- detection ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Disc:
    cx: float
    cy: float
    radius: float
    background: float
    signal: float              # mean of the disc above the background
    touches_edge: bool
    area: int


def fit_circle(x, y):
    """Least-squares circle (Kasa) through points: (cx, cy, r)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    a = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    (c0, c1, c2), *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = c0 / 2, c1 / 2
    return cx, cy, math.sqrt(max(c2 + cx * cx + cy * cy, 0.0))


def detect_disc(img, blur_sigma=DETECT_BLUR_SIGMA, threshold=DETECT_THRESHOLD, min_snr=5.0,
                max_pixels=250_000) -> Disc | None:
    """The planet in a frame, or None when there is no clear bright blob. Frames of more than
    `max_pixels` are searched binned 2x2 (4x4, ...) and the result scaled back."""
    f = np.asarray(img, np.float32)
    k = 1
    while f.size > max_pixels * k * k and min(f.shape) // (2 * k) >= 32:
        k *= 2
    if k == 1:
        return _detect(f, blur_sigma, threshold, min_snr)
    h, w = f.shape[0] // k * k, f.shape[1] // k * k
    small = cv2.resize(f[:h, :w], (w // k, h // k), interpolation=cv2.INTER_AREA)
    d = _detect(small, blur_sigma / k, threshold, min_snr)
    if d is None:
        return None
    return dataclasses.replace(d, cx=(d.cx + 0.5) * k - 0.5, cy=(d.cy + 0.5) * k - 0.5, radius=d.radius * k,
                               area=d.area * k * k)


def _detect(f, blur_sigma, threshold, min_snr):
    h, w = f.shape
    s = cv2.GaussianBlur(f, (0, 0), blur_sigma)
    sample = s[::4, ::4].ravel()
    bg, p20 = (float(v) for v in np.percentile(sample, [5, 20]))
    # noise of the smoothed sky from its lower tail (Gaussian: p20 - p5 = 0.80 sigma), so a
    # planet covering up to ~3/4 of the frame does not enter it
    noise = (p20 - bg) / 0.80 + 1e-6
    peak = float(s.max())
    if peak - bg < min_snr * noise or peak - bg <= 0:
        return None
    mask = (s > bg + threshold * (peak - bg)).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[k, cv2.CC_STAT_AREA])
    if area < 12:
        return None
    x0, y0 = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP]
    x1, y1 = x0 + stats[k, cv2.CC_STAT_WIDTH], y0 + stats[k, cv2.CC_STAT_HEIGHT]
    touches = x0 == 0 or y0 == 0 or x1 == w or y1 == h
    comp = labels[y0:y1, x0:x1] == k
    if float(s[y0:y1, x0:x1][comp].mean()) - bg < min_snr * noise:
        return None                      # a noise bump, not a planet
    signal = float(f[y0:y1, x0:x1][comp].mean()) - bg
    if not touches:
        cx, cy = cents[k]
        r = math.sqrt(area / math.pi)
    else:
        contours, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = max(contours, key=len)[:, 0, :].astype(np.float64) + (x0, y0)
        inner = (pts[:, 0] > 0) & (pts[:, 0] < w - 1) & (pts[:, 1] > 0) & (pts[:, 1] < h - 1)
        if inner.sum() < 8:
            return None
        cx, cy, r = fit_circle(pts[inner, 0], pts[inner, 1])
        r += 0.5                         # contour pixels are the outermost inside pixels
    return Disc(float(cx), float(cy), float(r), bg, signal, bool(touches), area)


def frame_quality(img, disc: Disc, blur_sigma=QUALITY_BLUR_SIGMA) -> float:
    """Mean squared Laplacian over the disc (+5%) / (disc signal)^2; see the module docstring."""
    f = np.asarray(img, np.float32)
    h, w = f.shape
    r = disc.radius * 1.05
    x0, x1 = max(0, int(disc.cx - r) - 3), min(w, int(disc.cx + r) + 4)
    y0, y1 = max(0, int(disc.cy - r) - 3), min(h, int(disc.cy + r) + 4)
    if x1 - x0 < 4 or y1 - y0 < 4 or disc.signal <= 0:
        return 0.0
    g = cv2.GaussianBlur(f[y0:y1, x0:x1], (0, 0), blur_sigma)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    m = (xx - disc.cx) ** 2 + (yy - disc.cy) ** 2 <= r * r
    m[:1, :] = m[-1:, :] = False                   # the Laplacian is not valid on the box border
    m[:, :1] = m[:, -1:] = False
    if not m.any():
        return 0.0
    return float(np.mean(lap[m].astype(np.float64) ** 2) / disc.signal ** 2)


# --- worker side ------------------------------------------------------------------------------------
_READERS = {}


def _reader(path):
    st = os.stat(path)
    key = (str(path), st.st_mtime_ns, st.st_size)
    r = _READERS.get(key)
    if r is None:
        _READERS.clear()
        r = _READERS[key] = SerReader(path)
    return r


def scan_chunk(path, i0, i1):
    """Detection and quality of frames i0..i1-1: a dict of arrays."""
    rd = _reader(path)
    n = i1 - i0
    out = {k: np.full(n, np.nan) for k in ("cx", "cy", "radius", "background", "signal", "quality")}
    out["edge"] = np.zeros(n, bool)
    out["i0"] = i0
    for j, i in enumerate(range(i0, i1)):
        f = rd[i].astype(np.float32)
        d = detect_disc(f)
        if d is None:
            continue
        out["cx"][j], out["cy"][j], out["radius"][j] = d.cx, d.cy, d.radius
        out["background"][j], out["signal"][j], out["edge"][j] = d.background, d.signal, d.touches_edge
        out["quality"][j] = frame_quality(f, d)
    return out


def cutout(img, cx, cy, size):
    """size x size float32 cut-out whose centre pixel ((size-1)/2) is frame point (cx, cy)."""
    return cv2.getRectSubPix(np.asarray(img, np.float32), (size, size), (float(cx), float(cy)))


def _upsampled_dft(spec, ys, xs):
    """Inverse DFT of `spec` evaluated at the (fractional) pixel positions ys x xs."""
    n0, n1 = spec.shape
    ky = np.exp(2j * np.pi * np.outer(ys, np.fft.fftfreq(n0))).astype(np.complex64)
    kx = np.exp(2j * np.pi * np.outer(np.fft.fftfreq(n1), xs)).astype(np.complex64)
    return ky @ spec @ kx


class Registrar:
    """Sub-pixel translation of images against one reference (`shift`).

    Cross-correlation through the FFT of the background-subtracted images (5th percentile), the
    integer peak, then the correlation evaluated within +-1 px of it on a 1/`upsample` px grid by
    a matrix-multiply DFT (Guizar-Sicairos et al., Opt. Lett. 33, 156, 2008). On the synthetic
    planet of the tests the error is ~0.05 px for blur up to 1.5 px and 1% noise;
    cv2.phaseCorrelate, measured on the same data, was off by up to 0.3 px."""

    def __init__(self, ref, upsample=20):
        from scipy import fft
        self._fft = fft
        a = np.asarray(ref, np.float32)
        a = a - np.float32(np.percentile(a[::2, ::2], 5))
        self.shape = a.shape
        self.conj_ref = np.conj(fft.fft2(a))
        self.norm_ref = float(np.sqrt((a.astype(np.float64) ** 2).sum()))
        self.grid = np.arange(-upsample, upsample + 1) / upsample

    def shift(self, img):
        """(dx, dy, peak): img(p + d) ~ ref(p); peak is the normalised correlation (1: identical)."""
        fft = self._fft
        b = np.asarray(img, np.float32)
        b = b - np.float32(np.percentile(b[::2, ::2], 5))
        spec = (fft.fft2(b) * self.conj_ref).astype(np.complex64)
        corr = fft.ifft2(spec).real
        iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
        n0, n1 = corr.shape
        iy = iy - n0 if iy > n0 // 2 else iy
        ix = ix - n1 if ix > n1 // 2 else ix
        g = self.grid
        fine = _upsampled_dft(spec, iy + g, ix + g).real / (n0 * n1)
        jy, jx = np.unravel_index(int(np.argmax(fine)), fine.shape)
        norm = self.norm_ref * float(np.sqrt((b.astype(np.float64) ** 2).sum()))
        return float(ix + g[jx]), float(iy + g[jy]), float(fine[jy, jx]) / max(norm, 1e-12)


def register_translation(ref, img, upsample=20):
    """(dx, dy, peak) with img(p + d) ~ ref(p); see `Registrar`."""
    return Registrar(ref, upsample).shift(img)


@dataclass
class APGrid:
    """Alignment points on the reference: centres (x, y) on a regular grid of `step`."""
    size: int
    step: int
    x0: float
    y0: float
    shape: tuple                 # (ny, nx) of the full grid
    idx: np.ndarray              # (k, 2) grid indices (iy, ix) of the APs in use
    templates: list              # float32 reference boxes (blurred)

    @property
    def count(self):
        return len(self.idx)

    def centres(self):
        return np.column_stack([self.x0 + self.idx[:, 1] * self.step, self.y0 + self.idx[:, 0] * self.step])


def make_ap_grid(ref, disc: Disc, size, min_contrast) -> APGrid:
    """APs on the disc of the reference where it shows structure; see the module docstring."""
    size = int(size) // 2 * 2
    step = max(4, size // 2)
    half = size // 2
    s = ref.shape[0]
    g = cv2.GaussianBlur(ref, (0, 0), 1.0)
    r = disc.radius
    nx = int(math.floor(2 * r / step)) + 1
    x0 = disc.cx - (nx - 1) * step / 2
    y0 = disc.cy - (nx - 1) * step / 2
    idx, tpl = [], []
    yy, xx = np.mgrid[0:s, 0:s]
    on_disc = (xx - disc.cx) ** 2 + (yy - disc.cy) ** 2 <= r * r
    for iy in range(nx):
        for ix in range(nx):
            cx, cy = x0 + ix * step, y0 + iy * step
            ax, ay = int(round(cx)) - half, int(round(cy)) - half
            if ax < 0 or ay < 0 or ax + size > s or ay + size > s:
                continue
            if on_disc[ay:ay + size, ax:ax + size].mean() < 0.3:
                continue
            box = g[ay:ay + size, ax:ax + size]
            if float(box.std()) < min_contrast * disc.signal:
                continue
            idx.append((iy, ix))
            tpl.append(np.ascontiguousarray(box))
    # the grid is anchored to whole pixels so that boxes are plain slices
    return APGrid(size, step, float(round(x0)), float(round(y0)), (nx, nx), np.array(idx, int).reshape(-1, 2), tpl)


def _parabola(a, b, c):
    d = a - 2 * b + c
    return 0.0 if d >= 0 else 0.5 * (a - c) / d


def ap_shifts(frame, offset, grid: APGrid, search, min_corr):
    """Local shifts (k, 2) of the APs in a frame (NaN where unreliable) and their correlation.

    `offset` (ox, oy): reference pixel p is at frame p + offset after global alignment."""
    half, m = grid.size // 2, search
    pad = half + m + 2
    cen = grid.centres()
    lo = cen.min(axis=0) - pad
    hi = cen.max(axis=0) + pad
    side = (int(hi[0] - lo[0]) + 1, int(hi[1] - lo[1]) + 1)
    # one sub-pixel cut-out covering every search box: frame point lo + offset is its pixel 0
    centre = (lo[0] + (side[0] - 1) / 2 + offset[0], lo[1] + (side[1] - 1) / 2 + offset[1])
    region = cv2.getRectSubPix(frame, side, centre)
    region = cv2.GaussianBlur(region, (0, 0), 1.0)
    out = np.full((grid.count, 2), np.nan, np.float32)
    corr = np.zeros(grid.count, np.float32)
    for k, ((cx, cy), tpl) in enumerate(zip(cen, grid.templates)):
        ax, ay = int(round(cx - lo[0])) - half - m, int(round(cy - lo[1])) - half - m
        win = region[ay:ay + grid.size + 2 * m, ax:ax + grid.size + 2 * m]
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, best, _, (px, py) = cv2.minMaxLoc(res)
        corr[k] = best
        if best < min_corr or px in (0, res.shape[1] - 1) or py in (0, res.shape[0] - 1):
            continue
        fx = px + _parabola(res[py, px - 1], res[py, px], res[py, px + 1])
        fy = py + _parabola(res[py - 1, px], res[py, px], res[py + 1, px])
        out[k] = (fx - m, fy - m)
    _reject_outliers(out, grid)
    return out, corr


def _reject_outliers(shifts, grid: APGrid, limit=1.5):
    """Drop shifts more than `limit` px from the median of their valid 8-neighbours."""
    ny, nx = grid.shape
    full = np.full((ny, nx, 2), np.nan, np.float32)
    full[grid.idx[:, 0], grid.idx[:, 1]] = shifts
    bad = []
    for k, (iy, ix) in enumerate(grid.idx):
        if not np.isfinite(shifts[k, 0]):
            continue
        nb = full[max(0, iy - 1):iy + 2, max(0, ix - 1):ix + 2].reshape(-1, 2)
        nb = nb[np.isfinite(nb[:, 0])]
        if len(nb) >= 3 and np.hypot(*(shifts[k] - np.median(nb, axis=0))) > limit:
            bad.append(k)
    shifts[bad] = np.nan


def shift_field(shifts, grid: APGrid, size, smooth):
    """Dense (dx, dy) fields (size x size) from AP shifts: normalised Gaussian convolution on the
    grid (sigma `smooth` spacings), then a cubic spline to every pixel."""
    from scipy import ndimage
    ny, nx = grid.shape
    u = np.zeros((ny, nx)), np.zeros((ny, nx))
    wgt = np.zeros((ny, nx))
    ok = np.isfinite(shifts[:, 0])
    iy, ix = grid.idx[ok, 0], grid.idx[ok, 1]
    u[0][iy, ix], u[1][iy, ix], wgt[iy, ix] = shifts[ok, 0], shifts[ok, 1], 1.0
    if not ok.any():
        return None
    den = ndimage.gaussian_filter(wgt, smooth, mode="constant", truncate=3.0)
    fields = []
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    coords = [(yy - grid.y0) / grid.step, (xx - grid.x0) / grid.step]
    for comp in u:
        num = ndimage.gaussian_filter(comp * wgt, smooth, mode="constant", truncate=3.0)
        g = np.where(den > 1e-3, num / np.maximum(den, 1e-12), 0.0)
        # where no AP is near, take the mean of the valid shifts rather than 0
        g = np.where(den > 1e-3, g, float(comp[iy, ix].mean()))
        fields.append(ndimage.map_coordinates(g, coords, order=3, mode="nearest").astype(np.float32))
    return fields


def warp_frame(frame, offset, size, fields, interpolation):
    """The frame resampled onto the reference grid (NaN where it has no data)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    mx = xx + np.float32(offset[0])
    my = yy + np.float32(offset[1])
    if fields is not None:
        mx += fields[0]
        my += fields[1]
    return cv2.remap(frame, mx, my, INTERPOLATION[interpolation], borderMode=cv2.BORDER_CONSTANT,
                     borderValue=float("nan"))


def _frame_f32(rd, i, norm):
    f = rd[i].astype(np.float32)
    if norm is not None:
        bg, scale, bg_ref = norm
        f = (f - np.float32(bg)) * np.float32(scale) + np.float32(bg_ref)
    return f


def measure_chunk(path, items, grid, opt_dict):
    """AP shifts of the frames `items` (index, offset, norm): [(index, shifts (k, 2), mean correlation)]."""
    rd = _reader(path)
    opt = PlanetaryOptions(**opt_dict)
    out = []
    for i, offset, norm in items:
        shifts, corr = ap_shifts(_frame_f32(rd, i, norm), offset, grid, opt.search_for(grid.size),
                                 opt.ap_min_correlation)
        out.append((int(i), shifts, float(corr.mean())))
    return out


def stack_chunk(path, items, size, grid, opt_dict, clip=None):
    """Warp the frames `items` (index, offset, norm, AP shifts or None) onto the reference grid and
    accumulate them: (sum, sum of squares, count). With `clip` (mean, std, kappa) values outside
    mean +- kappa std are left out."""
    rd = _reader(path)
    opt = PlanetaryOptions(**opt_dict)
    total, sumsq, count = np.zeros((size, size)), np.zeros((size, size)), np.zeros((size, size), np.int32)
    for i, offset, norm, shifts in items:
        fields = shift_field(shifts, grid, size, opt.ap_smooth) if shifts is not None else None
        img = warp_frame(_frame_f32(rd, i, norm), offset, size, fields, opt.interpolation)
        valid = np.isfinite(img)
        if clip is not None:
            mean, std, kappa = clip
            valid &= np.abs(np.nan_to_num(img) - mean) <= kappa * std
        v = img[valid].astype(np.float64)
        total[valid] += v
        sumsq[valid] += v * v
        count[valid] += 1
    return total, sumsq, count, len(items)


# --- the pipeline ------------------------------------------------------------------------------------
@dataclass
class ScanResult:
    cx: np.ndarray
    cy: np.ndarray
    radius: np.ndarray
    background: np.ndarray
    signal: np.ndarray
    quality: np.ndarray
    edge: np.ndarray

    @property
    def n(self):
        return len(self.cx)


def scan(path, workers=0, chunk=64, progress=None, cancelled=None, runner=None) -> ScanResult:
    """Pass 1 over the whole file (see `scan_chunk`)."""
    rd = SerReader(path)
    n = len(rd)
    progress = progress or (lambda f, m: None)
    own = runner is None
    runner = runner or _make_runner(workers, cancelled)
    try:
        parts, done = [], 0
        jobs = [(str(path), i0, min(n, i0 + chunk)) for i0 in range(0, n, chunk)]
        for r in runner.run(scan_chunk, jobs):
            parts.append(r)
            done += len(r["cx"])
            progress(done / max(n, 1), f"measured {done}/{n} frames")
    finally:
        if own:
            runner.close()
    parts.sort(key=lambda r: r["i0"])
    cat = {k: np.concatenate([p[k] for p in parts]) if parts else np.zeros(0)
           for k in ("cx", "cy", "radius", "background", "signal", "quality", "edge")}
    return ScanResult(**cat)


def select_frames(sc: ScanResult, opt: PlanetaryOptions):
    """(kept indices best first, {index: reason} of rejected frames)."""
    rejected = {}
    ok = np.isfinite(sc.cx)
    for i in np.flatnonzero(~ok):
        rejected[int(i)] = "no planet found"
    if ok.any():
        r_med = float(np.median(sc.radius[ok]))
        s_med = float(np.median(sc.signal[ok]))
        for i in np.flatnonzero(ok):
            if abs(sc.radius[i] - r_med) > RADIUS_TOLERANCE * r_med:
                rejected[int(i)] = f"disc radius {sc.radius[i]:.1f} px, median {r_med:.1f}"
            elif sc.signal[i] < MIN_SIGNAL_FRACTION * s_med:
                rejected[int(i)] = f"signal {sc.signal[i]:.1f}, {sc.signal[i] / s_med:.0%} of the median (cloud?)"
    good = np.array([i for i in np.flatnonzero(ok) if int(i) not in rejected], int)
    if not len(good):
        return good, rejected
    order = good[np.argsort(-sc.quality[good], kind="stable")]
    k = opt.keep_frames if opt.keep_frames is not None else int(math.ceil(len(good) * opt.keep_percent / 100.0))
    return order[:max(1, min(k, len(order)))], rejected


def _make_runner(workers, cancelled):
    from .stacking import _Runner
    return _Runner(workers, cancelled or (lambda: False))


def crop_size(radius, opt: PlanetaryOptions):
    if opt.crop:
        s = int(opt.crop)
    else:
        s = int(math.ceil(2.5 * radius + 16))
    s += s % 2
    return max(32, s)


def build_reference(rd, sc: ScanResult, order, size, count):
    """Average of the best `count` frames, registered by `Registrar` (two rounds)."""
    best = [int(i) for i in order[:count]]
    cuts = [cutout(rd[i], sc.cx[i], sc.cy[i], size) for i in best]
    ref = cuts[0]
    for _round in range(2):
        acc = np.zeros((size, size), np.float64)
        reg = Registrar(ref)
        for i, c in zip(best, cuts):
            dx, dy, _ = reg.shift(c)
            acc += cutout(rd[i], sc.cx[i] + dx, sc.cy[i] + dy, size)
        ref = (acc / len(best)).astype(np.float32)
    return ref


def offsets_chunk(path, idx, cxs, cys, ref):
    rd = _reader(path)
    size = ref.shape[0]
    c = (size - 1) / 2
    out = []
    reg = Registrar(ref)
    for i, cx, cy in zip(idx, cxs, cys):
        cut = cutout(rd[i].astype(np.float32), cx, cy, size)
        dx, dy, resp = reg.shift(cut)
        out.append((int(i), (float(cx - c + dx), float(cy - c + dy)), float(resp)))
    return out


def process_ser(path, out_path=None, options: PlanetaryOptions | None = None,
                progress: Callable[[float, str], None] | None = None,
                cancelled: Callable[[], bool] | None = None):
    """Rank, align and stack a SER video. Returns (record, image float32).

    Writes `out_path` (FITS) and `<out>.json` when out_path is given. Raises PlanetaryError for
    unusable input, Cancelled when cancelled."""
    opt = (options or PlanetaryOptions()).validate()
    progress = progress or (lambda f, m: None)
    cancelled = cancelled or (lambda: False)
    path = Path(path)
    t0 = time.perf_counter()
    rd = SerReader(path)
    n = len(rd)
    if n == 0:
        raise PlanetaryError(f"{path.name} holds no frames")
    from .stacking import default_workers
    workers = default_workers() if opt.workers is None else int(opt.workers)
    workers = min(workers, max(1, -(-n // opt.chunk)))
    runner = _make_runner(workers, cancelled)
    timing = {}
    try:
        # 1. scan
        t = time.perf_counter()
        sc = scan(path, chunk=opt.chunk, progress=lambda f, m: progress(0.4 * f, m), runner=runner)
        timing["scan_s"] = time.perf_counter() - t
        kept, rejected = select_frames(sc, opt)
        if not len(kept):
            raise PlanetaryError(f"no usable frame in {path.name}: "
                                 f"{next(iter(rejected.values())) if rejected else 'empty'}")
        r_med = float(np.median(sc.radius[kept]))
        size = crop_size(r_med, opt)
        # 2. reference
        progress(0.42, "building the reference")
        nref = opt.reference_frames or int(min(50, max(5, round(0.1 * len(kept)))))
        nref = max(1, min(nref, len(kept)))
        ref = build_reference(rd, sc, kept, size, nref)
        ref_disc = detect_disc(ref)
        if ref_disc is None:
            raise PlanetaryError("no planet in the reference image")
        grid = None
        box = opt.box(ref_disc.radius)
        if box:
            grid = make_ap_grid(ref, ref_disc, box, opt.ap_min_contrast)
        # 3. global offsets
        t = time.perf_counter()
        offsets = {}
        jobs = []
        for j0 in range(0, len(kept), opt.chunk):
            idx = [int(i) for i in kept[j0:j0 + opt.chunk]]
            jobs.append((str(path), idx, [float(sc.cx[i]) for i in idx], [float(sc.cy[i]) for i in idx], ref))
        for res in runner.run(offsets_chunk, jobs):
            for i, o, _resp in res:
                offsets[i] = o
            progress(0.42 + 0.06 * len(offsets) / len(kept), f"aligned {len(offsets)}/{len(kept)} globally")
        timing["global_s"] = time.perf_counter() - t
        norms = _normalisation(sc, kept, opt)
        # 4. multi-point alignment: local shifts of every AP in every kept frame
        shifts, ap_stats = {}, {}
        if grid is not None and grid.count:
            t = time.perf_counter()
            shifts, ap_stats = _measure(runner, path, kept, offsets, norms, grid, opt,
                                        lambda f, m: progress(0.48 + 0.25 * f, m))
            timing["ap_s"] = time.perf_counter() - t
        # 5. stacking (and the clipping pass): the progress left after the passes so far
        base = 0.73 if shifts else 0.48
        span = (0.98 - base) / (2 if opt.sigma_clip else 1)
        t = time.perf_counter()
        total, sumsq, count = _accumulate(runner, path, kept, offsets, norms, shifts, ref.shape[0], grid, opt, None,
                                          lambda f, m: progress(base + span * f, m))
        timing["stack_s"] = time.perf_counter() - t
        clipped = 0
        if opt.sigma_clip:
            mean = np.where(count > 0, total / np.maximum(count, 1), 0.0)
            var = np.where(count > 1, sumsq / np.maximum(count, 1) - mean ** 2, 0.0)
            std = np.sqrt(np.maximum(var, 0.0)) + 1e-6
            t = time.perf_counter()
            total2, _, count2 = _accumulate(runner, path, kept, offsets, norms, shifts, ref.shape[0], grid, opt,
                                            (mean.astype(np.float32), std.astype(np.float32), opt.kappa),
                                            lambda f, m: progress(base + span * (1 + f), "clipping: " + m))
            timing["clip_s"] = time.perf_counter() - t
            clipped = int(count.sum() - count2.sum())
            total, count = total2, count2
    finally:
        runner.close()
    image = np.where(count > 0, total / np.maximum(count, 1), 0.0).astype(np.float32)
    uncovered = int((count == 0).sum())
    disc = detect_disc(image)
    if not opt.target:
        opt = dataclasses.replace(opt, target=recorded_target(path))
    rec = _record(path, rd, sc, kept, rejected, offsets, ap_stats, grid, ref_disc, disc, size, nref, opt,
                  clipped, uncovered, timing, time.perf_counter() - t0, out_path)
    if out_path is not None:
        write_stack(out_path, image, rec)
    progress(1.0, "done")
    return rec, image


def recorded_target(path):
    """The target named in the recorder's sidecar `<video>.ser.json`, or ""."""
    try:
        return str(json.loads(Path(str(path) + ".json").read_text()).get("target") or "")
    except (OSError, ValueError, AttributeError):
        return ""


def _normalisation(sc, kept, opt):
    if not opt.normalize:
        return {int(i): None for i in kept}
    best = int(kept[0])
    return {int(i): (float(sc.background[i]), float(sc.signal[best] / sc.signal[i]), float(sc.background[best]))
            for i in kept}


def _measure(runner, path, kept, offsets, norms, grid, opt, progress):
    """{index: AP shifts} relative to the mean geometry, and {index: (APs used, correlation)}.

    The reference is the average of a few frames, so its own geometry carries their seeing
    distortion; seeing distortion averages out over many frames, so the mean shift of every AP
    over all kept frames is the reference's own error and is taken off (APs measured in fewer
    than a quarter of the frames get no correction)."""
    opt_dict = dataclasses.asdict(opt)
    jobs = [(str(path), [(int(i), offsets[int(i)], norms[int(i)]) for i in kept[j0:j0 + opt.chunk]], grid, opt_dict)
            for j0 in range(0, len(kept), opt.chunk)]
    shifts, stats = {}, {}
    for res in runner.run(measure_chunk, jobs):
        for i, sh, corr in res:
            shifts[i] = sh
            stats[i] = (int(np.isfinite(sh[:, 0]).sum()), corr)
        progress(len(shifts) / len(kept), f"measured alignment points in {len(shifts)}/{len(kept)} frames")
    allv = np.stack([shifts[int(i)] for i in kept])
    valid = np.isfinite(allv[..., 0])
    bias = np.where(valid.sum(0)[:, None] >= max(1, len(kept) // 4), np.nanmean(np.where(valid[..., None], allv,
                                                                                          np.nan), axis=0), 0.0)
    bias = np.nan_to_num(bias).astype(np.float32)
    return {i: sh - bias for i, sh in shifts.items()}, stats


def _accumulate(runner, path, kept, offsets, norms, shifts, size, grid, opt, clip, progress):
    total, sumsq, count = np.zeros((size, size)), np.zeros((size, size)), np.zeros((size, size), np.int64)
    opt_dict = dataclasses.asdict(opt)
    jobs = []
    for j0 in range(0, len(kept), opt.chunk):
        items = [(int(i), offsets[int(i)], norms[int(i)], shifts.get(int(i))) for i in kept[j0:j0 + opt.chunk]]
        jobs.append((str(path), items, size, grid, opt_dict, clip))
    done = 0
    for a, b, c, n in runner.run(stack_chunk, jobs):
        total += a
        sumsq += b
        count += c
        done += n
        progress(done / len(kept), f"stacked {done}/{len(kept)} frames")
    return total, sumsq, count


def _iso(t):
    return _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] if t else None


def _record(path, rd, sc, kept, rejected, offsets, ap_stats, grid, ref_disc, disc, size, nref, opt, clipped,
            uncovered, timing, seconds, out_path):
    ts = rd.timestamps
    kept_l = [int(i) for i in kept]
    t_mid = float(np.mean(ts[kept_l])) if ts is not None else None
    good = np.isfinite(sc.quality)
    return {
        "ser": str(path), "target": opt.target, "frames": len(rd), "kept": len(kept_l),
        "rejected": {str(k): v for k, v in sorted(rejected.items())},
        "size": [rd.width, rd.height], "bits": rd.bits, "crop": size, "reference_frames": nref,
        "quality_metric": "mean squared Laplacian (Gaussian sigma 1.5 px) over the disc / disc signal^2",
        "quality": {"best": float(np.nanmax(sc.quality)) if good.any() else None,
                    "median": float(np.nanmedian(sc.quality)) if good.any() else None,
                    "worst_kept": float(sc.quality[kept_l[-1]])},
        "ap_size": grid.size if grid is not None else 0, "aps": grid.count if grid is not None else 0,
        "ap_used_median": float(np.median([v[0] for v in ap_stats.values()])) if ap_stats else None,
        "ap_correlation_median": float(np.median([v[1] for v in ap_stats.values()])) if ap_stats else None,
        "sigma_clip": opt.sigma_clip, "kappa": opt.kappa if opt.sigma_clip else None, "clipped_values": clipped,
        "normalize": opt.normalize, "interpolation": opt.interpolation, "uncovered_pixels": uncovered,
        "time_mid": t_mid, "time_mid_iso": _iso(t_mid),
        "time_first": float(ts[kept_l].min()) if ts is not None else None,
        "time_last": float(ts[kept_l].max()) if ts is not None else None,
        "timestamps": ts is not None,
        "disc": dataclasses.asdict(disc) if disc is not None else None,
        "reference_disc": dataclasses.asdict(ref_disc),
        "frames_used": [{"index": i, "quality": float(sc.quality[i]), "offset": offsets.get(i),
                         "aps_used": ap_stats[i][0] if i in ap_stats else None} for i in kept_l],
        "timing": {**timing, "scan_fps": len(rd) / timing["scan_s"] if timing.get("scan_s") else None,
                   "ap_fps": len(kept_l) / timing["ap_s"] if timing.get("ap_s") else None,
                   "stack_fps": len(kept_l) / timing["stack_s"] if timing.get("stack_s") else None},
        "seconds": seconds, "output": str(out_path) if out_path else None,
        "created": time.time(),
    }


def write_stack(out_path, image, rec):
    """float32 FITS + JSON sidecar."""
    from qhy178.io import write_fits
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = {"IMAGETYP": "Light Frame", "STACKED": (True, "lucky imaging by mosaic"),
           "NCOMBINE": (rec["kept"], "frames stacked"), "NFRAMES": (rec["frames"], "frames in the video"),
           "QUALMETH": "laplacian-energy", "APSIZE": (int(rec["ap_size"]), "[px] alignment points, 0: global"),
           "NAPS": (int(rec["aps"]), "alignment points used"), "SERFILE": Path(rec["ser"]).name[:68],
           "SWCREATE": "mosaic planetary"}
    if rec["target"]:
        hdr["OBJECT"] = rec["target"]
    if rec["time_mid"]:
        hdr["DATE-OBS"] = (_iso(rec["time_first"]), "UTC first frame stacked (mid exposure)")
        hdr["DATE-AVG"] = (rec["time_mid_iso"], "UTC mean time of the frames stacked")
        hdr["DATE-END"] = (_iso(rec["time_last"]), "UTC last frame stacked (mid exposure)")
    if rec["disc"]:
        hdr["PLANCX"] = (round(rec["disc"]["cx"], 3), "[px] disc centre x (0-based)")
        hdr["PLANCY"] = (round(rec["disc"]["cy"], 3), "[px] disc centre y (0-based)")
        hdr["PLANRAD"] = (round(rec["disc"]["radius"], 3), "[px] disc radius (threshold area)")
    if rec["sigma_clip"]:
        hdr["CLIPKAPP"] = (float(rec["kappa"]), "sigma clipping kappa")
    tmp = out_path.with_suffix(".part")
    write_fits(tmp, image, hdr)
    tmp.replace(out_path)
    out_path.with_suffix(".json").write_text(json.dumps(rec, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o).__name__)


def default_output(storage_root, target, when=None) -> Path:
    """<storage root>/planetary/<target>_stack_<yyyymmdd_hhmmss>.fits (never an existing file)."""
    from .storage import safe_name
    when = when or _dt.datetime.now()
    base = Path(storage_root).expanduser() / "planetary"
    name = f"{safe_name(target or 'planet')}_stack_{when.strftime('%Y%m%d_%H%M%S')}"
    p, i = base / f"{name}.fits", 1
    while p.exists():
        p, i = base / f"{name}_{i}.fits", i + 1
    return p


# --- running it for the GUI -------------------------------------------------------------------------
class PlanetaryRunner:
    """One lucky-imaging job at a time: a thread here drives the worker processes.

    Events: `planetary.state` (state "running"/"done"/"failed"/"cancelled", message, record,
    image) and `planetary.progress` (fraction, message)."""

    def __init__(self, bus):
        self.bus = bus
        self._thread = None
        self._cancel = None
        self.last = None

    @property
    def busy(self):
        return self._thread is not None

    def start(self, path, out_path=None, options: PlanetaryOptions | None = None):
        if self._thread is not None:
            raise RuntimeError("a planetary stack is already running")
        opt = (options or PlanetaryOptions()).validate()
        SerReader(path)                       # SerError at once for a bad file
        self._cancel = threading.Event()
        self.bus.emit("planetary.state", state="running", message=f"processing {Path(path).name}", record=None,
                      image=None)
        self._thread = threading.Thread(target=self._run, args=(Path(path), out_path, opt, self._cancel),
                                        name="mosaic-planetary", daemon=True)
        self._thread.start()

    def cancel(self):
        ev = self._cancel
        if ev is not None:
            ev.set()

    def wait(self, timeout=None):
        t = self._thread
        if t is not None:
            t.join(timeout)
        return self._thread is None

    def _run(self, path, out, opt, cancel):
        state, rec, image, msg = "failed", None, None, ""
        try:
            rec, image = process_ser(path, out, opt, cancelled=cancel.is_set,
                                     progress=lambda f, m: self.bus.emit("planetary.progress", fraction=f, message=m))
            state = "done"
            msg = (f"stacked {rec['kept']} of {rec['frames']} frames ({rec['aps']} alignment points) in "
                   f"{rec['seconds']:.1f} s" + (f" -> {Path(out).name}" if out else ""))
            self.last = (rec, image)
        except Cancelled:
            state, msg = "cancelled", "planetary stacking cancelled"
        except (PlanetaryError, ValueError) as e:
            msg = f"planetary stacking failed: {e}"
        except Exception as e:   # noqa: BLE001 - reported on the bus
            msg = f"planetary stacking failed: {type(e).__name__}: {e}"
        finally:
            self._cancel = None
            self._thread = None
            self.bus.log(msg, {"done": "info", "cancelled": "warning"}.get(state, "error"))
            self.bus.emit("planetary.state", state=state, message=msg, record=rec, image=image)
