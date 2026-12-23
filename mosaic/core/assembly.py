"""Mosaic assembly: panel images (typically stacks) with a WCS, reprojected onto one TAN
projection, background-matched and blended into one float32 image.

Steps (`assemble`):

1. Panels: 2-D FITS images. The celestial WCS in the header is used when there is one
   (`CTYPE1/2` RA/DEC, `CRVAL`, `CRPIX`, `CD` or `CDELT`, SIP terms if present); a stacking
   weight map next to a panel (`<name>_weights.fits`, same size) weights its pixels.
2. Prepare (worker processes, one task per panel): NaN (not covered) and zero-weight pixels are
   invalid; they are filled with the (approximately) nearest valid value so that the resampling
   kernel sees data, not a constant step, near the data edge. Per panel: background and noise
   (`qhy178.analysis.background`), stars (`registration.detect_stars`), star-masked background
   medians in 8x8 blocks, and the blending weight: "feather" is min(1, d / feather_px) with d the
   distance (px) to the nearest invalid pixel or the image edge (`cv2.distanceTransform`); "average"
   is 1 on valid data; either times the weight map divided by its median.
3. Plate solving of panels without a WCS (the solver given, the app's `solver.SelectableSolver`
   in the GUI; default `solver.AstrometryNet`; called in this process: solve-field is its own
   process, the built-in solver runs in the calling thread). Hints: the panel's planned centre (`MOSPRA`/`MOSPDEC`, written by the
   mosaic capture and kept in stacks) when it has one, else the position of the panels known so
   far; the scale of the panels known so far, else from FOCALLEN/XPIXSZ/XBINNING. A failed solve
   with hints is retried without the position, then blind.
4. Output frame: a TAN projection, never mirrored, centred on the mosaic (the centre of the
   bounding box of all panel outlines, found iteratively) or on the user's centre (the tangent
   point); scale: the user's, else the median panel scale; rotation (position angle of the image
   +y axis, east of north, as `solver.Solution.rotation_deg`): the user's, 0 with `north_up`,
   else the circular mean of the panels' rotations. The frame is the bounding box of the outlines.
5. Pixel mapping: for every panel, output pixel -> panel pixel is computed exactly (astropy:
   `wcs_pix2world` of the output TAN, then `all_world2pix` of the panel, SIP included) on a
   lattice of nodes every `map_step` output pixels over the panel's bounding box, and interpolated
   between the nodes by separable cubic convolution (Keys, a = -0.5). The interpolation is checked
   against the exact mapping at the midpoints of all cells (and cell edges) that land on the
   panel; the step is halved until the largest error is below `map_tolerance_px` (recorded per
   panel). The mapped positions are rounded to 1/32 px, the resolution `cv2.remap` uses anyway
   (INTER_BITS = 5, so up to 1/64 px), which makes every output pixel independent of the tiling.
6. Background matching: for every pair of overlapping panels, "additive+scale" first measures the
   photometric ratio from stars detected in both (median flux ratio, >= 3 pairs, times the ratio of
   the pixel areas because the resampling does not conserve flux), then the offset between the two
   (scaled) panels as the sigma-clipped median of the differences of their star-masked block
   medians in the overlap. Both are solved globally by least squares (log scale, then offset;
   x_i - x_j = measured for every pair), the median correction of each connected group of panels
   held at 0 (scale 1, offset 0). A group that overlaps no other group (a lone panel) keeps scale 1
   and is shifted so that its median background equals that of the largest group.
7. Tiles (worker processes): every output tile accumulates, for each panel whose outline touches
   it, the corrected panel resampled with `cv2.remap` (Lanczos4, cubic or linear; the weight map
   with linear interpolation) times its weight: "feather" and "average" give the weighted mean,
   "none" takes the panel with the largest feather weight (no blending: seams show; for debugging).
   Panels are always added in the same order, so tiled output equals an untiled run bit for bit
   (tested).
8. Output: float32 FITS with the output WCS (NaN where no panel covers), a weight map
   `<name>_weights.fits` (sum of the weights; 0 where nothing covers) and a JSON record with
   every panel's WCS source, corrections, mapping accuracy and the pairwise measurements.

Memory: the main process writes each finished tile straight into the output files (at most two
tiles per worker are in flight) and never holds the whole mosaic; the viewer gets a copy binned
to at most 16 MP. Panels are prepared by as many workers as `memory_mb` allows (a worker keeps
the heap of its largest task); the tiles run in a second, fresh pool. Measured on a 3x3 mosaic of
3072 x 2048 panels into 41 MP (tests/bench_assembly.py, 4 workers, defaults, 32-core machine):
5.7 s; peak PSS of all processes together 490 MB while preparing (2 panels at once) and 550 MB
during the tiles, of which about 150 MB is the main process's imports. The prepared panels sit
in a work folder next to the output (8 bytes per panel pixel), removed afterwards.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .calibration import Cancelled
from .fitsio import read_fits, read_fits_header

BACKGROUND_MODES = ("additive+scale", "additive", "none")
BLENDS = ("feather", "average", "none")
PANEL_WEIGHTINGS = ("none", "noise")
INTERPOLATIONS = {"lanczos4": cv2.INTER_LANCZOS4, "cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR}
MAP_QUANTUM = 32                  # mapped positions are rounded to 1/32 px (cv2.remap's own resolution)
BLOCK = 8                         # background blocks (px)
MIN_OVERLAP_BLOCKS = 16           # fewer common blocks: the pair is not measured
MIN_STAR_PAIRS = 3
# memory of one prepare task (3072 x 2048 float32 panels): an idle spawned worker holds 41 MB of
# private memory, more once a task has imported scipy and qhy178.analysis (60: a round upper
# figure); the task's arrays peak at 78 MB per 6.3 MP panel (tracemalloc), 108 MB when NaN pixels
# have to be filled (18 bytes per pixel)
PREPARE_WORKER_MB = 60.0
PREPARE_BYTES_PER_PIXEL = 18.0
WCS_KEY = re.compile(r"^(WCSAXES|CTYPE[12]|CUNIT[12]|CRVAL[12]|CRPIX[12]|CDELT[12]|CROTA[12]|CD[12]_[12]|"
                     r"PC[12]_[12]|LONPOLE|LATPOLE|RADESYS|EQUINOX|(A|B|AP|BP)_ORDER|(A|B|AP|BP)_\d+_\d+)$")
COPIED_KEYS = ("OBJECT", "INSTRUME", "TELESCOP", "FOCALLEN", "APTDIA", "XPIXSZ", "YPIXSZ", "XBINNING",
               "YBINNING", "GAIN", "OFFSET", "FILTER", "OBSERVER", "SITELAT", "SITELONG")


class AssemblyError(ValueError):
    """Inputs or options that cannot be assembled (the message names the offending file)."""


def default_workers():
    """Worker processes: half the cores, 1..4 (as stacking)."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


@dataclass
class AssemblyOptions:
    centre: Optional[tuple] = None           # (ra, dec) J2000 deg of the tangent point; None: the mosaic's centre
    scale_arcsec: Optional[float] = None     # None: median panel scale
    rotation_deg: Optional[float] = None     # PA of the output +y axis; None: mean panel rotation
    north_up: bool = False                   # rotation 0 (+y north, +x west: north up, east left in FITS viewers)
    background: str = "additive+scale"
    blend: str = "feather"
    feather_px: float = 100.0                # width of the weight ramp at a panel's data edge (panel px)
    panel_weighting: str = "none"            # "noise": each panel also weighted by 1 / (scale * noise)^2
    use_weight_maps: bool = True             # <name>_weights.fits next to a panel weights its pixels
    interpolation: str = "lanczos4"
    tile_size: int = 512                     # output tile side (px)
    workers: Optional[int] = None            # None: default_workers(); 0: in this process
    memory_mb: float = 384.0                 # limits how many panels are prepared at once (PREPARE_* below)
    map_step: int = 64                       # initial node spacing of the pixel mapping (output px, power of 2)
    map_tolerance_px: float = 0.01           # largest allowed interpolation error of the mapping
    max_output_mp: float = 400.0             # refuse larger outputs (a wrong WCS can make a huge frame)
    solve_timeout_s: float = 60.0
    max_stars: int = 300                     # stars detected per panel (scale matching)

    def validate(self):
        for name, value, allowed in (("background", self.background, BACKGROUND_MODES),
                                     ("blend", self.blend, BLENDS),
                                     ("panel weighting", self.panel_weighting, PANEL_WEIGHTINGS),
                                     ("interpolation", self.interpolation, tuple(INTERPOLATIONS))):
            if value not in allowed:
                raise AssemblyError(f"{name} must be one of {', '.join(allowed)}")
        if not self.feather_px >= 1:
            raise AssemblyError("the feather width must be >= 1 px")
        if self.tile_size < 64:
            raise AssemblyError("tile_size must be >= 64")
        if not (2 <= self.map_step <= 512 and self.map_step & (self.map_step - 1) == 0):
            raise AssemblyError("map_step must be a power of 2 in 2..512")
        if not self.map_tolerance_px > 0:
            raise AssemblyError("map_tolerance_px must be > 0")
        if self.scale_arcsec is not None and not self.scale_arcsec > 0:
            raise AssemblyError("the scale must be > 0")
        if self.centre is not None and not (len(self.centre) == 2 and -90 <= self.centre[1] <= 90):
            raise AssemblyError("the centre must be (ra, dec) with -90 <= dec <= 90")
        if not self.memory_mb > 0:
            raise AssemblyError("memory_mb must be > 0")
        if self.workers is not None and self.workers < 0:
            raise AssemblyError("workers must be >= 0")
        return self


# --- WCS --------------------------------------------------------------------------------------------
def wcs_keywords(header: dict) -> dict:
    """The celestial WCS keywords of a header (SIP terms included)."""
    return {k: v for k, v in header.items() if WCS_KEY.match(str(k))}


def has_celestial_wcs(header: dict) -> bool:
    c1, c2 = str(header.get("CTYPE1", "")).upper(), str(header.get("CTYPE2", "")).upper()
    return (c1.startswith("RA") and c2.startswith("DEC") and all(k in header for k in ("CRVAL1", "CRVAL2",
                                                                                        "CRPIX1", "CRPIX2"))
            and ("CD1_1" in header or "CDELT1" in header))


def make_wcs(header: dict):
    from astropy.wcs import FITSFixedWarning, WCS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(header)


def tan_header(ra, dec, scale_arcsec, rotation_deg, crpix=(1.0, 1.0)) -> dict:
    """TAN WCS (not mirrored) whose image +y axis points at position angle `rotation_deg` (east
    of north) and +x at rotation - 90 deg; CRPIX in FITS (1-based) pixels."""
    s = scale_arcsec / 3600.0
    t = math.radians(rotation_deg)
    return {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CUNIT1": "deg", "CUNIT2": "deg",
            "CRVAL1": float(ra) % 360.0, "CRVAL2": float(dec), "CRPIX1": float(crpix[0]), "CRPIX2": float(crpix[1]),
            "CD1_1": -math.cos(t) * s, "CD1_2": math.sin(t) * s, "CD2_1": math.sin(t) * s, "CD2_2": math.cos(t) * s,
            "RADESYS": "ICRS"}


def standard_coords(ra, dec, ra0, dec0):
    """Gnomonic standard coordinates (xi east, eta north; degrees) of (ra, dec) about (ra0, dec0)."""
    a, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    a0, d0 = math.radians(ra0), math.radians(dec0)
    den = np.sin(d) * math.sin(d0) + np.cos(d) * math.cos(d0) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / den
    eta = (np.sin(d) * math.cos(d0) - np.cos(d) * math.sin(d0) * np.cos(a - a0)) / den
    return np.degrees(xi), np.degrees(eta)


def mean_direction(ra, dec):
    """(ra, dec) of the normalised mean of unit vectors (degrees)."""
    a, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    v = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]).mean(axis=1)
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise AssemblyError("the panels are spread over the whole sky")
    v /= n
    return float(math.degrees(math.atan2(v[1], v[0])) % 360.0), float(math.degrees(math.asin(np.clip(v[2], -1, 1))))


# --- panels -----------------------------------------------------------------------------------------
@dataclass
class Panel:
    path: str
    shape: tuple                             # (h, w)
    header: dict
    weight_path: Optional[str] = None
    wcs_header: Optional[dict] = None        # celestial WCS keywords (None: unknown)
    wcs_source: str = ""                     # "header" or "solved"
    solution: object = None                  # solver.Solution
    solve_s: float = 0.0

    @property
    def name(self):
        return Path(self.path).name

    def set_wcs(self, wcs_header, source):
        from .solver import solution_from_header
        hdr = dict(wcs_header)
        try:
            sol = solution_from_header(hdr, self.shape)
        except Exception as e:   # noqa: BLE001 - astropy raises various types on bad WCS
            raise AssemblyError(f"{self.name}: unusable WCS ({e})") from e
        if not (math.isfinite(sol.scale_arcsec) and sol.scale_arcsec > 0):
            raise AssemblyError(f"{self.name}: unusable WCS (no pixel scale)")
        self.wcs_header, self.wcs_source, self.solution = hdr, source, sol

    def wcs(self):
        return make_wcs(self.wcs_header)

    def boundary_pixels(self, n=32):
        """(4n, 2) points along the outer edge of the pixel area (0-based x, y)."""
        h, w = self.shape
        t = np.linspace(0.0, 1.0, n, endpoint=False)
        x0, x1, y0, y1 = -0.5, w - 0.5, -0.5, h - 0.5
        top = np.stack([x0 + t * (x1 - x0), np.full(n, y0)], 1)
        right = np.stack([np.full(n, x1), y0 + t * (y1 - y0)], 1)
        bottom = np.stack([x1 - t * (x1 - x0), np.full(n, y1)], 1)
        left = np.stack([np.full(n, x0), y1 - t * (y1 - y0)], 1)
        return np.concatenate([top, right, bottom, left])

    def boundary_sky(self, n=32):
        return self.wcs().all_pix2world(self.boundary_pixels(n), 0)


def weights_path_for(path) -> Path:
    p = Path(path)
    return p.with_name(p.stem + "_weights" + p.suffix)


def is_weight_map(path, header=None) -> bool:
    """A stacking weight map (IMAGETYP 'Weight Map'), not an image."""
    if header is None:
        try:
            header = read_fits_header(path)[0]
        except (OSError, ValueError):
            return False
    return str(header.get("IMAGETYP", "")).strip().lower() == "weight map"


def load_panels(paths, use_weight_maps=True) -> list:
    """Panels from FITS paths (headers only). AssemblyError names a file that is not a 2-D image."""
    panels = []
    seen = set()
    for p in paths:
        p = str(p)
        if p in seen:
            continue
        seen.add(p)
        try:
            hdr, _off, _n = read_fits_header(p)
        except (OSError, ValueError) as e:
            raise AssemblyError(f"{Path(p).name}: cannot read ({e})") from e
        if int(hdr.get("NAXIS", 0)) != 2:
            raise AssemblyError(f"{Path(p).name}: not a 2-D image")
        if is_weight_map(p, hdr):
            raise AssemblyError(f"{Path(p).name} is a weight map, not a panel")
        panel = Panel(p, (int(hdr["NAXIS2"]), int(hdr["NAXIS1"])), hdr)
        wp = weights_path_for(p)
        if use_weight_maps and wp.exists():
            try:
                whdr = read_fits_header(wp)[0]
                if (int(whdr.get("NAXIS2", 0)), int(whdr.get("NAXIS1", 0))) == panel.shape:
                    panel.weight_path = str(wp)
            except (OSError, ValueError):
                pass
        if has_celestial_wcs(hdr):
            panel.set_wcs(wcs_keywords(hdr), "header")
        panels.append(panel)
    if not panels:
        raise AssemblyError("no panels")
    return panels


def footprints(paths):
    """Sky outlines of the panels that carry a WCS, for a preview map: {"centre": (ra, dec) or
    None, "panels": [{"path", "has_wcs", "xi", "eta" (degrees about the centre; None without a
    WCS), "error"}]}."""
    out, skies = [], []
    for p in paths:
        item = {"path": str(p), "has_wcs": False, "xi": None, "eta": None, "error": None}
        try:
            panel = load_panels([p], use_weight_maps=False)[0]
            if panel.solution is not None:
                item["has_wcs"] = True
                sky = panel.boundary_sky(8)
                skies.append(sky)
                item["_sky"] = sky
        except AssemblyError as e:
            item["error"] = str(e)
        out.append(item)
    centre = None
    if skies:
        allsky = np.concatenate(skies)
        centre = mean_direction(allsky[:, 0], allsky[:, 1])
        for item in out:
            sky = item.pop("_sky", None)
            if sky is not None:
                xi, eta = standard_coords(sky[:, 0], sky[:, 1], *centre)
                item["xi"], item["eta"] = xi.tolist(), eta.tolist()
    return {"centre": centre, "panels": out}


# --- prepare (worker processes) -------------------------------------------------------------------------
def fill_nearest(img, valid):
    """Replace invalid pixels (in place) by the value of the nearest valid pixel (nearest by
    OpenCV's 5x5 distance mask, an approximation of the Euclidean distance; ties broken by it)."""
    inval = (~valid).astype(np.uint8)
    _d, labels = cv2.distanceTransformWithLabels(inval, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    # labels number the zero (valid) pixels in raster order, from 1
    vals = img[valid]
    img[~valid] = vals[labels[~valid] - 1]
    return img


def feather_weight(valid, feather_px):
    """min(1, distance to the nearest invalid pixel or the image edge / feather_px), 0 on invalid."""
    pad = cv2.copyMakeBorder(valid.view(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    d = cv2.distanceTransform(pad, cv2.DIST_L2, cv2.DIST_MASK_5)
    del pad
    d *= np.float32(1.0 / feather_px)
    np.minimum(d, np.float32(1.0), out=d)
    return np.ascontiguousarray(d[1:-1, 1:-1])


def background_blocks(img, valid, bg, noise, block=BLOCK, strip_blocks=16):
    """Star-masked medians of block x block cells (NaN where less than half the cell is usable).
    Masked: pixels above bg + 3 noise, grown by 3 px, and invalid pixels."""
    h, w = img.shape
    nby, nbx = h // block, w // block
    out = np.full((nby, nbx), np.nan, np.float32)
    kernel = np.ones((7, 7), np.uint8)
    thr = np.float32(bg + 3.0 * noise)
    for b0 in range(0, nby, strip_blocks):
        b1 = min(nby, b0 + strip_blocks)
        r0, r1 = b0 * block, b1 * block
        # rows around the strip so the dilation sees stars just outside it
        e0, e1 = max(0, r0 - 3), min(h, r1 + 3)
        bright = cv2.dilate((img[e0:e1] > thr).astype(np.uint8), kernel)[r0 - e0:r1 - e0, :nbx * block]
        good = valid[r0:r1, :nbx * block] & (bright == 0)
        vals = np.where(good, img[r0:r1, :nbx * block], np.nan).reshape(b1 - b0, block, nbx, block)
        vals = vals.transpose(0, 2, 1, 3).reshape(b1 - b0, nbx, block * block)
        enough = np.isfinite(vals).sum(axis=2) >= block * block // 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(vals, axis=2)
        out[b0:b1] = np.where(enough, med, np.nan)
    return out


def _peak_rss_mb():
    """Peak resident memory of this process (VmHWM, Linux), MB; None elsewhere. Not
    getrusage's ru_maxrss: a spawned worker inherits its parent's value across fork + exec."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def prepare_panel(index, path, weight_path, work, blend, feather_px, max_stars):
    """Read a panel, fill invalid pixels, measure it and store the image and the blending weight
    as .npy in `work`. Returns a dict ("error" when it cannot be used)."""
    t0 = time.perf_counter()
    from qhy178 import analysis

    from .registration import detect_stars
    try:
        img, _hdr = read_fits(path)
    except (OSError, ValueError) as e:
        return {"index": index, "error": f"cannot read: {e}"}
    img = np.asarray(img, np.float32)       # read_fits returns a new native-order array
    valid = np.isfinite(img)
    wmap = None
    if weight_path:
        try:
            wmap, _ = read_fits(weight_path)
            wmap = np.asarray(wmap, np.float32)
            valid &= np.isfinite(wmap) & (wmap > 0)
        except (OSError, ValueError):
            wmap = None
    nvalid = int(valid.sum())
    if nvalid == 0:
        return {"index": index, "error": "no valid pixels"}
    if nvalid < valid.size:
        fill_nearest(img, valid)
    bg, noise = analysis.background(img)
    stars = detect_stars(img, max_stars=max_stars, bg=bg, noise=noise)
    if blend == "average":
        wt = valid.astype(np.float32)
    else:
        wt = feather_weight(valid, feather_px)
    if wmap is not None:
        med = float(np.median(wmap[valid]))
        if med > 0:
            wmap *= np.float32(1.0 / med)
            wmap[~valid] = 0
            wt *= wmap
        del wmap
    wt[~valid] = 0
    blocks = background_blocks(img, valid, bg, noise)
    np.save(Path(work) / f"img_{index:04d}.npy", img)
    np.save(Path(work) / f"wt_{index:04d}.npy", wt)
    return {"index": index, "error": None, "bg": float(bg), "noise": float(noise),
            "stars_xy": stars.xy, "stars_flux": stars.flux, "valid_fraction": nvalid / valid.size,
            "blocks": blocks, "ms": round((time.perf_counter() - t0) * 1000, 1), "rss_mb": _peak_rss_mb()}


# --- pixel mapping ---------------------------------------------------------------------------------------
@dataclass
class Lattice:
    """Exact output -> panel pixel positions at nodes (gx0 + step i, gy0 + step j) of the output
    grid; `nodes` (ny, nx, 2) float64 (x, y)."""
    gx0: int
    gy0: int
    step: int
    nodes: np.ndarray

    def evaluate(self, xs, ys):
        """Panel (x, y) for every output pixel of the grid xs (columns) x ys (rows), by separable
        cubic convolution of the nodes. Each value depends only on its own (x, y), never on
        which other pixels are evaluated with it."""
        ix, wx = _keys(np.asarray(xs, np.float64), self.gx0, self.step)
        iy, wy = _keys(np.asarray(ys, np.float64), self.gy0, self.step)
        lo, hi = int(iy.min()) - 1, int(iy.max()) + 3
        n = self.nodes[lo:hi]
        a = (wx[0][None, :, None] * n[:, ix - 1] + wx[1][None, :, None] * n[:, ix]
             + wx[2][None, :, None] * n[:, ix + 1] + wx[3][None, :, None] * n[:, ix + 2])
        j = iy - lo
        out = (wy[0][:, None, None] * a[j - 1] + wy[1][:, None, None] * a[j]
               + wy[2][:, None, None] * a[j + 1] + wy[3][:, None, None] * a[j + 2])
        return out[..., 0], out[..., 1]


def _keys(coords, origin, step):
    """Node index and the four Keys (a = -0.5) cubic convolution weights for offsets -1..2."""
    u = (coords - origin) / step
    i = np.floor(u).astype(np.int64)
    t = u - i
    t2, t3 = t * t, t * t * t
    return i, (-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2)


def exact_map(out_wcs, panel_wcs, xs, ys):
    """Exact panel (x, y) of the output pixels xs x ys (2-D arrays (len(ys), len(xs)))."""
    gx, gy = np.meshgrid(np.asarray(xs, float), np.asarray(ys, float))
    ra, dec = out_wcs.wcs_pix2world(gx.ravel(), gy.ravel(), 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        px, py = panel_wcs.all_world2pix(ra, dec, 0, quiet=True)
    return px.reshape(gx.shape), py.reshape(gx.shape)


def build_lattice(out_wcs, panel_wcs, bbox, panel_shape, step, tolerance, min_step=2):
    """Lattice over the output bbox (x0, y0, x1, y1; end exclusive), refined until the cubic
    interpolation is within `tolerance` px of the exact mapping at the midpoints of the cells and
    of their edges (only where they land on the panel, with a 2 px margin).
    Returns (lattice, max error px)."""
    x0, y0, x1, y1 = bbox
    h, w = panel_shape
    while True:
        gx0 = (x0 // step - 1) * step
        gy0 = (y0 // step - 1) * step
        nx = (x1 - 1 - gx0) // step + 3
        ny = (y1 - 1 - gy0) // step + 3
        xs = gx0 + step * np.arange(nx)
        ys = gy0 + step * np.arange(ny)
        px, py = exact_map(out_wcs, panel_wcs, xs, ys)
        lat = Lattice(int(gx0), int(gy0), int(step), np.stack([px, py], axis=-1))
        # test points: cell centres and edge midpoints of the cells between nodes 1 .. n-2
        half = step / 2.0
        cx = xs[1:-2] + half
        cy = ys[1:-2] + half
        err = 0.0
        for tx, ty in ((cx, cy), (xs[1:-2], cy), (cx, ys[1:-2])):
            ex, ey = exact_map(out_wcs, panel_wcs, tx, ty)
            ix, iy = lat.evaluate(tx, ty)
            on = (ex > -2.5) & (ex < w + 1.5) & (ey > -2.5) & (ey < h + 1.5)
            if on.any():
                d = np.hypot(ix - ex, iy - ey)[on]
                err = max(err, float(np.nanmax(d)) if np.isfinite(d).any() else math.inf)
        if err <= tolerance or step <= min_step:
            return lat, err
        step //= 2


# --- tiles (worker processes) -------------------------------------------------------------------------------
def render_tile(r0, r1, c0, c1, items, blend, interpolation):
    """One output tile. items: [(index, img_path, wt_path, (h, w), lattice, bbox, a, b, weight)] in
    panel order. Returns (r0, c0, image float32 (NaN: not covered), weight sum float32, rss MB)."""
    th, tw = r1 - r0, c1 - c0
    num = np.zeros((th, tw), np.float64)
    den = np.zeros((th, tw), np.float64)
    best = np.zeros((th, tw), np.float64) if blend == "none" else None
    pick = np.full((th, tw), np.nan, np.float64) if blend == "none" else None
    interp = INTERPOLATIONS[interpolation]
    for _index, img_path, wt_path, (h, w), lat, bbox, a, b, pw in items:
        ix0, iy0 = max(c0, bbox[0]), max(r0, bbox[1])
        ix1, iy1 = min(c1, bbox[2]), min(r1, bbox[3])
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        mx, my = lat.evaluate(np.arange(ix0, ix1), np.arange(iy0, iy1))
        mx = np.round(mx * MAP_QUANTUM) / MAP_QUANTUM
        my = np.round(my * MAP_QUANTUM) / MAP_QUANTUM
        inside = (mx >= -0.5) & (mx <= w - 0.5) & (my >= -0.5) & (my <= h - 0.5)
        if not inside.any():
            continue
        # the panel data around the tile, with room for the kernel (Lanczos4: -3 .. +4 px)
        sx0 = int(max(0, math.floor(mx[inside].min()) - 5))
        sx1 = int(min(w, math.ceil(mx[inside].max()) + 6))
        sy0 = int(max(0, math.floor(my[inside].min()) - 5))
        sy1 = int(min(h, math.ceil(my[inside].max()) + 6))
        src = np.ascontiguousarray(np.load(img_path, mmap_mode="r")[sy0:sy1, sx0:sx1], np.float32)
        wsrc = np.ascontiguousarray(np.load(wt_path, mmap_mode="r")[sy0:sy1, sx0:sx1], np.float32)
        fx = np.where(inside, mx - sx0, -1e4).astype(np.float32)      # exact: multiples of 1/32
        fy = np.where(inside, my - sy0, -1e4).astype(np.float32)
        v = cv2.remap(src, fx, fy, interp, borderMode=cv2.BORDER_REPLICATE)
        wv = cv2.remap(wsrc, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        wv = np.where(inside, wv.astype(np.float64) * pw, 0.0)
        corr = v.astype(np.float64) * a + b
        sl = (slice(iy0 - r0, iy1 - r0), slice(ix0 - c0, ix1 - c0))
        num[sl] += wv * corr
        den[sl] += wv
        if best is not None:
            take = wv > best[sl]
            best[sl] = np.where(take, wv, best[sl])
            pick[sl] = np.where(take, corr, pick[sl])
    if blend == "none":
        img = pick.astype(np.float32)
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            img = np.where(den > 0, num / den, np.nan).astype(np.float32)
    return r0, c0, img, den.astype(np.float32), _peak_rss_mb()


# --- output frame --------------------------------------------------------------------------------------------
@dataclass
class Frame:
    header: dict                             # TAN WCS keywords (CRPIX 1-based)
    shape: tuple                             # (h, w)
    ra: float                                # tangent point
    dec: float
    scale_arcsec: float
    rotation_deg: float
    outlines: list                           # per panel (n, 2) output pixel coordinates (x, y)

    def wcs(self):
        return make_wcs(self.header)


def circular_mean_deg(angles):
    a = np.radians(np.asarray(angles, float))
    return float(math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())) % 360.0)


def plan_frame(panels, opt: AssemblyOptions) -> Frame:
    """The output TAN frame that holds every panel (see the module docstring, step 4)."""
    sols = [p.solution for p in panels]
    scale = float(opt.scale_arcsec) if opt.scale_arcsec else float(np.median([s.scale_arcsec for s in sols]))
    if opt.north_up:
        rot = 0.0
    elif opt.rotation_deg is not None:
        rot = float(opt.rotation_deg) % 360.0
    else:
        rot = circular_mean_deg([s.rotation_deg for s in sols])
    skies = [p.boundary_sky() for p in panels]
    allsky = np.concatenate(skies)
    if opt.centre is not None:
        ra, dec = float(opt.centre[0]) % 360.0, float(opt.centre[1])
    else:
        ra, dec = mean_direction(allsky[:, 0], allsky[:, 1])
        for _ in range(3):            # move the tangent point to the centre of the bounding box
            w = make_wcs(tan_header(ra, dec, scale, rot))
            x, y = w.wcs_world2pix(allsky[:, 0], allsky[:, 1], 0)
            cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
            nra, ndec = w.wcs_pix2world([[cx, cy]], 0)[0]
            done = math.hypot(cx, cy) < 0.01
            ra, dec = float(nra) % 360.0, float(ndec)
            if done:
                break
    w = make_wcs(tan_header(ra, dec, scale, rot))
    x, y = w.wcs_world2pix(allsky[:, 0], allsky[:, 1], 0)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise AssemblyError("a panel lies more than 90 degrees from the mosaic centre")
    pad = 1
    xmin, ymin = math.floor(x.min()) - pad, math.floor(y.min()) - pad
    width, height = math.ceil(x.max()) - xmin + 1 + pad, math.ceil(y.max()) - ymin + 1 + pad
    if width * height > opt.max_output_mp * 1e6:
        raise AssemblyError(f"the mosaic would be {width} x {height} px ({width * height / 1e6:.0f} MP), more than "
                            f"{opt.max_output_mp:.0f} MP: check the panels' WCS and the scale")
    hdr = tan_header(ra, dec, scale, rot, crpix=(1.0 - xmin, 1.0 - ymin))
    outlines, k = [], 0
    for sky in skies:
        n = len(sky)
        outlines.append(np.stack([x[k:k + n] - xmin, y[k:k + n] - ymin], 1))
        k += n
    return Frame(hdr, (int(height), int(width)), ra, dec, scale, rot, outlines)


def outline_bbox(outline, shape, margin=2):
    h, w = shape
    x0 = max(0, int(math.floor(outline[:, 0].min())) - margin)
    y0 = max(0, int(math.floor(outline[:, 1].min())) - margin)
    x1 = min(w, int(math.ceil(outline[:, 0].max())) + margin + 1)
    y1 = min(h, int(math.ceil(outline[:, 1].max())) + margin + 1)
    return x0, y0, x1, y1


# --- background matching ----------------------------------------------------------------------------------
def clipped_median(d, kappa=3.0, iterations=5):
    """(median, robust sigma, n kept) of d after iterative kappa-sigma clipping (MAD sigma)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return math.nan, math.nan, 0
    for _ in range(iterations):
        med = float(np.median(d))
        sig = 1.4826 * float(np.median(np.abs(d - med)))
        if sig == 0:
            break
        keep = np.abs(d - med) <= kappa * sig
        if keep.all():
            break
        d = d[keep]
    med = float(np.median(d))
    return med, 1.4826 * float(np.median(np.abs(d - med))), len(d)


def components(n, edges):
    """Connected groups of 0..n-1 joined by `edges` [(i, j)], largest first (ties: lowest index)."""
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in edges:
        parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def solve_relative(n, pairs):
    """x (n,) with x_i - x_j ~ value for pairs [(i, j, value, weight)] (weighted least squares),
    the median of every connected group held at 0; panels without pairs get 0.
    Returns (x, residual per pair)."""
    x = np.zeros(n)
    if not pairs:
        return x, []
    a = np.zeros((len(pairs), n))
    rhs = np.zeros(len(pairs))
    for k, (i, j, v, wgt) in enumerate(pairs):
        sw = math.sqrt(max(wgt, 1e-12))
        a[k, i], a[k, j], rhs[k] = sw, -sw, sw * v
    sol, *_ = np.linalg.lstsq(a, rhs, rcond=None)      # minimum norm: each group sums to 0
    for g in components(n, [(i, j) for i, j, _v, _w in pairs]):
        x[g] = sol[g] - np.median(sol[g])
    resid = [float(v - (x[i] - x[j])) for i, j, v, _w in pairs]
    return x, resid


def _overlapping_pairs(frame, n):
    boxes = [outline_bbox(o, frame.shape, 0) for o in frame.outlines]
    out = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                out.append((i, j))
    return out


def match_backgrounds(panels, prepared, frame, mode):
    """Per-panel corrections (a, b): corrected = a x + b. Returns (a, b, pair records, notes)."""
    n = len(panels)
    a, b = np.ones(n), np.zeros(n)
    notes, records = [], []
    if mode == "none":
        return a, b, records, notes
    from scipy.spatial import cKDTree
    wcs = [p.wcs() for p in panels]
    # block centres of every panel on the sky
    centres = []
    for i, p in enumerate(panels):
        blk = prepared[i]["blocks"]
        by, bx = np.nonzero(np.isfinite(blk))
        px, py = (bx + 0.5) * BLOCK - 0.5, (by + 0.5) * BLOCK - 0.5
        ra, dec = wcs[i].all_pix2world(px, py, 0) if len(px) else (np.zeros(0), np.zeros(0))
        centres.append((blk[by, bx].astype(np.float64), ra, dec))
    candidates = _overlapping_pairs(frame, n)
    overlap = {}
    for i, j in candidates:
        vi, ra, dec = centres[i]
        if not len(vi):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x, y = wcs[j].all_world2pix(ra, dec, 0, quiet=True)
        bj = prepared[j]["blocks"]
        bx = np.floor((x + 0.5) / BLOCK)
        by = np.floor((y + 0.5) / BLOCK)
        ok = np.isfinite(bx) & np.isfinite(by) & (bx >= 0) & (by >= 0) & (bx < bj.shape[1]) & (by < bj.shape[0])
        vj = np.full(len(vi), np.nan)
        vj[ok] = bj[by[ok].astype(int), bx[ok].astype(int)]
        both = np.isfinite(vj)
        if both.sum() >= MIN_OVERLAP_BLOCKS:
            overlap[(i, j)] = (vi[both], vj[both])
    # photometric scale from stars seen in both panels
    log_pairs = []
    star_info = {}
    if mode == "additive+scale":
        sky = []
        for i in range(n):
            xy = prepared[i]["stars_xy"]
            sky.append(wcs[i].all_pix2world(xy, 0) if len(xy) else np.zeros((0, 2)))
        for (i, j) in overlap:
            xy_j = prepared[j]["stars_xy"]
            if not len(sky[i]) or not len(xy_j):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pj = wcs[j].all_world2pix(sky[i], 0, quiet=True)
            dist, k = cKDTree(xy_j).query(pj, distance_upper_bound=1.5)
            m = np.isfinite(dist)
            fi, fj = prepared[i]["stars_flux"][m], prepared[j]["stars_flux"][k[m]]
            good = (fi > 0) & (fj > 0)
            star_info[(i, j)] = int(good.sum())
            if good.sum() >= MIN_STAR_PAIRS:
                lr, _sig, nk = clipped_median(np.log(fi[good] / fj[good]))
                # the resampling keeps values per pixel: a panel's output level scales with its pixel area
                lr += 2.0 * math.log(panels[i].solution.scale_arcsec / panels[j].solution.scale_arcsec)
                log_pairs.append((i, j, -lr, nk))
        loga, resid = solve_relative(n, log_pairs)
        a = np.exp(loga)
        connected = {i for p in log_pairs for i in p[:2]}
        lone = [panels[i].name for i in range(n) if i not in connected and any(i in k for k in overlap)]
        if lone:
            notes.append(f"scale not measured (fewer than {MIN_STAR_PAIRS} common stars): {', '.join(lone)}")
    off_pairs = []
    for (i, j), (vi, vj) in overlap.items():
        d, sig, nk = clipped_median(a[i] * vi - a[j] * vj)
        if math.isfinite(d):
            off_pairs.append((i, j, -d, nk))
    b, resid = solve_relative(n, off_pairs)
    groups = components(n, [(i, j) for i, j, _v, _w in off_pairs])
    level = [a[i] * prepared[i]["bg"] + b[i] for i in range(n)]
    main_level = float(np.median([level[i] for i in groups[0]]))
    for g in groups[1:]:
        shift = main_level - float(np.median([level[i] for i in g]))
        b[g] += shift
        notes.append(f"{', '.join(panels[i].name for i in g)}: overlaps no other panel; background set to the "
                     f"median level of the others")
    off = {(i, j): (v, w) for i, j, v, w in off_pairs}
    lsc = {(i, j): v for i, j, v, _w in log_pairs}
    for (i, j) in overlap:
        rec = {"i": i, "j": j, "blocks": int(len(overlap[(i, j)][0])), "star_pairs": star_info.get((i, j)),
               "scale": math.exp(-lsc[(i, j)]) if (i, j) in lsc else None,
               "offset": -off[(i, j)][0] if (i, j) in off else None}
        if (i, j) in off:
            vi, vj = overlap[(i, j)]
            rec["residual"] = clipped_median((a[i] * vi + b[i]) - (a[j] * vj + b[j]))[0]
        records.append(rec)
    return a, b, records, notes


# --- output files --------------------------------------------------------------------------------------------
class _FitsOut:
    """A float32 FITS file of a known size, written row segment by row segment (no full array)."""

    def __init__(self, path, shape, cards):
        from astropy.io import fits
        h, w = shape
        hdr = fits.Header()
        for k, v in (("SIMPLE", True), ("BITPIX", -32), ("NAXIS", 2), ("NAXIS1", int(w)), ("NAXIS2", int(h))):
            hdr[k] = v
        for k, v in cards.items():
            if isinstance(v, str):
                v = v.encode("ascii", "replace").decode("ascii")
            hdr[k] = v
        raw = hdr.tostring().encode("ascii")
        self.path, self.shape, self.offset = Path(path), (h, w), len(raw)
        n = h * w * 4
        with open(self.path, "wb") as f:
            f.write(raw)
            f.truncate(len(raw) + -(-n // 2880) * 2880)
        self.fd = os.open(self.path, os.O_WRONLY)

    def write(self, r0, c0, block):
        w = self.shape[1]
        data = np.ascontiguousarray(block, ">f4")
        if c0 == 0 and data.shape[1] == w:
            os.pwrite(self.fd, data.tobytes(), self.offset + r0 * w * 4)
            return
        for k in range(data.shape[0]):
            os.pwrite(self.fd, data[k].tobytes(), self.offset + ((r0 + k) * w + c0) * 4)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class _FitsRowsF32:
    """Rows of a float32 FITS file (as written here) read with plain file reads: no memory map,
    so pages read once do not stay resident in this process."""

    def __init__(self, path):
        hdr, self.offset, _n = read_fits_header(path)
        if int(hdr.get("BITPIX", 0)) != -32 or int(hdr.get("NAXIS", 0)) != 2:
            raise AssemblyError(f"{Path(path).name}: not a 2-D float32 FITS image")
        self.shape = (int(hdr["NAXIS2"]), int(hdr["NAXIS1"]))
        self.path = Path(path)

    def rows(self, r0, r1, f=None):
        w = self.shape[1]
        own = f is None
        f = open(self.path, "rb") if own else f
        try:
            f.seek(self.offset + r0 * w * 4)
            return np.fromfile(f, ">f4", (r1 - r0) * w).reshape(r1 - r0, w).astype(np.float32)
        finally:
            if own:
                f.close()

    def sample(self, max_values=2e6):
        """Every k-th value of every k-th row (k from max_values), finite values only."""
        h, w = self.shape
        k = max(1, int(math.sqrt(h * w / max_values)))
        with open(self.path, "rb") as f:
            vals = np.concatenate([self.rows(r, r + 1, f)[0, ::k] for r in range(0, h, k)])
        return vals[np.isfinite(vals)]


def display_image(path, max_pixels=16e6, strip_rows=512):
    """The mosaic for a viewer: float32, binned by the smallest integer factor that leaves at most
    `max_pixels` (mean of the covered pixels); NaN replaced by the 0.1st percentile of the data so
    that automatic levels work. Returns (image, factor)."""
    src = _FitsRowsF32(path)
    h, w = src.shape
    f = max(1, math.ceil(math.sqrt(h * w / max_pixels)))
    oh, ow = h // f, w // f
    out = np.empty((oh, ow), np.float32)
    rows = max(f, (strip_rows // f) * f)
    with open(src.path, "rb") as fh:
        for r0 in range(0, oh * f, rows):
            r1 = min(oh * f, r0 + rows)
            a = src.rows(r0, r1, fh)[:, :ow * f]
            if f > 1:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    a = np.nanmean(a.reshape((r1 - r0) // f, f, ow, f), axis=(1, 3))
            out[r0 // f:r1 // f] = a
    sample = out[::4, ::4]
    sample = sample[np.isfinite(sample)]
    fill = np.float32(np.percentile(sample, 0.1) if len(sample) else 0.0)
    np.copyto(out, fill, where=~np.isfinite(out))
    return out, f


def binned_wcs_header(header: dict, factor: int) -> dict:
    """The WCS of the image binned factor x factor as `display_image` bins it (binned pixel u
    covers pixels f u .. f u + f - 1)."""
    out = dict(header)
    if factor != 1:
        for k in ("CRPIX1", "CRPIX2"):
            out[k] = (float(header[k]) + (factor - 1) / 2.0) / factor
        for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
            out[k] = float(header[k]) * factor
    return out


def _mtf(m, x):
    return np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, (m - 1) * x / ((2 * m - 1) * x - m)))


def export_preview(fits_path, out_path, target_bkg=0.25, shadows_sigma=2.8, strip_rows=512):
    """A 16-bit stretched preview (PNG or TIFF, by the suffix; rows as stored, row 0 first) of a
    FITS image: black point median - 2.8 sigma (MAD), white point the 99.99th percentile, midtones
    moving the median to `target_bkg` (as the viewer's Auto STF); NaN black. Returns out_path."""
    out_path = Path(out_path)
    if out_path.suffix.lower() not in (".png", ".tif", ".tiff"):
        raise AssemblyError("the preview must be .png, .tif or .tiff")
    src = _FitsRowsF32(fits_path)
    h, w = src.shape
    sample = src.sample().astype(np.float64)
    if not len(sample):
        raise AssemblyError("the image has no data")
    med = float(np.median(sample))
    mad = 1.4826 * float(np.median(np.abs(sample - med)))
    lo = med - shadows_sigma * mad
    hi = float(np.percentile(sample, 99.99))
    hi = hi if hi > lo else lo + 1.0
    mn = (med - lo) / (hi - lo)
    m = float(_mtf(target_bkg, np.array(mn))) if 0 < mn < 1 else 0.5
    out = np.empty((h, w), np.uint16)
    for r0 in range(0, h, strip_rows):
        r1 = min(h, r0 + strip_rows)
        x = (src.rows(r0, r1).astype(np.float64) - lo) / (hi - lo)
        y = np.nan_to_num(_mtf(m, np.clip(x, 0, 1)), nan=0.0)
        out[r0:r1] = np.round(y * 65535).astype(np.uint16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), out):
        raise AssemblyError(f"cannot write {out_path}")
    return out_path


def weights_output(out_path):
    p = Path(out_path)
    return p.with_name(p.stem + "_weights" + p.suffix)


def default_output(storage_root, target, npanels, when=None) -> Path:
    """<storage root>/mosaics/<target>_mosaic_<n>p_<yyyymmdd_hhmmss>.fits (never an existing file)."""
    from .storage import safe_name
    when = when or _dt.datetime.now()
    base = Path(storage_root).expanduser() / "mosaics"
    name = f"{safe_name(target or 'mosaic')}_mosaic_{npanels}p_{when.strftime('%Y%m%d_%H%M%S')}"
    p, i = base / f"{name}.fits", 1
    while p.exists():
        p, i = base / f"{name}_{i}.fits", i + 1
    return p


# --- solving -------------------------------------------------------------------------------------------------
class _CancelFlag:
    def __init__(self, cancelled):
        self.cancelled = cancelled

    def is_set(self):
        return self.cancelled()


def _scale_from_header(hdr):
    try:
        fl, pix = float(hdr.get("FOCALLEN") or 0), float(hdr.get("XPIXSZ") or 0)
        binning = float(hdr.get("XBINNING") or 1)
    except (TypeError, ValueError):
        return None
    return 206.264806 * pix * binning / fl if fl > 0 and pix > 0 else None


def _planned_centre(hdr):
    """(MOSPRA, MOSPDEC) of a panel captured by the mosaic runner, or None."""
    try:
        ra, dec = float(hdr["MOSPRA"]), float(hdr["MOSPDEC"])
    except (KeyError, TypeError, ValueError):
        return None
    return (ra % 360.0, dec) if -90.0 <= dec <= 90.0 else None


def solve_panel(panel, image, known, solver, timeout_s, cancelled):
    """Plate-solve `panel` (its prepared image) with hints from the panels in `known`; sets its WCS."""
    from .solver import SolveError
    t0 = time.monotonic()
    attempts = []
    planned = _planned_centre(panel.header)
    if planned is not None:
        sols = [k.solution for k in known]
        scale = float(np.median([s.scale_arcsec for s in sols])) if sols else _scale_from_header(panel.header)
        h, w = image.shape[:2]
        # the panel was centred within a few arcmin of its planned centre: a field radius will do
        diag = math.hypot(w, h) * scale / 3600 if scale else 2.0
        hint = {"ra": planned[0], "dec": planned[1], "radius_deg": min(3.0, max(0.5, diag))}
        if scale:
            attempts.append({"scale_arcsec": scale, "scale_tolerance": 0.1 if sols else 0.2, **hint})
        attempts.append(hint)
    if known:
        sols = [k.solution for k in known]
        scale = float(np.median([s.scale_arcsec for s in sols]))
        ra, dec = mean_direction([s.ra for s in sols], [s.dec for s in sols])
        from .astro import separation_deg
        spread = max(separation_deg(ra, dec, s.ra, s.dec) for s in sols)
        diag = max(math.hypot(s.width_deg, s.height_deg) for s in sols)
        radius = max(1.0, spread + 2.0 * diag)
        attempts.append({"scale_arcsec": scale, "scale_tolerance": 0.1, "ra": ra, "dec": dec, "radius_deg": radius})
        attempts.append({"scale_arcsec": scale, "scale_tolerance": 0.1})
    else:
        scale = _scale_from_header(panel.header)
        if scale:
            attempts.append({"scale_arcsec": scale, "scale_tolerance": 0.2})
    attempts.append({})
    flag = _CancelFlag(cancelled)
    last = None
    for kw in attempts:
        try:
            sol = solver.solve(image, timeout_s=timeout_s, cancel=flag, **kw)
        except SolveError as e:
            if cancelled():
                raise Cancelled from e
            last = e
            continue
        panel.set_wcs(wcs_keywords(sol.header), "solved")
        panel.solve_s = time.monotonic() - t0
        return panel
    raise AssemblyError(f"{panel.name}: no WCS in the header and plate solving failed: {last}")


# --- the whole mosaic ----------------------------------------------------------------------------------------
def _worker_init():
    try:
        cv2.setNumThreads(2)        # several workers: do not oversubscribe the cores
    except Exception:   # noqa: BLE001 - best effort
        pass


class _Pool:
    """Runs tasks in spawned worker processes (workers > 0) or inline and yields the results as
    they complete, checking `cancelled` in between. At most 2 tasks per worker are submitted at a
    time, so finished results (whole tiles) cannot pile up when the main process falls behind."""

    def __init__(self, workers, cancelled):
        self.workers, self.cancelled = workers, cancelled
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
        todo = iter(jobs)
        pending = set()

        def submit():
            for job in todo:
                pending.add(self.pool.submit(fn, *job))
                if len(pending) >= 2 * self.workers:
                    break
        try:
            submit()
            while pending:
                done, _ = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                pending.difference_update(done)
                if self.cancelled():
                    raise Cancelled
                for fut in done:
                    yield fut.result()
                submit()
        finally:
            for fut in pending:
                fut.cancel()

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None


def assemble(paths, out_path, options: AssemblyOptions | None = None, solver=None,
             progress: Callable[[float, str], None] | None = None, cancelled: Callable[[], bool] | None = None,
             on_frame: Callable[[dict], None] | None = None, work_dir=None, display_max_pixels=16e6):
    """Assemble the panels in `paths` into a float32 FITS at `out_path`. Returns (record, display
    image (see `display_image`)). Also written: `<out>_weights.fits` and `<out>.json`.
    `on_frame(info)` is called once the output frame is known (see `frame_info`).
    Raises AssemblyError for bad inputs, Cancelled when cancelled."""
    opt = (options or AssemblyOptions()).validate()
    progress = progress or (lambda f, m: None)
    cancelled = cancelled or (lambda: False)
    t0 = time.perf_counter()
    times = {}
    out_path = Path(out_path)
    panels = load_panels(paths, opt.use_weight_maps)
    n = len(panels)
    notes = []
    missing = [p for p in panels if p.solution is None]
    if missing:
        if solver is None:
            from .solver import AstrometryNet
            solver = AstrometryNet()
        if not solver.available():
            raise AssemblyError(f"{', '.join(p.name for p in missing)}: no WCS in the header, and plate solving is "
                                f"not available ({solver.why_unavailable()})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".mosaic-assembly-", dir=work_dir or out_path.parent))
    workers = default_workers() if opt.workers is None else int(opt.workers)
    need = sum(p.shape[0] * p.shape[1] for p in panels) * 8
    free = shutil.disk_usage(work).free
    runner = None
    out_tmp = out_path.with_name(out_path.name + ".part")
    wts_path = weights_output(out_path)
    wts_tmp = wts_path.with_name(wts_path.name + ".part")
    files = []
    rss = []
    try:
        if free < need:
            raise AssemblyError(f"not enough disk space in {work.parent}: the work files need about "
                                f"{need / 2**30:.1f} GiB, {free / 2**30:.1f} GiB free")
        # a worker keeps the heap of its largest task (about per_task); tiles get a fresh pool
        largest = max(p.shape[0] * p.shape[1] for p in panels)
        per_task = PREPARE_WORKER_MB + PREPARE_BYTES_PER_PIXEL * largest / 2**20
        prep_workers = min(workers, n, max(1, int(opt.memory_mb // per_task)))
        runner = _Pool(prep_workers, cancelled)
        # 1. prepare
        progress(0.0, f"preparing {n} panels")
        prepared = {}
        jobs = [(i, p.path, p.weight_path, str(work), opt.blend, opt.feather_px, opt.max_stars)
                for i, p in enumerate(panels)]
        for r in runner.run(prepare_panel, jobs):
            if r["error"]:
                raise AssemblyError(f"{panels[r['index']].name}: {r['error']}")
            prepared[r["index"]] = r
            rss.append(r["rss_mb"])
            progress(0.25 * len(prepared) / n, f"prepared {len(prepared)} of {n} panels")
        times["prepare_s"] = time.perf_counter() - t0
        runner.close()
        runner = None
        # 2. plate-solve panels without a WCS
        t1 = time.perf_counter()
        for k, p in enumerate(missing):
            if cancelled():
                raise Cancelled
            progress(0.25 + 0.15 * k / len(missing), f"plate solving {p.name}")
            img = np.load(work / f"img_{panels.index(p):04d}.npy")
            solve_panel(p, img, [q for q in panels if q.solution is not None], solver, opt.solve_timeout_s, cancelled)
            del img
        times["solve_s"] = time.perf_counter() - t1
        # 3. frame and pixel mappings
        t1 = time.perf_counter()
        progress(0.4, "planning the output frame")
        frame = plan_frame(panels, opt)
        out_wcs = frame.wcs()
        lattices, bboxes, map_err = [], [], []
        for i, p in enumerate(panels):
            bbox = outline_bbox(frame.outlines[i], frame.shape)
            lat, err = build_lattice(out_wcs, p.wcs(), bbox, p.shape, opt.map_step, opt.map_tolerance_px)
            if err > opt.map_tolerance_px:
                raise AssemblyError(f"{p.name}: the pixel mapping cannot be interpolated within "
                                    f"{opt.map_tolerance_px} px (error {err:.3g} px at a {lat.step} px node spacing)")
            lattices.append(lat)
            bboxes.append(bbox)
            map_err.append(err)
        times["mapping_s"] = time.perf_counter() - t1
        if on_frame is not None:
            on_frame(frame_info(panels, frame))
        # 4. background matching
        t1 = time.perf_counter()
        progress(0.43, "matching backgrounds")
        a, b, pair_recs, bg_notes = match_backgrounds(panels, prepared, frame, opt.background)
        notes += bg_notes
        pw = np.ones(n)
        if opt.panel_weighting == "noise":
            pw = 1.0 / np.maximum(a * np.array([prepared[i]["noise"] for i in range(n)]), 1e-12) ** 2
            pw /= pw.max()
        times["background_s"] = time.perf_counter() - t1
        # 5. tiles
        t1 = time.perf_counter()
        h, w = frame.shape
        cards = _output_cards(panels, frame, opt)
        out_f = _FitsOut(out_tmp, frame.shape, cards)
        files.append(out_f)
        wcards = {"IMAGETYP": "Weight Map", "SWCREATE": "mosaic assembly",
                  "WMAPDEF": ("sum of panel weights", "0: not covered")}
        wcards.update(frame.header)
        wts_f = _FitsOut(wts_tmp, frame.shape, wcards)
        files.append(wts_f)
        ts = int(opt.tile_size)
        jobs = []
        for r0 in range(0, h, ts):
            for c0 in range(0, w, ts):
                r1, c1 = min(h, r0 + ts), min(w, c0 + ts)
                items = [(i, str(work / f"img_{i:04d}.npy"), str(work / f"wt_{i:04d}.npy"), panels[i].shape,
                          lattices[i], bboxes[i], float(a[i]), float(b[i]), float(pw[i]))
                         for i in range(n) if bboxes[i][0] < c1 and c0 < bboxes[i][2] and bboxes[i][1] < r1
                         and r0 < bboxes[i][3]]
                jobs.append((r0, r1, c0, c1, items, opt.blend, opt.interpolation))
        done = 0
        runner = _Pool(min(workers, len(jobs)), cancelled)
        for r0, c0, img, wsum, mem in runner.run(render_tile, jobs):
            out_f.write(r0, c0, img)
            wts_f.write(r0, c0, wsum)
            rss.append(mem)
            done += 1
            progress(0.45 + 0.53 * done / len(jobs), f"tile {done} of {len(jobs)}")
        out_f.close()
        wts_f.close()
        times["tiles_s"] = time.perf_counter() - t1
        runner.close()
        runner = None
        out_tmp.replace(out_path)
        wts_tmp.replace(wts_path)
        progress(0.99, "reading the result")
        disp, factor = display_image(out_path, display_max_pixels)
        if factor > 1:
            notes.append(f"shown binned {factor}x{factor}")
        times["total_s"] = time.perf_counter() - t0
        rec = _record(panels, prepared, frame, opt, a, b, pw, pair_recs, lattices, map_err, notes, times,
                      out_path, wts_path, len(jobs), {"prepare": prep_workers, "tiles": min(workers, len(jobs))},
                      rss, factor)
        out_path.with_suffix(".json").write_text(json.dumps(rec, indent=2, default=_json_default))
        progress(1.0, "done")
        return rec, disp
    finally:
        for f in files:
            f.close()
        if runner is not None:
            runner.close()
        for tmp in (out_tmp, wts_tmp):
            tmp.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)


def frame_info(panels, frame):
    """Data of the `assembly.panels` event: outlines in standard coordinates (degrees, xi east,
    eta north) about the output's tangent point, and the output frame's own outline."""
    w = frame.wcs()
    h, wd = frame.shape
    corners = np.array([[-0.5, -0.5], [wd - 0.5, -0.5], [wd - 0.5, h - 0.5], [-0.5, h - 0.5]])
    ra, dec = w.wcs_pix2world(corners[:, 0], corners[:, 1], 0)
    fx, fy = standard_coords(ra, dec, frame.ra, frame.dec)
    items = []
    for p, outline in zip(panels, frame.outlines):
        ra, dec = w.wcs_pix2world(outline[:, 0], outline[:, 1], 0)
        xi, eta = standard_coords(ra, dec, frame.ra, frame.dec)
        items.append({"path": p.path, "wcs_source": p.wcs_source, "xi": xi.tolist(), "eta": eta.tolist()})
    return {"panels": items, "outline": {"xi": fx.tolist(), "eta": fy.tolist()}, "shape": frame.shape,
            "wcs": dict(frame.header), "centre": (frame.ra, frame.dec)}


def _output_cards(panels, frame, opt):
    cards = {}
    for k in COPIED_KEYS:
        vals = {str(p.header.get(k)) for p in panels}
        if k in panels[0].header and len(vals) == 1:
            cards[k] = panels[0].header[k]
    cards.update(frame.header)
    cards.update({"IMAGETYP": "Light Frame", "MOSAIC": (True, "assembled from panels by mosaic"),
                  "NPANELS": (len(panels), "panels assembled"), "BGMATCH": opt.background, "BLEND": opt.blend,
                  "FEATHER": (float(opt.feather_px), "[px] feather width"), "INTERP": opt.interpolation,
                  "DATE": (_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"), "UTC creation"),
                  "SWCREATE": "mosaic assembly"})
    for i, p in enumerate(panels[:999], 1):
        cards[f"PANEL{i:03d}"] = p.name[:68]
    return cards


def _record(panels, prepared, frame, opt, a, b, pw, pairs, lattices, map_err, notes, times, out_path, wts_path,
            ntiles, workers, rss, factor):
    rss = [r for r in rss if r is not None]
    main = _peak_rss_mb()
    return {
        "id": uuid.uuid4().hex[:12], "created": time.time(), "path": str(out_path), "weights_file": str(wts_path),
        "options": dataclasses.asdict(opt), "npanels": len(panels),
        "output": {"shape": list(frame.shape), "ra": frame.ra, "dec": frame.dec, "scale_arcsec": frame.scale_arcsec,
                   "rotation_deg": frame.rotation_deg, "wcs": frame.header, "tiles": ntiles,
                   "display_binning": factor},
        "panels": [{"path": p.path, "shape": list(p.shape), "wcs_source": p.wcs_source, "wcs": p.wcs_header,
                    "solve_s": round(p.solve_s, 2), "ra": p.solution.ra, "dec": p.solution.dec,
                    "scale_arcsec": p.solution.scale_arcsec, "rotation_deg": p.solution.rotation_deg,
                    "flipped": p.solution.flipped, "weight_map": p.weight_path, "background": prepared[i]["bg"],
                    "noise": prepared[i]["noise"], "valid_fraction": prepared[i]["valid_fraction"],
                    "stars": int(len(prepared[i]["stars_xy"])), "scale": float(a[i]), "offset": float(b[i]),
                    "panel_weight": float(pw[i]), "map_step": lattices[i].step, "map_error_px": map_err[i]}
                   for i, p in enumerate(panels)],
        "pairs": pairs, "notes": notes, "seconds": round(times.get("total_s", 0.0), 2),
        "times": {k: round(v, 3) for k, v in times.items()}, "workers": workers,
        "peak_rss_mb": {"main": main, "worker_max": max(rss) if rss and any(workers.values()) else None},
    }


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o).__name__)


# --- running it for the GUI -------------------------------------------------------------------------------
class AssemblyRunner:
    """Runs one assembly at a time from a thread (tiles in worker processes).

    Events: `assembly.state` (state "running"/"done"/"failed"/"cancelled", message, record, image),
    `assembly.progress` (fraction, message) and `assembly.panels` (the output frame and the panel
    outlines, once every panel has a WCS; see `frame_info`).
    """

    def __init__(self, bus, solver=None):
        self.bus, self.solver = bus, solver
        self._thread = None
        self._cancel = None
        self.last = None            # (record, display image) of the last finished mosaic

    @property
    def busy(self):
        return self._thread is not None

    def start(self, paths, out_path, options: AssemblyOptions | None = None):
        """Check the options and headers now (AssemblyError at once), then assemble in the background."""
        if self._thread is not None:
            raise RuntimeError("an assembly is already running")
        opt = (options or AssemblyOptions()).validate()
        panels = load_panels(paths, opt.use_weight_maps)
        self._cancel = threading.Event()
        self.bus.emit("assembly.state", state="running", message=f"assembling {len(panels)} panels",
                      record=None, image=None)
        self._thread = threading.Thread(target=self._run, args=(list(paths), Path(out_path), opt, self._cancel),
                                        name="mosaic-assembly", daemon=True)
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
            rec, image = assemble(paths, out, opt, self.solver,
                                  progress=lambda f, m: self.bus.emit("assembly.progress", fraction=f, message=m),
                                  cancelled=cancel.is_set,
                                  on_frame=lambda info: self.bus.emit("assembly.panels", **info))
            state = "done"
            h, w = rec["output"]["shape"]
            msg = f"assembled {rec['npanels']} panels into {w} x {h} px in {rec['seconds']:.1f} s -> {out.name}"
            self.last = (rec, image)
        except Cancelled:
            state, msg = "cancelled", "assembly cancelled"
        except AssemblyError as e:
            msg = f"assembly failed: {e}"
        except Exception as e:   # noqa: BLE001 - reported on the bus
            msg = f"assembly failed: {type(e).__name__}: {e}"
        finally:
            self._cancel = None
            self._thread = None
            self.bus.log(msg, {"done": "info", "cancelled": "warning"}.get(state, "error"))
            self.bus.emit("assembly.state", state=state, message=msg, record=rec, image=image)
