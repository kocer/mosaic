"""Built-in plate solver: geometric hashing of star quads against our own index.

`QuadSolver.solve()` has the interface of `solver.AstrometryNet.solve()` and returns the same
`solver.Solution`, so Pointing, the assembly and the GUI can use either (`solver.make_solver`).
The index (stars and quads) is built from the star positions of the astrometry.net index
files, see core/quadindex.py; build it with

    python -m mosaic.core.quadsolve build [--out DIR] [--region RA DEC RADIUS ...]

Method
------
Quads (4 stars) rather than triangles: a quad's code has 4 numbers, a triangle's 2, so a random
code lies within a tolerance t of a given one ~t^2 times less often (t ~ 0.005: ~10^4 times).
With 31 M index quads, that is what keeps a blind search over the whole sky to a few thousand
hypotheses; triangles would need far more verification or far fewer, larger index asterisms.

1. Stars: the image is block-averaged by `downsample`, a coarse background (block medians) is
   subtracted, and stars are found and centroided by `registration.detect_stars` (local maxima
   above 5 sigma, hot pixels and saturated stars rejected, Gaussian-windowed centroids,
   trails dropped). Positions are converted back to full-resolution pixels.
2. Image quads: for 4 pixel-size classes (95% of the short side down by factors sqrt 2), every
   pair (A, B) of the class's brightest stars whose distance is in the class's range, with C and
   D any two of the brightest 8 stars inside the circle on AB. A class uses STAR_EXCESS (3) times
   as many stars as the index has quad stars in such a field (at most 150): the image's
   brightness order is not the catalogue's, so going deeper than the index is what makes the
   index's quads show up among the image's. Each quad is coded (quadindex.quad_codes) twice: as
   seen and mirrored (x -> -x), so both image parities are tried.
3. Matching: image codes are looked up against the codes of the index bands whose quad sizes
   the scale range allows, in batches of increasing star depth (quads among the brightest 10
   stars first, then 20, 40, 80, 150), so that most solves end early. With a position hint only
   the quads of the sky tiles within the search radius are used (a k-d tree of them); blind, all
   quads of a band are streamed in chunks against a k-d tree of the image codes. The code
   tolerance shrinks with the quad's size in pixels (`code_tolerance`).
4. Hypothesis: the 4 star pairs give a similarity transform (scale, rotation, parity, shift)
   onto the tangent plane at the quad; its scale must be in the allowed range and its field
   centre within the hint radius.
5. Verification: the catalogue stars in the field are projected through the hypothesis and
   matched to image stars within a radius; the fit is refined on all matches (affine TAN,
   new tangent point), and the match radius shrinks to 3x the residual. Then the number k of
   matches beyond the 4 quad stars is compared with what chance gives: with M catalogue
   stars, n image stars, match radius r and image area A, a wrong hypothesis matches each
   image star with probability p0 = M pi r^2 / A, so k ~ Binomial(n, p0). The hypothesis is
   accepted if P(K >= k) < 10^-12 (and k >= MIN_EXTRA_MATCHES, and the refined transform is a
   similarity within 2% / 1 deg). Up to ~10^5 hypotheses are tested in a blind solve, so a
   false solution is expected less than once in 10^7 solves even with the refit's bias.
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import binom

from . import quadindex as qi
from .solver import SolveError, Solution, SolverUnavailable, default_index_dir, solution_from_header

BLIND_SCALE = (0.3, 12.0)            # arcsec/px without a scale hint (as AstrometryNet)
MIN_STARS = 6
MAX_STARS = 300                      # image stars detected (and used to verify)
QUAD_STARS = 150                     # at most this many of the brightest stars make image quads
STAR_EXCESS = 3.0                    # image stars per class: this times the index's quad star density
DEPTHS = (10, 20, 40, 80, 150)       # batches: quads whose faintest star is within the first N
INSIDE_STARS = 8                     # C, D: any two of the brightest INSIDE_STARS in the AB circle
SIZE_CLASSES = 4                     # image quad size classes (factors sqrt 2)
MAX_REFS = 300                       # catalogue stars per verification
LOG10_FALSE_ALARM = -12.0
GATE_LOG10 = -2.0                    # first match of a hypothesis: chance must not explain it at 1%
MIN_EXTRA_MATCHES = 5
MAX_ANISOTROPY = 0.02
MAX_SKEW_DEG = 1.0
STREAM_CHUNK = 1_000_000


# --- stars ---------------------------------------------------------------------------------------------
@dataclass
class Stars:
    xy: np.ndarray        # (n, 2) full-resolution pixels (x right, y down), brightest first
    flux: np.ndarray
    shape: tuple          # (h, w) of the full image
    sigma_px: float       # assumed centroid error, full-resolution pixels


def saturation_level(img):
    """Pixel value from which a pixel counts as saturated, or None (float data of unknown range)."""
    if img.dtype.kind in "ui":
        return 0.97 * np.iinfo(img.dtype).max
    return None


def _block(img, f, how):
    h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
    v = img[:h, :w].reshape(h // f, f, w // f, f)
    return v.max(axis=(1, 3)) if how == "max" else v.mean(axis=(1, 3), dtype=np.float64).astype(np.float32)


def _background_map(img, block=32):
    """Smooth background: medians of block x block cells, bilinearly enlarged."""
    import cv2
    h, w = img.shape
    nb_y, nb_x = max(1, h // block), max(1, w // block)
    cells = img[:nb_y * block, :nb_x * block].reshape(nb_y, block, nb_x, block)
    med = np.median(cells.transpose(0, 2, 1, 3).reshape(nb_y, nb_x, -1), axis=2).astype(np.float32)
    return cv2.resize(med, (w, h), interpolation=cv2.INTER_LINEAR)


def detect(image, downsample=2, max_stars=MAX_STARS) -> Stars:
    """Stars of a 2-D image, brightest first, in full-resolution pixel coordinates."""
    from .registration import detect_stars
    img = np.asarray(image)
    if img.ndim != 2:
        raise SolveError("not a 2-D image")
    f = max(1, int(downsample or 1))
    while f > 1 and min(img.shape) // f < 64:
        f //= 2
    sat = saturation_level(img)
    small = _block(img, f, "mean") if f > 1 else img.astype(np.float32)
    sat_img = _block(img, f, "max") if (f > 1 and sat is not None) else None
    resid = small - _background_map(small)
    sample = resid[::max(1, resid.shape[0] // 256), ::max(1, resid.shape[1] // 256)]
    noise = 1.4826 * float(np.median(np.abs(sample - np.median(sample)))) or 1.0
    st = detect_stars(resid, max_stars=max_stars, k=5.0, half=6, saturation=sat,
                      sat_img=sat_img if sat_img is not None else (img if sat is not None else None),
                      bg=0.0, noise=noise)
    xy = (st.xy + 0.5) * f - 0.5
    return Stars(xy, st.flux, img.shape, 0.3 * f)


# --- image quads ---------------------------------------------------------------------------------------
@dataclass
class ImageQuads:
    stars: np.ndarray       # (q, 4) image star numbers in code order (per parity)
    codes: np.ndarray       # (q, 4)
    mirrored: np.ndarray    # (q,) bool: code of the mirrored image
    size_px: np.ndarray     # (q,) |AB| in pixels
    depth: np.ndarray       # (q,) the faintest star's number (0 = brightest)


def size_classes(shape, n=SIZE_CLASSES):
    """[(p_lo, p_hi)] image quad sizes in pixels, the largest first."""
    top = 0.95 * min(shape)
    return [(top / math.sqrt(2) ** (k + 1), top / math.sqrt(2) ** k) for k in range(n)]


def _pairs_in_range(xy, lo, hi):
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    i, j = np.nonzero(np.triu((d >= lo) & (d < hi), 1))
    return i, j, d[i, j]


def _quads_of_class(xy, lo, hi, inside=INSIDE_STARS):
    """(stars (q, 4) as A, B, C, D, |AB|) of the quads of a size class among points xy."""
    i, j, d = _pairs_in_range(xy, lo, hi)
    if len(i) == 0:
        return np.zeros((0, 4), np.int64), np.zeros(0)
    mid = (xy[i] + xy[j]) / 2
    dist = np.linalg.norm(xy[None] - mid[:, None], axis=2)                  # (pairs, stars)
    n = len(xy)
    num = np.arange(n)
    ok = (dist < 0.5 * d[:, None] * 1.02) & (num[None] != i[:, None]) & (num[None] != j[:, None])
    key = np.where(ok, num[None], n)
    key.sort(axis=1)
    key = key[:, :inside] if key.shape[1] >= inside else np.pad(key, ((0, 0), (0, inside - key.shape[1])),
                                                                constant_values=n)
    ci, di = np.triu_indices(inside, 1)
    c, dd = key[:, ci], key[:, di]                                           # (pairs, combos)
    valid = (c < n) & (dd < n)
    pi, ki = np.nonzero(valid)
    quads = np.stack([i[pi], j[pi], c[pi, ki], dd[pi, ki]], axis=1)
    return quads, d[pi]


def class_star_count(shape, lo, max_stars=QUAD_STARS):
    """Image stars that quads of size class (lo, ..) are made of: STAR_EXCESS times the number of
    index quad stars (quadindex.STARS_PER_CELL per d_lo^2) the field holds, so that the index's
    locally brightest stars are among them even when the image orders brightness differently."""
    h, w = shape
    n = STAR_EXCESS * qi.STARS_PER_CELL * (w * h) / (lo * lo)
    return int(np.clip(math.ceil(n), 20, max_stars))


def image_quads(stars: Stars, max_stars=QUAD_STARS) -> ImageQuads:
    """Quads of every size class from the class's brightest stars, coded as seen and mirrored."""
    parts, sizes = [], []
    for lo, hi in size_classes(stars.shape):
        xy = stars.xy[:class_star_count(stars.shape, lo, max_stars)]
        q, d = _quads_of_class(xy, lo, hi)
        parts.append(q)
        sizes.append(d)
    quads = np.concatenate(parts) if parts else np.zeros((0, 4), np.int64)
    size = np.concatenate(sizes) if sizes else np.zeros(0)
    pts = stars.xy[quads]
    c0, o0 = qi.quad_codes(pts)
    c1, o1 = qi.quad_codes(pts * np.array([-1.0, 1.0]))
    return ImageQuads(np.concatenate([np.take_along_axis(quads, o0, 1), np.take_along_axis(quads, o1, 1)]),
                      np.concatenate([c0, c1]), np.concatenate([np.zeros(len(quads), bool), np.ones(len(quads), bool)]),
                      np.concatenate([size, size]), np.concatenate([quads.max(axis=1)] * 2))


def code_tolerance(size_px, sigma_px):
    """Code distance allowed for an image quad |AB| = size_px pixels. Measured on synthetic
    frames: true matches lie within ~1.5 sigma_px / size_px; this allows 0.001 + 2.5 sigma_px /
    size_px (catalogue errors, proper motions, optical distortion), 0.003 .. 0.010. Random
    matches grow with the 4th power of the tolerance, so it is kept tight."""
    return np.clip(0.001 + 2.5 * sigma_px / np.maximum(size_px, 1.0), 0.003, 0.010)


# --- matching ------------------------------------------------------------------------------------------
def _band_selection(index: qi.QuadIndex, band, hint, field_radius_deg):
    """Quad numbers of a band within the hint's tiles, or None for all of them (blind)."""
    if hint is None:
        return None
    _, _, tile_start = index.quads(band)
    ra, dec, radius = hint
    tiles = index.tiles.near(ra, dec, radius + field_radius_deg + band.d_hi / 60.0)
    spans = [np.arange(tile_start[t], tile_start[t + 1]) for t in tiles if tile_start[t + 1] > tile_start[t]]
    return np.concatenate(spans) if spans else np.zeros(0, np.int64)


def _match_tree(img_codes, cat_codes, tol_max):
    """(image row, catalogue row, distance) of codes within tol_max: a k-d tree on the smaller set."""
    if len(img_codes) == 0 or len(cat_codes) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    if len(cat_codes) < len(img_codes):
        tree, queries, swap = cKDTree(cat_codes), img_codes, True
    else:
        tree, queries, swap = cKDTree(img_codes), cat_codes, False
    d, j = tree.query(queries, k=4, distance_upper_bound=tol_max, workers=-1)
    qi_, ki = np.nonzero(np.isfinite(d))
    rows, cols, dist = qi_, j[qi_, ki], d[qi_, ki]
    return (cols, rows, dist) if not swap else (rows, cols, dist)


def match_band(index, band, sel, iq: ImageQuads, rows, tol, cancel_check):
    """Candidates (image quad row, catalogue quad number, distance) for image quad rows `rows`."""
    quads, codes, _ = index.quads(band)
    img_codes = iq.codes[rows]
    tol_max = float(tol[rows].max()) if len(rows) else 0.0
    out = []
    if sel is not None:
        if len(sel):
            ir, cr, d = _match_tree(img_codes, np.asarray(codes[sel], np.float64), tol_max)
            out.append((rows[ir], sel[cr], d))
    else:
        for start in range(0, len(codes), STREAM_CHUNK):
            cancel_check()
            chunk = np.asarray(codes[start:start + STREAM_CHUNK], np.float64)
            ir, cr, d = _match_tree(img_codes, chunk, tol_max)
            out.append((rows[ir], cr + start, d))
    if not out:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    r, c, d = (np.concatenate([o[i] for o in out]) for i in range(3))
    keep = d <= tol[r]
    return r[keep], c[keep], d[keep]


# --- WCS hypotheses ------------------------------------------------------------------------------------
@dataclass
class Wcs:
    """TAN WCS: (xi, eta) [deg] = cd @ (pixel - crpix); tangent point `centre` (unit vector)."""
    centre: np.ndarray
    cd: np.ndarray
    crpix: np.ndarray       # 0-based pixel of the tangent point

    def sky_to_pixel(self, xyz):
        xi, eta = qi.gnomonic(xyz, self.centre)
        p = np.linalg.solve(self.cd, np.stack([xi, eta]))
        return p.T + self.crpix

    @property
    def scale_arcsec(self):
        return math.sqrt(abs(np.linalg.det(self.cd))) * 3600.0

    def header(self, shape):
        ra, dec = qi.xyz_to_radec(self.centre)
        h, w = shape
        return {"NAXIS": 2, "NAXIS1": int(w), "NAXIS2": int(h), "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
                "CUNIT1": "deg", "CUNIT2": "deg", "EQUINOX": 2000.0, "RADESYS": "ICRS",
                "CRVAL1": float(ra), "CRVAL2": float(dec),
                "CRPIX1": float(self.crpix[0] + 1), "CRPIX2": float(self.crpix[1] + 1),
                "CD1_1": float(self.cd[0, 0]), "CD1_2": float(self.cd[0, 1]),
                "CD2_1": float(self.cd[1, 0]), "CD2_2": float(self.cd[1, 1])}


def _fit_similarity(px, sky, mirrored):
    """Complex least squares sky = a * z + b with z = x + iy (x negated if mirrored):
    returns the 2x2 linear part and the shift (both mapping pixels to sky plane degrees)."""
    z = (-px[:, 0] if mirrored else px[:, 0]) + 1j * px[:, 1]
    w = sky[:, 0] + 1j * sky[:, 1]
    zm, wm = z.mean(), w.mean()
    den = np.sum(np.abs(z - zm) ** 2)
    if den <= 0:
        return None
    a = np.sum(np.conj(z - zm) * (w - wm)) / den
    lin = np.array([[a.real, -a.imag], [a.imag, a.real]])
    if mirrored:
        lin = lin @ np.diag([-1.0, 1.0])
    shift = np.array([wm.real, wm.imag]) - lin @ np.array([px[:, 0].mean(), px[:, 1].mean()])
    return lin, shift


def _fit_affine(px, sky):
    a = np.hstack([px, np.ones((len(px), 1))])
    sol, *_ = np.linalg.lstsq(a, sky, rcond=None)
    return sol[:2].T, sol[2]


def refit(wcs: Wcs, px, xyz, affine=True):
    """Fit of the matched pairs (pixels px, unit vectors xyz), affine or (few pairs) a
    similarity of the same parity; the tangent point moves to the sky position of crpix and the
    fit is repeated about it."""
    mirrored = np.linalg.det(wcs.cd) < 0
    for _ in range(2):
        xi, eta = qi.gnomonic(xyz, wcs.centre)
        sky = np.stack([xi, eta], axis=1)
        rel = px - wcs.crpix
        if affine and len(px) >= 6:
            lin, shift = _fit_affine(rel, sky)
        else:
            fit = _fit_similarity(rel, sky, mirrored)
            if fit is None:
                return wcs
            lin, shift = fit
        wcs = Wcs(qi.gnomonic_inverse(np.array(shift[0]), np.array(shift[1]), wcs.centre), lin, wcs.crpix)
    return wcs


def hypothesis(px4, xyz4, mirrored, crpix):
    """WCS from a matched quad (4 pixels, 4 unit vectors), or None if degenerate. The similarity
    is fitted twice: about the quad's centre, then about the sky position of crpix that the first
    fit gives (near a pole, north at the quad and at the image centre can differ by many deg)."""
    tangent = xyz4.mean(axis=0)
    tangent /= np.linalg.norm(tangent)
    for _ in range(2):
        xi, eta = qi.gnomonic(xyz4, tangent)
        fit = _fit_similarity(px4 - crpix, np.stack([xi, eta], axis=1), mirrored)
        if fit is None:
            return None
        lin, shift = fit
        tangent = qi.gnomonic_inverse(np.array(shift[0]), np.array(shift[1]), tangent)
    return Wcs(tangent, lin, np.asarray(crpix, float))


def is_similarity(cd):
    """True if the linear part is a rotation (with or without mirror) times a scale, within
    MAX_ANISOTROPY and MAX_SKEW_DEG."""
    s = np.linalg.svd(cd, compute_uv=False)
    if s[1] <= 0 or s[0] / s[1] - 1 > MAX_ANISOTROPY:
        return False
    c0, c1 = cd[:, 0], cd[:, 1]
    cosang = abs(c0 @ c1) / (np.linalg.norm(c0) * np.linalg.norm(c1))
    return math.degrees(math.asin(min(1.0, cosang))) <= MAX_SKEW_DEG


# --- verification --------------------------------------------------------------------------------------
@dataclass
class Verdict:
    wcs: Wcs
    matches: int
    refs: int
    tested: int
    radius_px: float
    log10_p: float
    rms_px: float


class Verifier:
    """Tests WCS hypotheses against the image stars."""

    def __init__(self, stars: Stars, catalogue: qi.Catalogue):
        self.stars = stars
        self.xy = stars.xy
        self.tree = cKDTree(stars.xy)
        self.cat = catalogue
        h, w = stars.shape
        self.w, self.h = w, h
        self.area = float(w * h)
        self.diag = math.hypot(w, h)

    def _field(self, wcs: Wcs):
        """Unit vectors of the catalogue stars around a hypothesis (fetched once per verification;
        the margin covers the refits), brightest first."""
        radius = 0.5 * self.diag * wcs.scale_arcsec / 3600.0 * 1.1 + 1e-4
        _, xyz, _ = self.cat.cone(wcs.centre, radius)
        return xyz

    def _refs(self, wcs: Wcs, xyz_all):
        """The brightest MAX_REFS catalogue stars inside the image, and their pixels."""
        if len(xyz_all) == 0:
            return xyz_all, np.zeros((0, 2))
        p = wcs.sky_to_pixel(xyz_all)
        inside = (p[:, 0] >= 0) & (p[:, 0] <= self.w - 1) & (p[:, 1] >= 0) & (p[:, 1] <= self.h - 1)
        return xyz_all[inside][:MAX_REFS], p[inside][:MAX_REFS]

    def _match(self, p, radius):
        """Pairs (ref row, image star) within radius, each image star used once (closest ref)."""
        if len(p) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        d, j = self.tree.query(p, distance_upper_bound=radius)
        r = np.nonzero(np.isfinite(d))[0]
        j, d = j[r], d[r]
        order = np.argsort(d, kind="stable")
        _, first = np.unique(j[order], return_index=True)
        keep = order[first]
        return r[keep], j[keep], d[keep]

    def chance_log10(self, k, m, radius):
        """log10 of the probability that a wrong WCS matches k or more of the image stars (beyond
        the 4 quad stars) to m projected catalogue stars within `radius` pixels."""
        n = len(self.xy) - 4
        if k <= 0 or m <= 0 or n <= 0:
            return 0.0
        p0 = m * math.pi * radius ** 2 / self.area
        if p0 >= 1:
            return 0.0
        v = float(binom.logsf(k - 1, n, p0) / math.log(10))
        if math.isnan(v):
            return 0.0
        return max(v, -999.0)                    # -inf: the probability underflowed

    def verify(self, wcs: Wcs, quad_size_px) -> Verdict | None:
        """Refine and test a hypothesis; a Verdict if accepted, else None. The first match is a
        cheap gate: hypotheses whose matches chance explains at the GATE_LOG10 level stop there."""
        sigma = self.stars.sigma_px
        radius = float(np.clip(2.0 + 6.0 * sigma * self.diag / max(quad_size_px, 1.0), 3.0, 40.0))
        r_min = max(1.0, 3.0 * sigma)
        xyz_all = self._field(wcs)
        for it in range(4):
            xyz, p = self._refs(wcs, xyz_all)
            ri, ji, d = self._match(p, radius)
            k = len(ri) - 4
            if k < 3 or (it == 0 and self.chance_log10(k, len(p) - 4, radius) > GATE_LOG10):
                return None
            wcs = refit(wcs, self.xy[ji], xyz[ri], affine=len(ri) >= 12)
            res = np.linalg.norm(wcs.sky_to_pixel(xyz[ri]) - self.xy[ji], axis=1)
            rms = float(np.sqrt(np.mean(res ** 2)))
            radius = float(np.clip(3.0 * rms, r_min, radius))
        xyz, p = self._refs(wcs, xyz_all)
        ri, ji, d = self._match(p, radius)
        k = len(ri) - 4
        if k < MIN_EXTRA_MATCHES or not is_similarity(wcs.cd):
            return None
        log10_p = self.chance_log10(k, len(p) - 4, radius)
        if log10_p > LOG10_FALSE_ALARM:
            return None
        res = np.linalg.norm(p[ri] - self.xy[ji], axis=1)
        return Verdict(wcs, len(ri), len(p), len(self.xy), radius, log10_p, float(np.sqrt(np.mean(res ** 2))))


# --- the solver ----------------------------------------------------------------------------------------
class QuadSolver:
    """Plate solver on our own quad index (see the module docstring)."""

    name = "builtin"

    def __init__(self, quadindex_dir=None, astrometry_dir=None):
        self.quadindex_dir = Path(quadindex_dir or qi.default_quadindex_dir())
        self.index_dir = Path(astrometry_dir or default_index_dir())    # the star source (for rebuilds)
        self._index = None
        self._index_mtime = None
        self._lock = threading.Lock()

    def why_unavailable(self):
        if not qi.QuadIndex.exists(self.quadindex_dir):
            return (f"no built-in solver index in {self.quadindex_dir} "
                    f"(build it: python -m mosaic.core.quadsolve build)")
        return ""

    def available(self):
        return not self.why_unavailable()

    def index(self) -> qi.QuadIndex:
        """The opened index (reopened when it was rebuilt)."""
        meta = self.quadindex_dir / "meta.json"
        with self._lock:
            mtime = meta.stat().st_mtime if meta.exists() else None
            if self._index is None or mtime != self._index_mtime:
                self._index = qi.QuadIndex(self.quadindex_dir)
                self._index_mtime = mtime
            return self._index

    def solve(self, image, scale_arcsec=None, scale_tolerance=0.2, ra=None, dec=None, radius_deg=5.0,
              downsample=2, timeout_s=60.0, cancel: threading.Event | None = None) -> Solution:
        """Solve an image (2-D array, or a FITS path). Raises SolveError if it cannot be solved."""
        t0 = time.monotonic()
        if not self.available():
            raise SolverUnavailable(self.why_unavailable())
        deadline = t0 + float(timeout_s)

        def check():
            if cancel is not None and cancel.is_set():
                raise SolveError("cancelled")
            if time.monotonic() > deadline:
                raise SolveError(f"no solution within {timeout_s:.0f} s")

        img = _load(image)
        index = self.index()
        stars = detect(img, downsample)
        check()
        if len(stars.xy) < MIN_STARS:
            raise SolveError(f"no solution: only {len(stars.xy)} stars found")
        if scale_arcsec:
            scale = (scale_arcsec * (1 - scale_tolerance), scale_arcsec * (1 + scale_tolerance))
        else:
            scale = BLIND_SCALE
        hint = (float(ra) % 360.0, float(dec), float(radius_deg)) if ra is not None and dec is not None else None
        search = _Search(index, stars, scale, hint, check)
        try:
            verdict = search.run()
        except SolveError as e:                      # cancelled or out of time: say how far it got
            raise SolveError(f"{e} ({len(stars.xy)} stars, {search.tested} hypotheses tested)") from None
        if verdict is None:
            what = "with hints" if hint or scale_arcsec else "blind"
            raise SolveError(f"no solution ({what}; {len(stars.xy)} stars, {search.tested} hypotheses tested)")
        header = verdict.wcs.header(img.shape)
        header.update({"QS_NMAT": verdict.matches, "QS_NREF": verdict.refs, "QS_LOGP": round(verdict.log10_p, 1),
                       "QS_RMS": round(verdict.rms_px, 3), "QS_HYP": search.tested})
        sol = solution_from_header(header, img.shape)
        sol.elapsed_s = time.monotonic() - t0
        sol.solver = self.name
        return sol


def _load(image):
    if isinstance(image, (str, Path)):
        from .fitsio import read_fits
        img, _ = read_fits(image)
        return img
    return np.asarray(image)


class _Search:
    """One solve: batches of image quads by star depth, bands in order, candidates verified."""

    def __init__(self, index: qi.QuadIndex, stars: Stars, scale, hint, check):
        self.index, self.stars, self.scale, self.hint, self.check = index, stars, scale, hint, check
        self.verifier = Verifier(stars, index.catalogue)
        self.iq = image_quads(stars)
        self.tol = code_tolerance(self.iq.size_px, stars.sigma_px)
        h, w = stars.shape
        self.crpix = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
        self.field_radius_deg = 0.5 * math.hypot(w, h) * scale[1] / 3600.0
        self.tested = 0
        self._selection = {}

    def bands(self):
        """Index bands whose quads can match image quads at the allowed scales. With a narrow
        scale range, those whose size is nearest 40% of the short side come first; with a wide one
        (blind) the bands with the fewest quads do: false matches grow with the number of quads,
        so the cheap bands are searched before the dense small-quad ones."""
        h, w = self.stars.shape
        lo_px, hi_px = size_classes(self.stars.shape)[-1][0], size_classes(self.stars.shape)[0][1]
        s_lo, s_hi = self.scale
        out = [b for b in self.index.bands if b.d_hi * 60 > lo_px * s_lo and b.d_lo * 60 < hi_px * s_hi]
        if s_hi / s_lo > 2.0:
            counts = self.index.meta.get("quads", {})
            return sorted(out, key=lambda b: counts.get(str(b.index), 0))
        target = 0.4 * min(h, w) * math.sqrt(s_lo * s_hi) / 60.0
        return sorted(out, key=lambda b: abs(math.log(math.sqrt(b.d_lo * b.d_hi) / target)))

    def run(self) -> Verdict | None:
        bands = self.bands()
        prev = -1
        for depth in DEPTHS:
            rows_all = np.nonzero((self.iq.depth > prev) & (self.iq.depth < depth))[0]
            prev = depth - 1
            if len(rows_all) == 0:
                continue
            for band in bands:
                self.check()
                rows = self._rows_for_band(rows_all, band)
                if len(rows) == 0:
                    continue
                verdict = self._try_band(band, rows)
                if verdict is not None:
                    return verdict
            if prev >= len(self.stars.xy) - 1:
                break
        return None

    def _rows_for_band(self, rows, band):
        s_lo, s_hi = self.scale
        size = self.iq.size_px[rows]
        return rows[(size * s_hi >= band.d_lo * 60 * 0.98) & (size * s_lo <= band.d_hi * 60 * 1.02)]

    def _selection_for(self, band):
        if band.index not in self._selection:
            self._selection[band.index] = _band_selection(self.index, band, self.hint, self.field_radius_deg)
        return self._selection[band.index]

    def _try_band(self, band, rows):
        r, c, d = match_band(self.index, band, self._selection_for(band), self.iq, rows, self.tol, self.check)
        if len(r) == 0:
            return None
        quads, _, _ = self.index.quads(band)
        order = np.argsort(d, kind="stable")
        r, c = r[order], c[order]
        cat = np.asarray(quads[c], np.int64)
        for k in range(len(r)):
            if k % 16 == 0:
                self.check()
            verdict = self._try(self.iq.stars[r[k]], cat[k], bool(self.iq.mirrored[r[k]]), self.iq.size_px[r[k]])
            if verdict is not None:
                return verdict
        return None

    def _try(self, img4, cat4, mirrored, size_px):
        px = self.stars.xy[img4]
        xyz = self.index.catalogue.xyz(cat4)
        ab_deg = math.degrees(math.acos(float(np.clip(xyz[0] @ xyz[1], -1, 1))))
        scale = ab_deg * 3600.0 / max(size_px, 1e-9)
        if not (self.scale[0] <= scale <= self.scale[1]):
            return None
        wcs = hypothesis(px, xyz, mirrored, self.crpix)
        if wcs is None:
            return None
        if self.hint is not None:
            ra, dec = qi.xyz_to_radec(wcs.centre)
            if _separation(float(ra), float(dec), self.hint[0], self.hint[1]) > self.hint[2]:
                return None
        self.tested += 1
        return self.verifier.verify(wcs, size_px)


def _separation(ra1, dec1, ra2, dec2):
    a, b = qi.radec_to_xyz(ra1, dec1), qi.radec_to_xyz(ra2, dec2)
    return math.degrees(math.acos(float(np.clip(a @ b, -1, 1))))


# --- command line --------------------------------------------------------------------------------------
def _parse(argv):
    ap = argparse.ArgumentParser(prog="python -m mosaic.core.quadsolve",
                                 description="Built-in plate solver: build its index, show it, solve images.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="(re)build the quad index from the astrometry.net star tables")
    b.add_argument("--out", default=None, help=f"index directory (default {qi.default_quadindex_dir()})")
    b.add_argument("--astrometry", default=None, help=f"astrometry.net index files, read only (default {default_index_dir()})")
    b.add_argument("--region", nargs=3, type=float, action="append", metavar=("RA", "DEC", "RADIUS"),
                   help="build only this cone (deg); repeatable; default: the whole sky")
    b.add_argument("--bands", default=",".join(str(i) for i in qi.DEFAULT_BANDS),
                   help="quad bands (0 = 4-5.7', ..., 10 = 128-181')")
    b.add_argument("--max-density", type=float, default=qi.DEFAULT_MAX_DENSITY, help="catalogue stars per deg^2")
    b.add_argument("--workers", type=int, default=None)
    i = sub.add_parser("info", help="describe an index")
    i.add_argument("--out", default=None)
    s = sub.add_parser("solve", help="solve a FITS image")
    s.add_argument("fits")
    s.add_argument("--out", default=None, help="index directory")
    s.add_argument("--scale", type=float, default=None, help="arcsec/px")
    s.add_argument("--ra", type=float, default=None)
    s.add_argument("--dec", type=float, default=None)
    s.add_argument("--radius", type=float, default=5.0)
    s.add_argument("--downsample", type=int, default=2)
    s.add_argument("--timeout", type=float, default=60.0)
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse(sys.argv[1:] if argv is None else argv)
    out = Path(args.out) if args.out else qi.default_quadindex_dir()
    if args.cmd == "build":
        bands = tuple(int(x) for x in args.bands.split(",") if x.strip())
        rep = qi.build_index(out, args.astrometry or default_index_dir(), bands=bands, regions=args.region,
                             max_density=args.max_density, workers=args.workers)
        print(f"{rep.directory}: {rep.stars} stars, {sum(rep.quads.values())} quads, "
              f"{rep.bytes / 1e6:.0f} MB, {rep.seconds:.0f} s")
        return 0
    if args.cmd == "info":
        import json
        print(json.dumps(qi.QuadIndex(out).meta, indent=1))
        return 0
    sol = QuadSolver(out).solve(args.fits, scale_arcsec=args.scale, ra=args.ra, dec=args.dec,
                                radius_deg=args.radius, downsample=args.downsample, timeout_s=args.timeout)
    print(sol.describe())
    return 0


if __name__ == "__main__":
    sys.exit(main())
