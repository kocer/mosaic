"""Star-based registration of deep-sky frames to a reference frame, and warping onto it.

Pipeline (`Registrar.register`):

1. Stars: candidates from `qhy178.analysis.find_stars` (background and noise from
   `analysis.background`), refined to sub-pixel positions by an iterated Gaussian-windowed
   centroid on a background-subtracted stamp (vectorised over all stars). For a well-sampled
   star (FWHM >= ~2 px) the window times the profile is a smooth symmetric function, so the
   fixed point is the star's centre; the synthetic tests measure the error.
2. Descriptors: every triangle of the `n_triangle` brightest stars, described by its side ratios
   (b/c, a/c) with a <= b <= c. These do not change under translation, rotation (any angle),
   scale or mirroring. The vertices are labelled by the side opposite them, so a matched
   triangle gives three star correspondences; the sign of its area tells its orientation.
3. Matching: triangles of the frame are looked up in a k-d tree of the reference's triangles;
   only pairs with the same orientation are kept (the frame's x is negated first when the
   caller says it is mirrored). Each matched triangle is a hypothesis.
4. RANSAC: a similarity transform from each sampled hypothesis is scored by how many of the
   frame's stars land within `match_tol` px of a reference star.
5. Refinement: least squares on all stars matched by the best hypothesis (nearest neighbour
   within a tolerance that shrinks to 3x the residual RMS), similarity or affine.

A frame mirrored relative to the reference without `mirror=True` cannot be matched (triangle
orientations disagree); the failure reason then says whether it does match when mirrored.

`warp` resamples a float32 image onto the reference grid with OpenCV (`cv2.warpAffine`) and
returns a coverage mask: pixels the frame does not cover must not count as zeros.
OpenCV quantises the source position of each output pixel to 1/32 px (INTER_BITS = 5), so the
resampling itself may be off by up to 1/64 px; the transform is not affected.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional

import cv2
import numpy as np
from scipy.spatial import cKDTree

from qhy178 import analysis

INTERPOLATIONS = {"lanczos4": cv2.INTER_LANCZOS4, "cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR}
MODELS = ("similarity", "affine")
HFR_PER_SIGMA = math.sqrt(2.0 * math.log(2.0))     # half-flux radius of a 2-D Gaussian / sigma


class RegistrationError(ValueError):
    pass


# --- stars --------------------------------------------------------------------------------------------
@dataclass
class StarList:
    """Stars of one frame, brightest (by flux) first."""
    xy: np.ndarray                  # (n, 2) float64 image coordinates (x right, y down; pixel centres integer)
    flux: np.ndarray                # (n,) background-subtracted flux within the stamp's inscribed circle
    hfr: np.ndarray                 # (n,) half-flux radius, px
    bg: float                       # frame background (analysis.background)
    noise: float                    # frame background noise
    shape: tuple                    # (height, width) of the frame

    def __len__(self):
        return len(self.xy)

    @property
    def median_hfr(self):
        return float(np.median(self.hfr)) if len(self.hfr) else float("nan")


def detect_stars(img, max_stars=150, k=5.0, half=10, saturation=None, sat_img=None,
                 bg=None, noise=None, min_roundness=0.3) -> StarList:
    """Stars of `img` (2-D) for registration: `analysis.find_stars` candidates (not saturated,
    when `saturation` is given: compared on `sat_img`, default img), refined by a windowed
    centroid on (2 half + 1)^2 stamps. Dropped: centroids more than half/2 px from the peak,
    flux not positive, and elongated detections (minor / major second moment of the positive
    flux below `min_roundness`: satellite and plane trails, which would otherwise yield rows of
    bright "stars" that match nothing)."""
    img = np.asarray(img)
    if img.ndim != 2:
        raise RegistrationError("not a 2-D image")
    if bg is None or noise is None:
        bg, noise = analysis.background(img)
    cands = analysis.find_stars(img, bg, noise, k=k, border=half + 1, saturation=saturation,
                                sat_img=sat_img, max_stars=max_stars)
    empty = StarList(np.zeros((0, 2)), np.zeros(0), np.zeros(0), float(bg), float(noise), img.shape)
    if len(cands) == 0:
        return empty
    xs, ys = cands[:, 0].astype(np.int64), cands[:, 1].astype(np.int64)
    d = np.arange(-half, half + 1)
    stamps = img[ys[:, None, None] + d[None, :, None], xs[:, None, None] + d[None, None, :]].astype(np.float64)
    ring = np.concatenate([stamps[:, :2].reshape(len(xs), -1), stamps[:, -2:].reshape(len(xs), -1),
                           stamps[:, 2:-2, :2].reshape(len(xs), -1), stamps[:, 2:-2, -2:].reshape(len(xs), -1)], axis=1)
    f = stamps - np.median(ring, axis=1)[:, None, None]
    gx, gy = np.meshgrid(d.astype(np.float64), d.astype(np.float64))
    aperture = (gx ** 2 + gy ** 2) <= (half - 1) ** 2
    cx, cy = _windowed_centroid(f, gx, gy, aperture)
    r = np.hypot(gx[None] - cx[:, None, None], gy[None] - cy[:, None, None])
    inside = r <= half - 1
    fp = np.where(inside, f, 0.0)
    flux = fp.sum(axis=(1, 2))
    pos = np.where(inside, np.clip(f, 0, None), 0.0)
    tot = np.maximum(pos.sum(axis=(1, 2)), 1e-12)
    hfr = (pos * r).sum(axis=(1, 2)) / tot
    roundness = _roundness(pos, gx[None] - cx[:, None, None], gy[None] - cy[:, None, None], tot)
    ok = (np.isfinite(cx) & np.isfinite(cy) & (np.hypot(cx, cy) <= half / 2) & (flux > 0)
          & (roundness >= min_roundness))
    order = np.argsort(-flux[ok], kind="stable")
    xy = np.stack([xs[ok] + cx[ok], ys[ok] + cy[ok]], axis=1)[order]
    return StarList(xy, flux[ok][order], hfr[ok][order], float(bg), float(noise), img.shape)


def _roundness(pos, dx, dy, tot):
    """Minor / major eigenvalue of the second moments of `pos` (n, s, s) about (dx, dy) = 0."""
    mxx = (pos * dx * dx).sum(axis=(1, 2)) / tot
    myy = (pos * dy * dy).sum(axis=(1, 2)) / tot
    mxy = (pos * dx * dy).sum(axis=(1, 2)) / tot
    root = np.sqrt(0.25 * (mxx - myy) ** 2 + mxy ** 2)
    hi, lo = 0.5 * (mxx + myy) + root, 0.5 * (mxx + myy) - root
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(hi > 0, lo / hi, 0.0)


def _windowed_centroid(f, gx, gy, aperture, iterations=12):
    """Iterated Gaussian-windowed centroid (as SExtractor's XWIN) of background-subtracted stamps
    f (n, s, s); the window sigma comes from a first HFR estimate (sigma = HFR / 1.1774)."""
    pos = np.where(aperture[None], np.clip(f, 0, None), 0.0)
    tot = pos.sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        cx = (pos * gx).sum(axis=(1, 2)) / tot
        cy = (pos * gy).sum(axis=(1, 2)) / tot
        r0 = np.hypot(gx[None] - cx[:, None, None], gy[None] - cy[:, None, None])
        hfr0 = (pos * r0).sum(axis=(1, 2)) / tot
    sw = np.clip(np.nan_to_num(hfr0, nan=1.5) / HFR_PER_SIGMA, 0.7, gx.shape[0] / 4)
    for _ in range(iterations):
        dx = gx[None] - cx[:, None, None]
        dy = gy[None] - cy[:, None, None]
        w = np.exp(-(dx * dx + dy * dy) / (2 * sw[:, None, None] ** 2)) * f
        sw_ = w.sum(axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            ddx = 2.0 * (w * dx).sum(axis=(1, 2)) / sw_
            ddy = 2.0 * (w * dy).sum(axis=(1, 2)) / sw_
        ddx = np.clip(ddx, -1.0, 1.0)            # damp the first steps of a far start
        ddy = np.clip(ddy, -1.0, 1.0)
        cx, cy = cx + ddx, cy + ddy
        if np.nanmax(np.abs(np.concatenate([ddx, ddy])), initial=0.0) < 1e-5:
            break
    return cx, cy


# --- transforms ---------------------------------------------------------------------------------------
def apply(matrix, xy):
    """Map (n, 2) points by a 2x3 affine matrix."""
    return xy @ matrix[:, :2].T + matrix[:, 2]


def fit_similarity(src, dst):
    """Least-squares dst ~ s R src + t (4 parameters, no reflection). Returns a 2x3 matrix."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    s, d = src - ms, dst - md
    den = (s * s).sum()
    if den <= 0:
        raise RegistrationError("degenerate point set")
    a = ((s[:, 0] * d[:, 0]) + (s[:, 1] * d[:, 1])).sum() / den
    b = ((s[:, 0] * d[:, 1]) - (s[:, 1] * d[:, 0])).sum() / den
    r = np.array([[a, -b], [b, a]])
    return np.hstack([r, (md - r @ ms)[:, None]])


def fit_affine(src, dst):
    """Least-squares affine dst ~ A src + t (6 parameters). Returns a 2x3 matrix."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if len(src) < 3:
        raise RegistrationError("an affine fit needs 3 or more stars")
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    a = np.hstack([src - ms, np.ones((len(src), 1))])
    sol, *_ = np.linalg.lstsq(a, dst - md, rcond=None)
    m = sol[:2].T
    return np.hstack([m, (md + sol[2] - m @ ms)[:, None]])


FLIP = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def compose(a, b):
    """a after b (2x3 matrices)."""
    a3 = np.vstack([a, [0, 0, 1]])
    b3 = np.vstack([b, [0, 0, 1]])
    return (a3 @ b3)[:2]


def describe(matrix):
    """(dx, dy, rotation_deg, scale, mirrored) of a 2x3 matrix. For a mirrored matrix (negative
    determinant) rotation and scale are those of matrix @ diag(-1, 1), i.e. after flipping x."""
    m = matrix[:, :2]
    mirrored = bool(np.linalg.det(m) < 0)
    if mirrored:
        m = m @ np.diag([-1.0, 1.0])
    rot = math.degrees(math.atan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1]))
    scale = math.sqrt(abs(np.linalg.det(m)))
    return float(matrix[0, 2]), float(matrix[1, 2]), rot, scale, mirrored


# --- triangles ------------------------------------------------------------------------------------------
@dataclass
class _Triangles:
    verts: np.ndarray           # (t, 3) star indices: opposite the shortest, middle, longest side
    inv: np.ndarray             # (t, 2) (b/c, a/c)
    orient: np.ndarray          # (t,) sign of the signed area of (v0, v1, v2)


def triangles(xy, n, max_ratio=12.0, min_side=8.0, tie=0.01) -> _Triangles:
    """All triangles of the first `n` points. Dropped: thin ones (longest side > max_ratio x the
    shortest), small ones (shortest side < min_side px: centroid errors dominate) and ones whose
    side lengths are within `tie` (relative) of each other (vertex labels would be ambiguous)."""
    m = min(n, len(xy))
    if m < 3:
        return _Triangles(np.zeros((0, 3), np.int64), np.zeros((0, 2)), np.zeros(0))
    idx = np.array(list(combinations(range(m), 3)), np.int64)
    p = xy[idx]                                                    # (t, 3, 2)
    sides = np.stack([np.linalg.norm(p[:, 1] - p[:, 2], axis=1),  # opposite vertex 0
                      np.linalg.norm(p[:, 0] - p[:, 2], axis=1),  # opposite vertex 1
                      np.linalg.norm(p[:, 0] - p[:, 1], axis=1)], axis=1)
    order = np.argsort(sides, axis=1)
    s = np.take_along_axis(sides, order, 1)
    a, b, c = s[:, 0], s[:, 1], s[:, 2]
    keep = (a >= min_side) & (c <= max_ratio * a) & (b - a > tie * c) & (c - b > tie * c)
    verts = np.take_along_axis(idx, order, 1)[keep]
    q = xy[verts]
    area = ((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) -
            (q[:, 1, 1] - q[:, 0, 1]) * (q[:, 2, 0] - q[:, 0, 0]))
    return _Triangles(verts, np.stack([b[keep] / c[keep], a[keep] / c[keep]], axis=1), np.sign(area))


# --- registration ---------------------------------------------------------------------------------------
@dataclass
class RegistrationOptions:
    model: str = "similarity"           # or "affine" (refined as affine after a similarity RANSAC)
    mirror: bool = False                # the frame is mirrored relative to the reference
    n_triangle: int = 25                # brightest stars used for triangles
    min_stars: int = 8                  # fewer detected stars in either frame: refused
    min_matches: int = 6                # fewer matched stars: refused
    min_match_fraction: float = 0.2     # ... or fewer than this fraction of the smaller star list
    match_tol: float = 3.0              # px: a star counts as matched within this distance (RANSAC)
    inv_tol: float = 0.006              # tolerance in triangle invariant space
    scale_range: tuple = (0.9, 1.1)     # accepted scale (frame -> reference)
    max_rms: Optional[float] = 1.0      # px: larger residual RMS is refused (None: no limit)
    hypotheses: int = 400               # RANSAC hypotheses (matched triangles) tried at most
    seed: int = 0

    def validate(self):
        if self.model not in MODELS:
            raise RegistrationError(f"model must be one of {', '.join(MODELS)}")
        if self.min_stars < 3 or self.min_matches < 3:
            raise RegistrationError("min_stars and min_matches must be >= 3")
        return self


@dataclass
class Registration:
    ok: bool
    reason: str = ""                    # why not (ok False)
    matrix: Optional[np.ndarray] = None   # 2x3, frame pixel coordinates -> reference pixel coordinates
    dx: float = 0.0
    dy: float = 0.0
    rotation_deg: float = 0.0
    scale: float = 1.0
    mirrored: bool = False
    rms_px: float = float("nan")
    matched: int = 0
    stars: int = 0                      # stars detected in the frame
    ref_stars: int = 0
    pairs: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int64))   # (frame star, ref star)
    model: str = "similarity"

    def to_dict(self):
        out = {k: getattr(self, k) for k in ("ok", "reason", "dx", "dy", "rotation_deg", "scale", "mirrored",
                                             "rms_px", "matched", "stars", "ref_stars", "model")}
        out["matrix"] = None if self.matrix is None else self.matrix.tolist()
        return out

    def summary(self):
        if not self.ok:
            return self.reason
        return (f"dx {self.dx:+.2f} dy {self.dy:+.2f} rot {self.rotation_deg:+.3f} deg scale {self.scale:.5f}"
                f"{' mirrored' if self.mirrored else ''}, {self.matched} stars, rms {self.rms_px:.3f} px")


class Registrar:
    """Registers star lists against one reference star list (its triangles are built once)."""

    def __init__(self, ref: StarList, options: RegistrationOptions | None = None):
        self.ref = ref
        self.opt = (options or RegistrationOptions()).validate()
        self.ref_tree = cKDTree(ref.xy) if len(ref) else None
        self.ref_tri = triangles(ref.xy, self.opt.n_triangle)
        self.tri_tree = cKDTree(self.ref_tri.inv) if len(self.ref_tri.inv) else None

    def register(self, stars: StarList) -> Registration:
        opt = self.opt
        base = dict(stars=len(stars), ref_stars=len(self.ref), model=opt.model)
        if len(self.ref) < opt.min_stars:
            return Registration(False, f"too few stars in the reference ({len(self.ref)}, need {opt.min_stars})",
                                **base)
        if len(stars) < opt.min_stars:
            return Registration(False, f"too few stars ({len(stars)}, need {opt.min_stars})", **base)
        res = self._solve(stars, opt.mirror)
        if res.ok:
            return res
        if self._solve(stars, not opt.mirror).ok:     # refused, but would it match the other way round?
            res.reason = ("the frame is mirrored relative to the reference (register it with mirror set); "
                          if not opt.mirror else "the frame is not mirrored relative to the reference (clear "
                          "mirror); ") + res.reason
        return res

    def _solve(self, stars: StarList, mirror) -> Registration:
        opt = self.opt
        base = dict(stars=len(stars), ref_stars=len(self.ref), model=opt.model)
        pre = FLIP if mirror else np.array([[1.0, 0, 0], [0, 1.0, 0]])
        xy = apply(pre, stars.xy)
        tri = triangles(xy, opt.n_triangle)
        if self.tri_tree is None or len(tri.inv) == 0:
            return Registration(False, "no matching triangles (stars too close together or too few)", **base)
        hits = self.tri_tree.query_ball_point(tri.inv, opt.inv_tol)
        a_idx = np.repeat(np.arange(len(hits)), [len(h) for h in hits])
        b_idx = np.fromiter((j for h in hits for j in h), np.int64, len(a_idx))
        same = tri.orient[a_idx] == self.ref_tri.orient[b_idx]
        a_idx, b_idx = a_idx[same], b_idx[same]
        if len(a_idx) == 0:
            return Registration(False, "no matching triangles between the frame and the reference", **base)
        rng = np.random.default_rng(opt.seed)
        if len(a_idx) > opt.hypotheses:
            pick = rng.choice(len(a_idx), opt.hypotheses, replace=False)
            a_idx, b_idx = a_idx[pick], b_idx[pick]
        best, best_n = None, 0
        lo, hi = opt.scale_range
        for ta, tb in zip(a_idx, b_idx):
            src, dst = xy[tri.verts[ta]], self.ref.xy[self.ref_tri.verts[tb]]
            m = fit_similarity(src, dst)
            sc = math.sqrt(abs(np.linalg.det(m[:, :2])))
            if not lo <= sc <= hi:
                continue
            d, _ = self.ref_tree.query(apply(m, xy), distance_upper_bound=opt.match_tol)
            n = int(np.count_nonzero(np.isfinite(d)))
            if n > best_n:
                best, best_n = m, n
        need = max(opt.min_matches, int(math.ceil(opt.min_match_fraction * min(len(xy), len(self.ref)))))
        if best is None or best_n < need:
            return Registration(False, f"no consistent transform (best: {best_n} stars agree, need {need})", **base)
        return self._refine(best, xy, pre, stars, base)

    def _refine(self, m, xy, pre, stars, base):
        opt = self.opt
        tol = opt.match_tol
        pairs = np.zeros((0, 2), np.int64)
        rms = float("nan")
        for it in range(6):
            d, j = self.ref_tree.query(apply(m, xy), distance_upper_bound=tol)
            ok = np.isfinite(d)
            i_idx, j_idx = np.nonzero(ok)[0], j[ok]
            uniq, counts = np.unique(j_idx, return_counts=True)       # one frame star per reference star
            single = np.isin(j_idx, uniq[counts == 1])
            i_idx, j_idx = i_idx[single], j_idx[single]
            if len(i_idx) < opt.min_matches:
                return Registration(False, f"too few matched stars after refinement ({len(i_idx)}, need "
                                           f"{opt.min_matches})", **base)
            fit = fit_affine if opt.model == "affine" else fit_similarity
            m_new = fit(xy[i_idx], self.ref.xy[j_idx])
            r = np.linalg.norm(apply(m_new, xy[i_idx]) - self.ref.xy[j_idx], axis=1)
            rms_new = float(np.sqrt(np.mean(r * r)))
            keep = r <= max(3.0 * rms_new, 0.05)
            if not keep.all() and keep.sum() >= opt.min_matches:   # drop outliers, fit again
                i_idx, j_idx = i_idx[keep], j_idx[keep]
                m_new = fit(xy[i_idx], self.ref.xy[j_idx])
                r = np.linalg.norm(apply(m_new, xy[i_idx]) - self.ref.xy[j_idx], axis=1)
                rms_new = float(np.sqrt(np.mean(r * r)))
            converged = it > 0 and np.array_equal(np.stack([i_idx, j_idx], 1), pairs)
            m, rms, pairs = m_new, rms_new, np.stack([i_idx, j_idx], 1)
            tol = min(opt.match_tol, max(3.0 * rms, 0.5))
            if converged:
                break
        full = compose(m, pre)
        dx, dy, rot, sc, mir = describe(full)
        if opt.max_rms is not None and rms > opt.max_rms:
            return Registration(False, f"residual RMS {rms:.2f} px above {opt.max_rms:g} px", matrix=full,
                                dx=dx, dy=dy, rotation_deg=rot, scale=sc, mirrored=mir, rms_px=rms,
                                matched=len(pairs), pairs=pairs, **base)
        return Registration(True, "", full, dx, dy, rot, sc, mir, rms, len(pairs), pairs=pairs, **base)


def register(stars: StarList, ref: StarList, options: RegistrationOptions | None = None) -> Registration:
    """One-off registration of `stars` against `ref` (use a Registrar for many frames)."""
    return Registrar(ref, options).register(stars)


def identity(stars: StarList) -> Registration:
    """The registration of the reference frame to itself."""
    n = len(stars)
    return Registration(True, "", np.array([[1.0, 0, 0], [0, 1.0, 0]]), rms_px=0.0, matched=n, stars=n,
                        ref_stars=n, pairs=np.stack([np.arange(n), np.arange(n)], 1))


# --- warping ----------------------------------------------------------------------------------------------
def warp(image, matrix, shape, interpolation="lanczos4"):
    """Resample `image` (frame coordinates) onto the reference grid of `shape` (h, w) with the
    2x3 frame -> reference `matrix`. Returns (float32 image, coverage bool mask). An output
    pixel is covered when its source position rounds to a pixel of the frame; outside the
    source the data are interpolated from replicated edge pixels (never zeros) and the mask
    is False there."""
    if interpolation not in INTERPOLATIONS:
        raise RegistrationError(f"interpolation must be one of {', '.join(INTERPOLATIONS)}")
    src = np.ascontiguousarray(image, np.float32)
    h, w = shape
    m = np.asarray(matrix, np.float64)
    out = cv2.warpAffine(src, m, (w, h), flags=INTERPOLATIONS[interpolation], borderMode=cv2.BORDER_REPLICATE)
    cov = cv2.warpAffine(np.ones(src.shape, np.uint8), m, (w, h), flags=cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out, cov.astype(bool)


def flux_scale(stars: StarList, ref: StarList, reg: Registration, min_pairs=3):
    """Photometric scale of the frame relative to the reference: median of ref flux / frame flux
    over the matched stars (None when fewer than `min_pairs` usable pairs)."""
    if not reg.ok or len(reg.pairs) < min_pairs:
        return None
    a, b = stars.flux[reg.pairs[:, 0]], ref.flux[reg.pairs[:, 1]]
    good = (a > 0) & (b > 0)
    if good.sum() < min_pairs:
        return None
    return float(np.median(b[good] / a[good]))
