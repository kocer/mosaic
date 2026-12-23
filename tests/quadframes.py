"""Synthetic star frames with a known TAN WCS, for the plate-solver tests and benchmarks.

Stars come from the astrometry.net 5203-5206 index files (read directly, full precision), or
from 5204-5206 through skysim.StarCatalogue (query-starkd, whose text output is rounded to 6
digits). Their brightness follows the index level (skysim's tiers: a star of the sparse 5206
level is brighter than one found only in 5204; 5203-only stars are the faintest tier, -1) plus
a random jitter of 0.6 dex, NOT the rank density the built-in solver's catalogue uses, so the
frames do not echo the solver's own brightness order. 5203 is included because a real sky has
those stars too: without them a small field misses some of the stars both solvers' indexes
are built from.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import numpy as np

from mosaic.core import quadindex as qi
from mosaic.core import skysim
from mosaic.core.solver import default_index_dir

LEVELS = (("5203", -1), ("5204", 0), ("5205", 1), ("5206", 2))


@functools.lru_cache(maxsize=64)
def _file_stars(path):
    xyz, _ = qi.read_index_stars(path)
    return xyz


@functools.lru_cache(maxsize=64)
def _footprint(path):
    return qi.file_footprint(path)


def index_stars(ra, dec, radius, index_dir=None):
    """(ra, dec, tier) of the 5203-5206 stars within radius deg of (ra, dec), full precision."""
    d = default_index_dir() if index_dir is None else index_dir
    centre = qi.radec_to_xyz(ra, dec)
    cos_r = math.cos(math.radians(radius))
    tiers = {}
    for level, tier in LEVELS:
        for p in sorted(d.glob(f"index-{level}-*.fits")):
            c, r = _footprint(str(p))
            if math.degrees(math.acos(float(np.clip(c @ centre, -1, 1)))) > r + radius:
                continue
            xyz = _file_stars(str(p))
            sel = xyz[xyz @ centre >= cos_r]
            for key in map(tuple, np.round(sel, 12)):
                tiers[key] = max(tier, tiers.get(key, -1))
    if not tiers:
        return np.zeros(0), np.zeros(0), np.zeros(0, int)
    xyz = np.array(list(tiers.keys()))
    r, dd = qi.xyz_to_radec(xyz)
    return r, dd, np.array(list(tiers.values()))


@functools.lru_cache(maxsize=1)
def _skysim_catalogue():
    return skysim.StarCatalogue()


def skysim_stars(ra, dec, radius, catalogue=None):
    """(ra, dec, tier) through skysim.StarCatalogue (query-starkd: rounded positions)."""
    cat = catalogue or _skysim_catalogue()
    r, d, t, _ = cat.stars_near(ra, dec, radius)
    return r, d, t.astype(int)


@dataclass
class Frame:
    image: np.ndarray
    header: dict
    ra: float
    dec: float
    scale: float
    rotation: float
    flipped: bool
    n_stars: int
    info: dict = field(default_factory=dict)


def render(stars, ra, dec, scale, rotation, w=1528, h=1024, flipped=False, fwhm=3.0, noise=10.0,
           missing=0.0, fakes=0.0, hot_pixels=0, saturate=0, seed=1, sky=1000.0):
    """A uint16 frame of `stars` ((ra, dec, tier) arrays) through a TAN WCS centred on (ra, dec)
    at `scale` "/px whose +y axis points at PA `rotation`. missing: fraction of stars left out;
    fakes: extra random stars as a fraction of the rendered ones (same brightness spread);
    hot_pixels: single hot pixels; saturate: this many of the brightest stars are made to
    saturate."""
    rng = np.random.default_rng(seed)
    hdr = skysim.tan_header(ra, dec, scale, rotation, w, h, flipped)
    s_ra, s_dec, tier = stars
    x, y, ok = skysim.project(hdr, s_ra, s_dec)
    keep = ok & (x > -5) & (x < w + 5) & (y > -5) & (y < h + 5)
    x, y, tier = x[keep], y[keep], tier[keep]
    flux = 10 ** (3.3 + 0.7 * tier + rng.uniform(0, 0.6, len(x)))
    drop = rng.random(len(x)) < missing
    x, y, flux = x[~drop], y[~drop], flux[~drop]
    n_real = len(x)
    n_fake = int(round(fakes * n_real))
    if n_fake:
        x = np.concatenate([x, rng.uniform(0, w, n_fake)])
        y = np.concatenate([y, rng.uniform(0, h, n_fake)])
        flux = np.concatenate([flux, rng.choice(flux, n_fake) if len(flux) else np.full(n_fake, 1e4)])
    if saturate and len(flux):
        flux[np.argsort(-flux)[:saturate]] *= 30
    img = np.full((h, w), sky) + rng.normal(0, noise, (h, w))
    _add_stars(img, x, y, flux, fwhm)
    for _ in range(hot_pixels):
        img[rng.integers(0, h), rng.integers(0, w)] = rng.uniform(5000, 65535)
    frame = np.clip(img, 0, 65535).astype(np.uint16)
    return Frame(frame, hdr, ra, dec, scale, rotation, flipped, n_real,
                 {"fakes": n_fake, "missing": int(drop.sum())})


def random_star_frame(n=120, w=1528, h=1024, seed=0, fwhm=3.0, noise=10.0):
    """A frame of n stars at random positions (no sky behind them)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 1000.0) + rng.normal(0, noise, (h, w))
    xy = rng.uniform([10, 10], [w - 10, h - 10], (n, 2))
    _add_stars(img, xy[:, 0], xy[:, 1], 10 ** rng.uniform(3.3, 5.0, n), fwhm)
    return np.clip(img, 0, 65535).astype(np.uint16)


def _add_stars(img, x, y, flux, fwhm):
    h, w = img.shape
    sig = fwhm / 2.3548
    r = int(4 * sig) + 1
    off = np.arange(-r, r + 1)
    for xi, yi, f in zip(x, y, flux):
        ix, iy = int(round(xi)), int(round(yi))
        if not (-r <= ix < w + r and -r <= iy < h + r):
            continue
        gx = np.exp(-(off - (xi - ix)) ** 2 / (2 * sig * sig))
        gy = np.exp(-(off - (yi - iy)) ** 2 / (2 * sig * sig))
        psf = np.outer(gy, gx)
        psf *= f / psf.sum()
        x0, y0 = ix - r, iy - r
        sx, sy = max(0, -x0), max(0, -y0)
        ex, ey = min(2 * r + 1, w - x0), min(2 * r + 1, h - y0)
        if ex > sx and ey > sy:
            img[y0 + sy:y0 + ey, x0 + sx:x0 + ex] += psf[sy:ey, sx:ex]


def field_radius(scale, w, h):
    return 0.5 * math.hypot(w, h) * scale / 3600 + 0.05


def errors(sol, frame):
    """(centre error arcsec, relative scale error, rotation error deg) of a solution."""
    from mosaic.core import astro
    c = astro.separation_deg(sol.ra, sol.dec, frame.ra, frame.dec) * 3600
    s = sol.scale_arcsec / frame.scale - 1
    r = ((sol.rotation_deg - frame.rotation) + 180) % 360 - 180
    return c, s, r
