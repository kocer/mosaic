"""A camera simulator that sees the real sky where a simulated mount really points.

`SkySimTransport` is a `qhy178.sim.SimTransport` (same vendor requests, framing, timing, noise,
gain, ROI window and host-side binning) whose star field is rendered from catalogue stars: the
stars of the installed astrometry.net 5204-5206 index files, read with `query-starkd`, projected
through a TAN WCS centred on the TRUE pointing of a `mount.SimLX200Port` (which differs from the
position the mount reports by its pointing-model error, per-slew noise and tracking drift).

The LITE index files carry no magnitudes. Each index level keeps the brightest stars of its
cells, so a star in the sparse 5206 level is brighter than one only found in 5204; brightness
is drawn from three tiers by level (the scheme of tests/test_solver.py). This gives frames that
astrometry.net solves like real ones; it is not a photometric model of the sky.

Coordinates: the mount speaks JNow, catalogues are J2000; the true pointing is precessed to
J2000 before projecting (astro.jnow_to_j2000).
"""
from __future__ import annotations

import datetime as _dt
import math
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qhy178.protocol import IMG_H, IMG_W, PIXEL_UM
from qhy178.sim import SimTransport

from . import astro

# (index level, brightness tier): the sparser the level, the brighter its stars
LEVELS = (("5204", 0), ("5205", 1), ("5206", 2))
TILE_DEG = 1.0


def tan_header(ra, dec, scale_arcsec, pa_up_deg, w, h, flipped=False):
    """TAN WCS (FITS keywords) of a w x h image centred on (ra, dec) J2000 whose +y axis
    (increasing row index) points at position angle pa_up_deg, east of north; +x is 90 deg
    clockwise from +y on the sky unless the image is mirrored (the solver.Solution convention)."""
    s = scale_arcsec / 3600
    t = math.radians(pa_up_deg)
    east_n_y = (math.sin(t), math.cos(t))                         # +y direction (east, north)
    sign = 1 if flipped else -1
    east_n_x = (sign * math.cos(t), -sign * math.sin(t))
    return {"NAXIS": 2, "NAXIS1": w, "NAXIS2": h, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRVAL1": ra, "CRVAL2": dec, "CRPIX1": (w + 1) / 2, "CRPIX2": (h + 1) / 2,
            "CD1_1": east_n_x[0] * s, "CD1_2": east_n_y[0] * s, "CD2_1": east_n_x[1] * s, "CD2_2": east_n_y[1] * s}


def project(header, ra, dec):
    """Vectorised gnomonic projection of J2000 (ra, dec) arrays (deg) through a CD-matrix TAN
    header -> 0-based pixel (x, y) and a mask of points on the visible hemisphere. Matches
    astropy's all_world2pix for headers without distortion terms (checked in the tests)."""
    ra0, dec0 = math.radians(header["CRVAL1"]), math.radians(header["CRVAL2"])
    r, d = np.radians(ra), np.radians(dec)
    cd, sd, cdr = np.cos(d), np.sin(d), np.cos(r - ra0)
    cosc = math.sin(dec0) * sd + math.cos(dec0) * cd * cdr
    ok = cosc > 1e-6
    cosc = np.where(ok, cosc, 1.0)
    xi = np.degrees(cd * np.sin(r - ra0) / cosc)                                     # east
    eta = np.degrees((math.cos(dec0) * sd - math.sin(dec0) * cd * cdr) / cosc)     # north
    m = np.array([[header["CD1_1"], header["CD1_2"]], [header["CD2_1"], header["CD2_2"]]])
    inv = np.linalg.inv(m)
    x = inv[0, 0] * xi + inv[0, 1] * eta + header["CRPIX1"] - 1
    y = inv[1, 0] * xi + inv[1, 1] * eta + header["CRPIX2"] - 1
    return x, y, ok


@dataclass(frozen=True)
class Optics:
    """What the simulated camera sits behind."""
    focal_length_mm: float = 400.0
    rotation_deg: float = 0.0        # PA of the image +y axis (rows), east of north
    mirrored: bool = False           # e.g. behind a diagonal
    pixel_um: float = PIXEL_UM

    @property
    def scale_arcsec(self):
        return 206.264806 * self.pixel_um / self.focal_length_mm


@dataclass(frozen=True)
class SkyPlanet:
    """A limb-darkened disc at a fixed J2000 position (for planetary recording and guiding)."""
    ra: float
    dec: float
    radius_px: float = 30.0
    e_per_s: float = 2.0e5           # per pixel at the disc's centre


class StarCatalogue:
    """Stars of the 5204-5206 index files by sky tile (1 deg bands of declination, each cut into
    ~1 deg wide RA cells), queried with query-starkd and kept in memory. A tile is queried once
    per instance: every index file of every level at once, on a thread pool (the files are
    HEALPix pieces and query-starkd reads one at a time)."""

    def __init__(self, index_dir=None, query_starkd=None, workers=16):
        from .solver import default_index_dir
        self.index_dir = Path(index_dir or default_index_dir())
        self.query_starkd = query_starkd or shutil.which("query-starkd")
        self._files = {lvl: sorted(self.index_dir.glob(f"index-{lvl}-*.fits")) for lvl, _ in LEVELS}
        self._tiles = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mosaic-starkd")
        self.queries = 0               # tiles fetched (for tests and measurements)
        self.query_s = 0.0

    def why_unavailable(self):
        if not self.query_starkd:
            return "query-starkd not found (Debian: apt install astrometry.net)"
        missing = [lvl for lvl, _ in LEVELS if not self._files[lvl]]
        if missing:
            return f"no index-{'/'.join(missing)}-*.fits in {self.index_dir}"
        return ""

    def available(self):
        return not self.why_unavailable()

    # --- tiles -------------------------------------------------------------------------------
    @staticmethod
    def _n_ra(band):
        mid = -90.0 + (band + 0.5) * TILE_DEG
        return max(1, math.ceil(360.0 * math.cos(math.radians(mid)) / TILE_DEG))

    @classmethod
    def tile_bounds(cls, band, k):
        n = cls._n_ra(band)
        d0 = -90.0 + band * TILE_DEG
        return k * 360.0 / n, (k + 1) * 360.0 / n, d0, d0 + TILE_DEG

    @classmethod
    def tile_of(cls, ra, dec):
        nb = int(round(180.0 / TILE_DEG))
        b = min(nb - 1, max(0, int(math.floor((dec + 90.0) / TILE_DEG))))
        n = cls._n_ra(b)
        return b, min(n - 1, int(math.floor((ra % 360.0) / (360.0 / n))))

    @classmethod
    def tiles_near(cls, ra, dec, radius):
        """Tiles that may hold stars within `radius` deg of (ra, dec)."""
        nb = int(round(180.0 / TILE_DEG))
        b0 = max(0, int(math.floor((dec - radius + 90.0) / TILE_DEG)))
        b1 = min(nb - 1, int(math.floor((dec + radius + 90.0) / TILE_DEG)))
        out = []
        for b in range(b0, b1 + 1):
            n = cls._n_ra(b)
            d0 = -90.0 + b * TILE_DEG
            far = max(abs(d0), abs(d0 + TILE_DEG), abs(dec))
            c = math.cos(math.radians(min(far + radius, 90.0)))
            half = radius / c if c > 1e-9 else 360.0
            if dec + radius >= 90.0 or dec - radius <= -90.0 or half >= 180.0:
                out.extend((b, k) for k in range(n))
                continue
            w = 360.0 / n
            k0 = int(math.floor((ra - half) / w))
            k1 = int(math.floor((ra + half) / w))
            out.extend(sorted({(b, k % n) for k in range(k0, k1 + 1)}))
        return out

    def tile(self, band, k):
        """(ra, dec, tier, jitter) arrays of the stars inside one tile (cached)."""
        key = (band, k)
        with self._lock:
            hit = self._tiles.get(key)
        if hit is not None:
            return hit
        t0 = time.monotonic()
        ra0, ra1, d0, d1 = self.tile_bounds(band, k)
        rc, dc = (ra0 + ra1) / 2, (d0 + d1) / 2
        corners = [(r, d) for r in (ra0, rc, ra1) for d in (d0, d1)] + [(ra0, dc), (ra1, dc)]
        radius = max(astro.separation_deg(rc, dc, r, d) for r, d in corners) + 0.01
        jobs = [(tier, self._pool.submit(self._query, f, rc, dc, radius))
                for lvl, tier in LEVELS for f in self._files[lvl]]
        tiers = {}
        for tier, fut in jobs:
            for star in fut.result():
                if tiers.get(star, -1) < tier:
                    tiers[star] = tier
        stars = sorted(tiers.items())
        a = np.array([s for s, _ in stars], float).reshape(-1, 2)
        t = np.array([t for _, t in stars], np.int8)
        ra, dec = a[:, 0] % 360.0, a[:, 1]
        inside = (dec >= d0) & ((dec < d1) | (d1 >= 90.0)) & (ra >= ra0) & (ra < ra1)
        rng = np.random.default_rng(band * 100003 + k)                # brightness jitter: fixed per tile
        jitter = rng.uniform(0.0, 0.6, len(ra))
        result = (ra[inside], dec[inside], t[inside], jitter[inside])
        with self._lock:
            self._tiles[key] = result
            self.queries += 1
            self.query_s += time.monotonic() - t0
        return result

    def _query(self, path, ra, dec, radius):
        r = subprocess.run([self.query_starkd, "-r", f"{ra:.6f}", "-d", f"{dec:.6f}", "-R", f"{radius:.4f}",
                            str(path)], capture_output=True, text=True, timeout=60)
        out = []
        for line in r.stdout.splitlines():
            parts = line.replace(",", " ").split()
            if len(parts) == 2:
                try:
                    out.append((round(float(parts[0]), 5), round(float(parts[1]), 5)))
                except ValueError:
                    pass
        return out

    def stars_near(self, ra, dec, radius):
        """(ra, dec, tier, jitter) of every catalogue star of the tiles around (ra, dec); a
        superset of the stars within `radius` deg."""
        parts = [self.tile(b, k) for b, k in self.tiles_near(ra, dec, radius)]
        if not parts:
            return tuple(np.empty(0) for _ in range(4))
        return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))

    def close(self):
        self._pool.shutdown(wait=False, cancel_futures=True)


def tier_flux(tier, jitter, base=3.2, step=0.7):
    """Electrons per second of a star of a tier (0 faint .. 2 bright), jitter in dex."""
    return 10.0 ** (base + step * tier + jitter)


def _draw_planet(img, header, planet: SkyPlanet):
    x, y, ok = project(header, np.array([planet.ra]), np.array([planet.dec]))
    r = planet.radius_px
    if not ok[0]:
        return
    x0, x1 = max(0, int(x[0] - r) - 2), min(img.shape[1], int(x[0] + r) + 3)
    y0, y1 = max(0, int(y[0] - r) - 2), min(img.shape[0], int(y[0] + r) + 3)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - x[0], yy - y[0])
    mu = np.sqrt(np.clip(1.0 - (d / r) ** 2, 0.0, 1.0))
    edge = np.clip(r - d + 0.5, 0.0, 1.0)                    # antialiased limb
    img[y0:y1, x0:x1] += (planet.e_per_s * edge * (0.5 + 0.5 * mu)).astype(np.float32)


class SkySimTransport(SimTransport):
    """SimTransport rendering the catalogue sky at the true pointing of `mount_port` (a
    mount.SimLX200Port), through `optics`. The rendered field (full 3056x2048 image, electrons
    per second) is cached and redrawn only when the pointing (quantised to a tenth of a pixel),
    the optics or the focus (fwhm_px) changed; ROI and binning are left to the base class and
    the driver exactly as for SimTransport."""

    def __init__(self, mount_port, optics: Optics | None = None, catalogue: StarCatalogue | None = None,
                 flux_base=3.2, planets=(), **kw):
        super().__init__(**kw)
        self.mount_port = mount_port
        self.optics = optics or Optics()
        self.catalogue = catalogue or StarCatalogue()
        why = self.catalogue.why_unavailable()
        if why:
            raise RuntimeError(f"sky simulator: {why}")
        self.flux_base = flux_base
        self.planets = tuple(planets)
        self._sky_key = None
        self._sky = None
        self.renders = 0                # field redraws, and the time they took (catalogue included)
        self.render_s = 0.0
        self.last_render_s = 0.0

    def true_pointing(self, when: _dt.datetime | None = None):
        """J2000 (ra, dec) of the optical axis (the sensor centre) right now."""
        ra, dec = self.mount_port.true_radec()
        return astro.jnow_to_j2000(ra, dec, when or _dt.datetime.now(_dt.timezone.utc))

    def wcs_header(self, ra=None, dec=None):
        """TAN WCS of the full unbinned image for a pointing (default: the true one now)."""
        if ra is None or dec is None:
            ra, dec = self.true_pointing()
        o = self.optics
        return tan_header(ra, dec, o.scale_arcsec, o.rotation_deg, IMG_W, IMG_H, o.mirrored)

    def _field(self):
        ra, dec = self.true_pointing()
        o = self.optics
        q = 0.1 * o.scale_arcsec / 3600.0                  # a tenth of a pixel
        key = (round(self.fwhm_px, 3), round(ra * math.cos(math.radians(dec)) / q), round(dec / q), o,
               self.flux_base)
        if key == self._sky_key:
            return self._sky
        t0 = time.monotonic()
        img = self._render_sky(ra, dec)
        self._sky_key, self._sky = key, img
        self.last_render_s = time.monotonic() - t0
        self.renders += 1
        self.render_s += self.last_render_s
        return img

    def _render_sky(self, ra, dec):
        o = self.optics
        hdr = self.wcs_header(ra, dec)
        sigma = max(self.fwhm_px, 0.3) / 2.3548
        r = int(np.ceil(4 * sigma)) + 1
        radius = math.hypot(IMG_W, IMG_H) / 2 * o.scale_arcsec / 3600 + (r + 2) * o.scale_arcsec / 3600
        s_ra, s_dec, tier, jitter = self.catalogue.stars_near(ra, dec, radius)
        img = np.zeros((IMG_H, IMG_W), np.float32)
        for p in self.planets:
            _draw_planet(img, hdr, p)
        if len(s_ra) == 0:
            return img
        x, y, ok = project(hdr, s_ra, s_dec)
        keep = ok & (x > -r) & (x < IMG_W + r) & (y > -r) & (y < IMG_H + r)
        x, y = x[keep], y[keep]
        flux = tier_flux(tier[keep], jitter[keep], self.flux_base)
        ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
        off = np.arange(-r, r + 1)
        gx = np.exp(-(off[None, :] - (x - ix)[:, None]) ** 2 / (2 * sigma ** 2))
        gy = np.exp(-(off[None, :] - (y - iy)[:, None]) ** 2 / (2 * sigma ** 2))
        norm = flux / (gx.sum(1) * gy.sum(1))
        for i in range(len(x)):
            x0, x1, y0, y1 = ix[i] - r, ix[i] + r + 1, iy[i] - r, iy[i] + r + 1
            sx0, sy0 = max(0, -x0), max(0, -y0)
            ex, ey = min(x1, IMG_W) - x0, min(y1, IMG_H) - y0
            if ex <= sx0 or ey <= sy0:
                continue
            img[y0 + sy0:y0 + ey, x0 + sx0:x0 + ex] += \
                (np.outer(gy[i, sy0:ey], gx[i, sx0:ex]) * norm[i]).astype(np.float32)
        return img
