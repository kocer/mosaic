"""Plate solving: WCS geometry conventions (always) and real solves of a synthetic frame rendered
from catalogue stars of the installed astrometry.net index files (skipped if not installed)."""
import functools
import math
import shutil
import subprocess

import numpy as np
import pytest

from mosaic.core import astro
from mosaic.core.solver import AstrometryNet, SolveError, solution_from_header


def tan_header(ra, dec, scale_arcsec, pa_up_deg, w, h, flipped=False):
    """TAN WCS whose image +y axis points at position angle pa_up (east of north)."""
    s = scale_arcsec / 3600
    t = math.radians(pa_up_deg)
    east_n_y = (math.sin(t), math.cos(t))                         # +y direction (east, north)
    sign = 1 if flipped else -1
    east_n_x = (sign * math.cos(t), -sign * math.sin(t))          # +x: PA(+y) - 90 unless mirrored
    return {"NAXIS": 2, "NAXIS1": w, "NAXIS2": h, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRVAL1": ra, "CRVAL2": dec, "CRPIX1": (w + 1) / 2, "CRPIX2": (h + 1) / 2,
            "CD1_1": east_n_x[0] * s, "CD1_2": east_n_y[0] * s, "CD2_1": east_n_x[1] * s, "CD2_2": east_n_y[1] * s}


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("pa", [0.0, 30.0, 135.0, 271.5])
def test_solution_geometry(pa, flipped):
    hdr = tan_header(83.95, -5.25, 1.32, pa, 1528, 1024, flipped)
    sol = solution_from_header(hdr, (1024, 1528))
    assert abs(((sol.rotation_deg - pa) + 180) % 360 - 180) < 1e-3
    assert sol.flipped is flipped
    assert sol.scale_arcsec == pytest.approx(1.32, rel=1e-4)
    assert astro.separation_deg(sol.ra, sol.dec, 83.95, -5.25) < 1e-6
    assert sol.width_deg == pytest.approx(1528 * 1.32 / 3600, rel=1e-3)
    x, y = sol.sky_to_pixel(*sol.pixel_to_sky(100.0, 900.0))
    assert (x, y) == pytest.approx((100.0, 900.0), abs=1e-6)


solver = AstrometryNet()
needs_solver = pytest.mark.skipif(not solver.available() or not shutil.which("query-starkd"),
                                  reason=solver.why_unavailable() or "query-starkd missing")


@functools.lru_cache(maxsize=4)
def catalogue_stars(ra, dec, radius):
    """[(ra, dec, tier)]: tier 2 for stars in the sparsest index (5206, the brightest ones), 1 for
    5205, 0 for 5204-only stars. The LITE indexes carry no magnitudes, but each level keeps the
    brightest stars of its cells, so the tier orders brightness well enough for a realistic frame."""
    tiers = {}
    for level, tier in (("5204", 0), ("5205", 1), ("5206", 2)):
        for ra_s, dec_s in _query(ra, dec, radius, level):
            tiers[(ra_s, dec_s)] = max(tier, tiers.get((ra_s, dec_s), 0))
    return sorted((r, d, t) for (r, d), t in tiers.items())


def _query(ra, dec, radius, level):
    out = set()
    for f in sorted(solver.index_dir.glob(f"index-{level}-*.fits")):
        r = subprocess.run(["query-starkd", "-r", str(ra), "-d", str(dec), "-R", str(radius), str(f)],
                           capture_output=True, text=True, timeout=30)
        for line in r.stdout.splitlines():
            parts = line.replace(",", " ").split()
            if len(parts) == 2:
                try:
                    out.add((round(float(parts[0]), 5), round(float(parts[1]), 5)))
                except ValueError:
                    pass
    return sorted(out)


def render(hdr, w, h, stars, fwhm=3.0, seed=3):
    from astropy.wcs import WCS
    rng = np.random.default_rng(seed)
    stars = np.array(stars)
    xy = WCS(hdr).all_world2pix(stars[:, :2], 0)
    img = np.full((h, w), 1000.0) + rng.normal(0, 10, (h, w))
    sig = fwhm / 2.3548
    r = int(4 * sig) + 1
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    flux = 10 ** (3.3 + 0.7 * stars[:, 2] + rng.uniform(0, 0.6, len(xy)))   # brighter tiers brighter
    n = 0
    for (x, y), f in zip(xy, flux):
        ix, iy = int(round(x)), int(round(y))
        if r <= ix < w - r and r <= iy < h - r:
            psf = np.exp(-((xx - (x - ix)) ** 2 + (yy - (y - iy)) ** 2) / (2 * sig * sig))
            img[iy - r:iy + r + 1, ix - r:ix + r + 1] += f * psf / psf.sum()
            n += 1
    return np.clip(img, 0, 65532).astype(np.uint16), n


@needs_solver
@pytest.mark.parametrize("hints", ["position+scale", "scale", "blind"])
def test_solve_synthetic_m42_field(hints):
    w, h, scale, pa = 1528, 1024, 1.32, 30.0
    ra0, dec0 = 83.95, -5.25
    stars = catalogue_stars(ra0, dec0, 0.6)
    assert len(stars) > 30, "index files do not cover M42?"
    hdr = tan_header(ra0, dec0, scale, pa, w, h)
    img, n_in = render(hdr, w, h, stars)
    kw = {}
    if hints in ("position+scale", "scale"):
        kw["scale_arcsec"] = scale
    if hints == "position+scale":
        kw.update(ra=ra0 + 0.4, dec=dec0 - 0.3, radius_deg=2)
    sol = solver.solve(img, timeout_s=90, **kw)
    print(f"{hints}: {n_in} stars rendered; {sol.describe()}")
    assert astro.separation_deg(sol.ra, sol.dec, ra0, dec0) * 3600 < 2.0
    assert sol.scale_arcsec == pytest.approx(scale, rel=0.003)
    assert abs(((sol.rotation_deg - pa) + 180) % 360 - 180) < 0.1
    assert sol.flipped is False


@needs_solver
def test_noise_does_not_solve():
    rng = np.random.default_rng(0)
    img = (1000 + rng.normal(0, 10, (512, 768))).astype(np.uint16)
    with pytest.raises(SolveError):
        solver.solve(img, scale_arcsec=1.32, timeout_s=10)
