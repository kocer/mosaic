"""Sky simulator: the simulated mount's pointing model, the TAN projection and tiling (always),
and frames rendered from the index catalogue at the true pointing (needs the index files)."""
import datetime as dt
import math
import random
import time

import numpy as np
import pytest

from mosaic.core import astro
from mosaic.core.mount import LX200, SimLX200Port
from mosaic.core.skysim import Optics, SkySimTransport, StarCatalogue, project, tan_header
from mosaic.core.solver import AstrometryNet, solution_from_header

M42 = (83.8221, -5.3911)


def now():
    return dt.datetime.now(dt.timezone.utc)


def goto(lx, ra, dec):
    lx.goto(ra, dec)
    while lx.slewing():
        time.sleep(0.005)


def test_sim_mount_pointing_model():
    port = SimLX200Port(slew_deg_s=1000, pointing_error_deg=(0.5, -0.3), slew_noise_arcsec=5, seed=2)
    lx = LX200(port)
    lx.ensure_high_precision()
    goto(lx, 83.0, -5.0)
    ra, dec = lx.radec()
    tra, tdec = port.true_radec()
    assert astro.separation_deg(ra, dec, 83.0, -5.0) < 8 / 3600            # reports the target
    assert abs(((tra - ra + 180) % 360 - 180) - 0.5) < 30 / 3600          # but really is off by the model
    assert abs(tdec - dec + 0.3) < 30 / 3600
    lx.sync(tra, tdec)                                                     # sync to the truth
    assert astro.separation_deg(*lx.radec(), *port.true_radec()) < 8 / 3600   # 1 s of RA = 15"
    goto(lx, 84.0, -5.5)                                                   # the model is corrected now
    assert astro.separation_deg(*lx.radec(), *port.true_radec()) * 3600 < 30
    # tracking drift accumulates after the slew; 60 s of it at 30"/min in RA (on the sky)
    port.drift_arcsec_min = (30.0, 0.0)
    before = port.true_radec()
    port._settled -= 60
    after = port.true_radec()
    assert astro.separation_deg(*before, *after) * 3600 == pytest.approx(30, abs=0.5)


def test_sim_mount_defaults_unchanged():
    port = SimLX200Port(slew_deg_s=1000)
    lx = LX200(port)
    lx.ensure_high_precision()
    goto(lx, 120.0, 30.0)
    assert port.true_radec() == pytest.approx(lx.radec(), abs=1 / 3600)


def test_offset_across_the_pole():
    port = SimLX200Port(slew_deg_s=1000, pointing_error_deg=(0.0, 0.5))
    lx = LX200(port)
    lx.ensure_high_precision()
    goto(lx, 10.0, 89.8)
    ra, dec = port.true_radec()
    assert dec == pytest.approx(89.7, abs=1 / 3600) and ra == pytest.approx(190.0, abs=0.01)


@pytest.mark.parametrize("pa,flipped", [(0.0, False), (37.0, False), (200.0, True)])
def test_projection_matches_astropy(pa, flipped):
    from astropy.wcs import WCS
    hdr = tan_header(M42[0], M42[1], 1.24, pa, 3056, 2048, flipped)
    rng = np.random.default_rng(0)
    ra = M42[0] + rng.uniform(-0.8, 0.8, 200)
    dec = M42[1] + rng.uniform(-0.8, 0.8, 200)
    x, y, ok = project(hdr, ra, dec)
    ref = WCS(hdr).all_world2pix(np.c_[ra, dec], 0)
    assert ok.all() and np.abs(np.c_[x, y] - ref).max() < 1e-6
    sol = solution_from_header(hdr, (2048, 3056))
    assert abs((sol.rotation_deg - pa + 180) % 360 - 180) < 1e-6 and sol.flipped is flipped


@pytest.mark.parametrize("ra,dec,radius", [(83.8, -5.4, 0.8), (359.7, 10.0, 1.2), (12.0, 88.6, 1.5),
                                           (200.0, -89.5, 0.7), (45.0, 62.3, 2.5)])
def test_tiles_cover_the_circle(ra, dec, radius):
    tiles = set(StarCatalogue.tiles_near(ra, dec, radius))
    rnd = random.Random(1)
    for _ in range(3000):
        # random points within the radius: walk from the centre along a random bearing
        rho, th = math.radians(radius * math.sqrt(rnd.random())), rnd.uniform(0, 2 * math.pi)
        d0, r0 = math.radians(dec), math.radians(ra)
        d = math.asin(math.sin(d0) * math.cos(rho) + math.cos(d0) * math.sin(rho) * math.cos(th))
        r = r0 + math.atan2(math.sin(th) * math.sin(rho) * math.cos(d0), math.cos(rho) - math.sin(d0) * math.sin(d))
        t = StarCatalogue.tile_of(math.degrees(r), math.degrees(d))
        assert t in tiles, (math.degrees(r) % 360, math.degrees(d), t)
        ra0, ra1, dl, dh = StarCatalogue.tile_bounds(*t)
        assert ra0 <= math.degrees(r) % 360 < ra1 and dl <= math.degrees(d) <= dh


catalogue = StarCatalogue()
solver = AstrometryNet()
needs_index = pytest.mark.skipif(not catalogue.available() or not solver.available(),
                                 reason=catalogue.why_unavailable() or solver.why_unavailable())


@pytest.fixture
def pointed():
    port = SimLX200Port(slew_deg_s=1000, pointing_error_deg=(0.5, -0.3))
    lx = LX200(port)
    lx.ensure_high_precision()
    goto(lx, *astro.j2000_to_jnow(*M42, now()))
    return port


@needs_index
def test_tiles_are_cached_and_partition_the_sky():
    ra, dec, tier, _ = catalogue.stars_near(*M42, 0.7)
    n = catalogue.queries
    again = catalogue.stars_near(*M42, 0.7)
    assert catalogue.queries == n and len(again[0]) == len(ra)          # no new queries
    keys = set(zip(np.round(ra, 5), np.round(dec, 5)))
    assert len(keys) == len(ra)                                          # no star in two tiles
    assert set(np.unique(tier)) == {0, 1, 2}
    assert np.sum(astro_sep(ra, dec, *M42) < 0.7) > 300                  # a real star field
    for t in (0, 1):                                                     # denser levels: fainter stars
        assert np.sum(tier == t) > np.sum(tier == t + 1)


def astro_sep(ra, dec, ra0, dec0):
    return np.array([astro.separation_deg(r, d, ra0, dec0) for r, d in zip(ra, dec)])


@needs_index
def test_render_follows_true_pointing_roi_and_binning(pointed):
    from qhy178 import QHY178, Settings
    sim = SkySimTransport(pointed, Optics(400, rotation_deg=15.0), catalogue=catalogue, time_scale=0.05, noise=False)
    t0 = time.monotonic()
    field = sim._field()
    first = time.monotonic() - t0
    t0 = time.monotonic()
    assert sim._field() is field                                         # cached while nothing moved
    cached = time.monotonic() - t0
    print(f"first field {first:.3f} s, cached {cached * 1e3:.3f} ms, {catalogue.queries} tiles so far")

    # the stars sit where the TRUE pointing's WCS says, not where the mount thinks it points
    tra, tdec = sim.true_pointing()
    assert astro.separation_deg(tra, tdec, *M42) > 0.4
    s_ra, s_dec, tier, _ = catalogue.stars_near(tra, tdec, 0.3)
    bright = tier == 2
    x, y, _ = project(sim.wcs_header(tra, tdec), s_ra[bright], s_dec[bright])
    inside = (x > 40) & (x < 3016) & (y > 40) & (y < 2008)
    assert inside.sum() >= 5
    for xi, yi in zip(x[inside], y[inside]):
        ix, iy = int(round(xi)), int(round(yi))
        assert field[iy, ix] > 20 * np.median(field[iy - 30:iy + 30, ix - 30:ix + 30] + 1)

    cam = QHY178(sim, Settings(exposure_us=100_000, gain=10)).init()
    try:
        full = cam.snap().array().astype(np.int64)
        roi = (1000, 600, 640, 480)
        cam.set(roi=roi)
        crop = cam.snap().array().astype(np.int64)
        assert crop.shape == (480, 640)
        assert np.abs(crop - full[600:1080, 1000:1640]).max() <= 4        # same sky, same pixels
        cam.set(roi=None, bin=2)
        binned = cam.snap().array().astype(np.int64)
        assert binned.shape == (1024, 1528)
        ref = full.reshape(1024, 2, 1528, 2).mean(axis=(1, 3))
        assert np.abs(binned - ref).max() <= 4
    finally:
        cam.close()


@needs_index
@pytest.mark.parametrize("mirrored", [False, True])
def test_rendered_frame_solves_to_the_truth(pointed, mirrored):
    from qhy178 import QHY178, Settings
    optics = Optics(400, rotation_deg=200.0, mirrored=mirrored)
    sim = SkySimTransport(pointed, optics, catalogue=catalogue, time_scale=0.05)
    cam = QHY178(sim, Settings(exposure_us=200_000, gain=30)).init()
    try:
        img = cam.snap().array()
    finally:
        cam.close()
    truth = sim.true_pointing()
    sol = solver.solve(img, scale_arcsec=optics.scale_arcsec, ra=M42[0], dec=M42[1], radius_deg=3, timeout_s=60)
    print(sol.describe())
    assert astro.separation_deg(sol.ra, sol.dec, *truth) * 3600 < 2.0
    assert sol.scale_arcsec == pytest.approx(optics.scale_arcsec, rel=0.003)
    assert abs((sol.rotation_deg - 200.0 + 180) % 360 - 180) < 0.1
    assert sol.flipped is mirrored
