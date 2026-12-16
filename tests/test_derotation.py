"""Derotation on a rotating synthetic Jupiter: the planet simulator (ray-cast spheroid,
tests/planetsim.py) is independent of the closed-form projections in core/derotation.py."""
import datetime as dt
import math

import numpy as np
import pytest

import planetsim
from mosaic.core import derotation as D
from mosaic.core import ephemeris

PERIOD_S = 360.0 / 870.27 * 86400          # Jupiter System II
RATE = 870.27


def _render(cm, size=(240, 240), centre=(119.5, 119.5), radius=100.0, de=-1.5, pa=20.0, mirrored=False,
            flattening=0.0649, noise=1.0, seed=0):
    img = planetsim.render(size, centre, radius, cm, de, pa, mirrored, flattening)
    return img + np.random.default_rng(seed).normal(0, noise, size).astype(np.float32)


def _disc_mask(g, shape, mu_min=0.3):
    xx, yy = D.pixel_grid(shape)
    xi, eta = D.image_to_sky(xx, yy, g)
    _, _, mu, on = D.from_sky_plane(xi, eta, g)
    return on & (mu > mu_min), on, mu


def test_projection_round_trip():
    rng = np.random.default_rng(1)
    for de, f in ((0.0, 0.0), (-3.0, 0.0649), (24.0, 0.0059), (26.0, 0.098)):
        g = D.DiscGeometry(0, 0, 1, sub_earth_lat_deg=de, flattening=f)
        beta = rng.uniform(-1.4, 1.4, 500)
        delta = rng.uniform(-1.5, 1.5, 500)
        xi, eta, mu = D.to_sky(beta, delta, g)
        vis = mu > 0.01
        b2, d2, mu2, on = D.from_sky_plane(xi[vis], eta[vis], g)
        assert on.all()
        np.testing.assert_allclose(b2, beta[vis], atol=1e-9)
        np.testing.assert_allclose(d2, delta[vis], atol=1e-9)
        np.testing.assert_allclose(mu2, mu[vis], atol=1e-9)


def _same_angle(a, b, tol=1e-9):
    return abs((a - b + 180.0) % 360.0 - 180.0) < tol


def test_orientation_conversions():
    # north up, east left on screen = plate-solution rotation 180 deg, flipped (core/solver.py)
    for p in (0.0, 24.8, 347.6):
        angle, mirrored = D.from_sky(p, 180.0, True)
        assert not mirrored and _same_angle(angle, -p)
        assert _same_angle(D.pole_angle_on_screen(p, 0.0, False), angle)
    # the same image turned on screen: its +y (down) axis at PA 150 puts north 30 deg
    # counter-clockwise from up (position angles grow counter-clockwise on an unmirrored image)
    angle, mirrored = D.from_sky(10.0, 150.0, True)
    assert _same_angle(angle, D.pole_angle_on_screen(10.0, 330.0, False)) and not mirrored
    # a mirror image (not flipped in the solver's terms): position angles turn the other way
    angle, mirrored = D.from_sky(10.0, 0.0, False)
    assert mirrored and _same_angle(angle, D.pole_angle_on_screen(10.0, 180.0, True))


@pytest.mark.parametrize("de, pa, mirrored", [(-1.5, 20.0, False), (18.0, 300.0, True)])
def test_measure_geometry(de, pa, mirrored):
    img = _render(60.0, centre=(118.3, 121.7), de=de, pa=pa, mirrored=mirrored)
    g = D.measure_geometry(img, pa, mirrored, de, 0.0649)
    assert abs(g.cx - 118.3) < 0.25 and abs(g.cy - 121.7) < 0.25 and abs(g.radius / 100.0 - 1) < 0.006


@pytest.mark.parametrize("de, pa, mirrored", [(-1.5, 20.0, False), (18.0, 300.0, True)])
def test_derotation_ten_minutes(de, pa, mirrored):
    """Two images 10 minutes apart (6.04 deg of rotation): B derotated to A's time matches A to
    the noise; without derotation they differ several times more."""
    t_a, t_b = 0.0, 600.0
    cm_a = 60.0
    cm_b = cm_a + 360.0 * (t_b - t_a) / PERIOD_S
    a = _render(cm_a, de=de, pa=pa, mirrored=mirrored, seed=1)
    b = _render(cm_b, de=de, pa=pa, mirrored=mirrored, seed=2)
    ga = D.measure_geometry(a, pa, mirrored, de, 0.0649)
    gb = D.measure_geometry(b, pa, mirrored, de, 0.0649)
    out, w, _ = D.derotate(D.DerotInput(b, t_b, gb), t_a, RATE, g_out=ga)
    m = _disc_mask(ga, a.shape)[0] & (w > 0.99)
    derot = float(np.sqrt(np.mean((out - a)[m] ** 2)))
    plain = float(np.sqrt(np.mean((b - a)[m] ** 2)))
    # measured: 1.3 (noise alone: sqrt(2) = 1.41) against 9.9 without derotation
    assert derot < 0.25 * plain and derot < 2.0
    assert m.sum() > 0.8 * _disc_mask(ga, a.shape, 0.0)[1].sum()
    # turning the wrong way makes it worse, not better
    wrong, _, _ = D.derotate(D.DerotInput(b, t_b, gb), t_a, -RATE, g_out=ga)
    assert np.sqrt(np.mean((wrong - a)[m] ** 2)) > plain


def test_combine_limb_and_outside():
    """Three stacks (seeing blur 1 px) at 0, 5 and 10 minutes, combined at 5 minutes: on the disc
    much closer to the truth than the same combination without rotation (rate 0: the same
    re-centring and resampling, only no turning); towards the limb no worse than that (no seam,
    no hole: every pixel finite, no step larger than the truth's); off the disc identical to it."""
    import cv2
    times = [0.0, 300.0, 600.0]
    cms = [60.0 + 360.0 * t / PERIOD_S for t in times]
    imgs = [cv2.GaussianBlur(_render(cm, noise=0.0), (0, 0), 1.0)
            + np.random.default_rng(i).normal(0, 1.0, (240, 240)).astype(np.float32) for i, cm in enumerate(cms)]
    truth = cv2.GaussianBlur(planetsim.render((240, 240), (119.5, 119.5), 100.0, cms[1], -1.5, 20.0), (0, 0), 1.0)
    inputs = [D.DerotInput(im, t, D.measure_geometry(im, 20.0, False, -1.5, 0.0649)) for im, t in zip(imgs, times)]
    res = D.combine(inputs, rate_deg_per_day=RATE)
    still = D.combine(inputs, rate_deg_per_day=0.0)
    assert res.t_ref == pytest.approx(300.0) and res.angles_deg == pytest.approx([3.02, 0.0, -3.02], abs=0.01)
    assert np.isfinite(res.image).all()
    g = D.DiscGeometry(119.5, 119.5, 100.0, 20.0, False, -1.5, 0.0649)
    inner, on, mu = _disc_mask(g, truth.shape)
    limb = on & (mu < 0.3)

    def rms(img, m):
        return float(np.sqrt(np.mean((img - truth)[m] ** 2)))
    # measured: inner 0.53 against 1.28, limb 1.18 against 1.21
    assert rms(res.image, inner) < 0.5 * rms(still.image, inner)
    assert rms(res.image, limb) < 1.05 * rms(still.image, limb)
    far = ~D.from_sky_plane(*D.image_to_sky(*D.pixel_grid(truth.shape), g.moved(radius=g.radius * 1.05)), g)[3]
    assert np.array_equal(res.image[far], still.image[far])
    both = on[:, 1:] & on[:, :-1]
    assert np.abs(np.diff(res.image, axis=1))[both].max() < 1.2 * np.abs(np.diff(truth, axis=1))[both].max()


def test_stacks_from_videos_ten_minutes_apart(tmp_path):
    """End to end: two SER videos of the rotating planet 10 minutes apart, stacked by the
    pipeline (DATE-AVG from the SER timestamps), derotated with the stacks' own times and the
    measured geometry: the derotated difference is far below the plain one."""
    from mosaic.core.fitsio import read_fits
    from mosaic.core.planetary import PlanetaryOptions, process_ser
    stacks = []
    for k, t0 in enumerate((1.8e9, 1.8e9 + 600.0)):
        path = tmp_path / f"v{k}.ser"
        planetsim.write_video(path, 60, np.random.default_rng(10 + k), size=(240, 240), radius=90.0, t0=t0,
                              blur_range=(0.6, 1.5), distortion_px=0.5, period_h=PERIOD_S / 3600,
                              cm0=60.0 + 360.0 * (t0 - 1.8e9) / PERIOD_S)
        out = tmp_path / f"s{k}.fits"
        process_ser(path, out, PlanetaryOptions(keep_percent=50, workers=0))
        stacks.append(read_fits(out))
    items = []
    for img, hdr in stacks:
        t = D.header_time(hdr)
        items.append(D.DerotInput(img.astype(np.float32), t, D.measure_geometry(img, 20.0, False, -1.5, 0.0649)))
    assert items[1].time - items[0].time == pytest.approx(600.0, abs=0.5)
    out, w, _ = D.derotate(items[1], items[0].time, RATE, g_out=items[0].geometry, shape=items[0].image.shape)
    m = _disc_mask(items[0].geometry, items[0].image.shape)[0] & (w > 0.99)
    a = items[0].image
    derot = np.sqrt(np.mean((out - a)[m] ** 2))
    plain_b = D.derotate(items[1], items[1].time, RATE, g_out=items[0].geometry, shape=a.shape)[0]   # only re-centred
    plain = np.sqrt(np.mean((plain_b - a)[m] ** 2))
    assert derot < 0.35 * plain, (derot, plain)


def test_header_time_and_ephemeris_geometry():
    assert D.header_time({"DATE-AVG": "2026-12-16T01:02:03.500"}) == pytest.approx(
        dt.datetime(2026, 12, 16, 1, 2, 3, 500000, tzinfo=dt.timezone.utc).timestamp())
    t0 = dt.datetime(2026, 12, 16, tzinfo=dt.timezone.utc).timestamp()
    assert D.header_time({"DATE-OBS": "2026-12-16T00:00:00", "DATE-END": "2026-12-16T00:01:00"}) == t0 + 30
    assert D.header_time({"DATE-OBS": "2026-12-16T00:00:00", "EXPTIME": 10.0}) == t0 + 5
    with pytest.raises(ValueError):
        D.header_time({})
    e = ephemeris.ephemeris("jupiter", dt.datetime(2026, 12, 16, tzinfo=dt.timezone.utc))
    g = D.DiscGeometry(0, 0, 1, D.pole_angle_on_screen(e.pole_pa_deg), False, e.sub_earth_lat_deg, e.flattening)
    assert g.axis_ratio == pytest.approx(e.polar_diameter_arcsec / e.diameter_arcsec, rel=1e-9)
    assert math.isclose(g.pole_angle_deg, (-e.pole_pa_deg) % 360)
