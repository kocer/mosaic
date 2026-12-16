"""Mosaic plan geometry (TAN panel centres, overlaps on the sky, rotation), order, auto-size,
time estimate, visibility, JSON."""
import datetime as dt
import math

import pytest

from mosaic.core import astro, catalog
from mosaic.core.mosaicplan import (MosaicPlan, estimate, footprint, night_window, panel_size, position_angle,
                                    remaining_steps, serpentine, sky_to_frame, sun_radec, tan_deproject,
                                    tan_project, visibility)
from mosaic.core.profile import Profile
from mosaic.core.sequence import Sequence, Step

W, H = 1.05, 0.70          # 400 mm, 2.4 um pixels, full frame


def plan(dec, rows=3, cols=3, rot=0.0, overlap=0.15, ra=100.0, **kw):
    return MosaicPlan(ra=ra, dec=dec, rows=rows, cols=cols, overlap=overlap, panel_width_deg=W,
                      panel_height_deg=H, camera_rotation_deg=rot, **kw).validate()


def test_tan_round_trip_and_pa():
    for ra0, dec0 in ((10, 0), (200, 60), (300, 85), (0, -89)):
        for xi, eta in ((0.5, -0.3), (-2, 1.5), (0, 0)):
            ra, dec = tan_deproject(ra0, dec0, xi, eta)
            assert tan_project(ra0, dec0, ra, dec) == pytest.approx((xi, eta), abs=1e-9)
    assert position_angle(10, 0, 10, 1) == pytest.approx(0)
    assert position_angle(10, 0, 11, 0) == pytest.approx(90)          # east
    with pytest.raises(ValueError):
        tan_project(0, 0, 180, 0)


@pytest.mark.parametrize("dec", [0.0, 60.0, 85.0, -60.0])
@pytest.mark.parametrize("rot", [0.0, 37.0])
def test_adjacent_panels_overlap_by_the_requested_fraction_on_the_sky(dec, rot):
    p = plan(dec, rot=rot)
    pairs = p.neighbours()
    assert len(pairs) == 12
    for a, b, axis in pairs:
        mid, lo, hi = p.overlap_on_sky(a, b, axis)
        assert mid == pytest.approx(0.15, abs=2e-4), (a.id, b.id, axis)
        assert lo == pytest.approx(0.15, abs=3e-4) and hi == pytest.approx(0.15, abs=3e-4)
        # the overlap in degrees on the sky, straight from the panel footprints: the distance
        # from b's near-edge midpoint to a's far edge, measured along a's axis on a's tangent plane
        x, y = sky_to_frame(a.ra, a.dec, a.pa_deg, *footprint_mid(p, b, axis))
        got = (W / 2 - x) if axis == "x" else (y + H / 2)
        assert got == pytest.approx(0.15 * (W if axis == "x" else H), abs=3e-4)
    # centre spacing on the sky equals (1 - overlap) * size, which RA/Dec offsets would get wrong
    a, b = p.panel("P11"), p.panel("P12")
    assert astro.separation_deg(a.ra, a.dec, b.ra, b.dec) == pytest.approx(0.85 * W, rel=2e-3)
    naive_dra = (b.ra - a.ra + 180) % 360 - 180
    if dec >= 60:
        assert abs(naive_dra) > 1.9 * 0.85 * W * abs(math.cos(math.radians(rot)))   # far more RA than sky


def footprint_mid(p, b, axis):
    tl, tr, br, bl = p.footprint(b)
    if axis == "x":                      # midpoint of b's left edge (great circle)
        pts = (tl, bl)
    else:
        pts = (tl, tr)
    return tan_deproject(b.ra, b.dec, *[sum(c) / 2 for c in zip(*(tan_project(b.ra, b.dec, *q) for q in pts))])


def test_rotation_turns_the_grid():
    p0, p90 = plan(0.0, rows=1, cols=2, rot=0.0), plan(0.0, rows=1, cols=2, rot=90.0)
    a, b = p0.panels()
    assert b.ra < a.ra and a.dec == pytest.approx(b.dec, abs=1e-6)      # column 2 lies west at PA 0
    a, b = p90.panels()
    assert b.dec > a.dec and a.ra == pytest.approx(b.ra, abs=1e-6)      # ... and north at PA 90
    assert all(abs(x.pa_deg - 90) < 1e-3 for x in p90.panels())
    # a mosaic rotation overrides the camera's for the grid and asks for the camera to follow
    pm = plan(0.0, rows=1, cols=2, rot=10.0, mosaic_rotation_deg=90.0)
    assert pm.grid_pa_deg == 90.0 and any("rotate the camera by +80.0" in w for w in pm.warnings())
    assert not plan(0.0, rot=10.0, mosaic_rotation_deg=190.0).warnings()      # same rectangle


def test_high_declination_field_rotation():
    p = plan(85.0, rows=3, cols=3)
    assert 5 < p.field_rotation_spread_deg() < 20
    assert p.panel("P22").pa_deg == pytest.approx(0.0, abs=1e-6)
    worst = p.fixed_camera_overlap()
    assert 0 < worst < 0.15                       # one camera rotation everywhere loses overlap at corners
    assert plan(0.0).fixed_camera_overlap() == pytest.approx(0.15, abs=3e-4)
    assert any("field rotation" in w for w in plan(85.0, rows=3, cols=3).warnings())


def test_serpentine_and_order():
    assert serpentine(2, 3) == [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0)]
    assert serpentine(2, 2, "bottom-right") == [(1, 1), (1, 0), (0, 0), (0, 1)]
    assert serpentine(3, 2, "top-left", "cols") == [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1)]
    p = plan(0.0, rows=3, cols=2)
    ids = [x.id for x in p.resolve_order("top-left")]
    assert ids == ["P11", "P21", "P31", "P32", "P22", "P12"]       # along the long side: fewer long hops
    steps = [astro.separation_deg(a.ra, a.dec, b.ra, b.dec) for a, b in zip(p.ordered_panels(), p.ordered_panels()[1:])]
    assert max(steps) < 0.85 * W + 1e-6                         # only neighbour hops
    # "meridian": the corner panel with the smallest hour angle comes first
    when = dt.datetime(2026, 12, 16, 22, 0, tzinfo=dt.timezone.utc)
    lst = astro.lst_hours(astro.julian_date(when), 28.95) * 15
    q = plan(10.0, rows=2, cols=2, ra=lst + 20.0)               # 20 deg east of the meridian: west side first
    first = q.resolve_order("meridian", 41.0, 28.95, when)[0]
    assert first.col == 1                                       # column 2 lies west at PA 0
    assert q.resolve_order("meridian")[0].id == "P11"           # no site: top-left
    assert len(set(q.route)) == 4


def test_auto_size_to_an_object_and_a_rectangle():
    m31 = catalog.lookup("M31")
    p = MosaicPlan(ra=m31.ra, dec=m31.dec, panel_width_deg=W, panel_height_deg=H).fit_ellipse(m31.maj, m31.min, m31.pa)
    w, h = p.extent_deg
    # the ellipse (+10% margin) fits: check its outline point by point on the grid frame, and that
    # one column or row less would not hold it
    a, b, pa = m31.maj / 120, m31.min / 120, math.radians(m31.pa)
    xs, ys = [], []
    for k in range(72):
        t = math.radians(k * 5)
        e = a * math.cos(t) * math.sin(pa) - b * math.sin(t) * math.cos(pa)
        n = a * math.cos(t) * math.cos(pa) + b * math.sin(t) * math.sin(pa)
        x, y = p.to_grid(*tan_deproject(m31.ra, m31.dec, e, n))
        xs.append(abs(x))
        ys.append(abs(y))
    need_w, need_h = 2.2 * max(xs), 2.2 * max(ys)
    assert w >= need_w * 0.999 and h >= need_h * 0.999
    assert w - 0.85 * W < need_w or p.cols == 1
    assert h - 0.85 * H < need_h or p.rows == 1
    assert p.rows * p.cols > 1
    r = MosaicPlan(panel_width_deg=1.0, panel_height_deg=1.0, overlap=0.2).fit_rect(2.6, 1.0)
    assert (r.rows, r.cols) == (1, 3)                       # 1 + 0.8 * 2 = 2.6
    r.fit_rect(2.61, 1.01)
    assert (r.rows, r.cols) == (2, 4)


def test_panel_size_and_solution():
    prof = Profile(focal_length_mm=400.0)
    w, h = panel_size(prof)
    assert (w, h) == pytest.approx((3056 * 1.2376 / 3600, 2048 * 1.2376 / 3600), rel=1e-3)
    w2, h2 = panel_size(prof, roi=(0, 0, 1001, 600), binning=2)
    assert w2 == pytest.approx(1000 * prof.pixel_scale_arcsec() / 3600)
    with pytest.raises(ValueError):
        panel_size(Profile())

    class Sol:
        rotation_deg, width_deg, height_deg, scale_arcsec, shape = 375.0, 0.5, 0.3, 1.2, (900, 1500)
    p = MosaicPlan().use_solution(Sol())
    assert p.camera_rotation_deg == 15.0 and (p.panel_width_deg, p.panel_height_deg) == (0.5, 0.3)


def test_estimate_and_remaining_steps():
    seq = Sequence(steps=[Step(count=10, exposure_s=60, delay_s=2), Step("DARK", count=5, exposure_s=60),
                          Step(count=4, exposure_s=120)])
    p = plan(0.0, rows=2, cols=2)
    e = estimate(p, seq, frame_overhead_s=1.0, slew_deg_s=2.0, slew_settle_s=5.0, centring_s=30.0)
    assert e.frames == 4 * 14 and e.exposure_s == 4 * (600 + 480)
    assert e.overhead_s == 4 * (14 + 9 * 2)
    assert e.centring_s == 120 and e.slew_s == pytest.approx(3 * 5 + (2 * 0.85 * W + 0.85 * H) / 2.0, rel=1e-3)
    assert "4 panels" in e.describe()
    light = [s for s in seq.steps if s.frame_type == "LIGHT"]
    assert [s.count for s in remaining_steps(light, 0)] == [10, 4]
    assert [s.count for s in remaining_steps(light, 12)] == [2]
    assert remaining_steps(light, 14) == [] and light[0].count == 10           # the template is not touched
    part = estimate(p, seq, frames_done={"P11": 14, "P12": 3})
    assert part.frames == 4 * 14 - 17


def test_visibility_over_the_night():
    # Istanbul, 2026-12-16 18:00 UTC (21:00 local): M42 rising in the east
    when = dt.datetime(2026, 12, 16, 18, 0, tzinfo=dt.timezone.utc)
    ra, dec = sun_radec(when)
    assert dec == pytest.approx(-23.3, abs=0.2)
    start, end = night_window(41.0, 28.95, when)
    assert start == when and dt.timedelta(hours=10) < end - start < dt.timedelta(hours=13)
    m42 = catalog.lookup("M42")
    p = plan(m42.dec, rows=2, cols=2, ra=m42.ra)
    v = visibility(p, 41.0, 28.95, when, min_alt_deg=30)
    assert v.night and len(v.panels) == 4 and len(v.times) > 50
    for pv in v.panels:
        assert 15 < pv.alt_now < 35
        assert 40 < pv.alt_max < 46                      # culminates at 90 - 41 - 5.4 = 43.6
        assert pv.above_from is not None
    assert "all panels above 30°" in v.describe()
    low = visibility(p, 41.0, 28.95, when, min_alt_deg=30)
    assert low.warnings == [] or "below 30° now" in low.warnings[0]
    south = visibility(plan(-70.0, rows=1, cols=1), 41.0, 28.95, when)
    assert any("all night" in w for w in south.warnings)


def test_json_round_trip(tmp_path):
    p = plan(60.0, rows=2, cols=3, rot=12.0, mosaic_rotation_deg=20.0, name="NGC7000", object="NGC7000")
    p.resolve_order("bottom-right")
    p.set_template(Sequence(steps=[Step(count=3, exposure_s=30, roi=(0, 0, 640, 480))]))
    p.save(tmp_path / "m.json")
    q = MosaicPlan.load(tmp_path / "m.json")
    assert q == p and q.fingerprint() == p.fingerprint()
    assert q.template_sequence().steps[0].roi == (0, 0, 640, 480)
    assert [x.id for x in q.ordered_panels()] == p.route
    q.overlap = 0.2
    assert q.fingerprint() != p.fingerprint()
    with pytest.raises(ValueError):
        MosaicPlan(rows=0).validate()


def test_footprint_corners():
    c = footprint(0.0, 0.0, 0.0, 2.0, 1.0)
    assert c[0] == pytest.approx((1.0, 0.5), abs=1e-3)           # top-left: east (RA up), north
    assert c[2][0] == pytest.approx(359.0, abs=1e-3) and c[2][1] == pytest.approx(-0.5, abs=1e-3)
