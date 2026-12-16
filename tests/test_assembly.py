"""Mosaic assembly: synthetic panels of one star field through known TAN (and SIP) WCSs with
different rotations, scales, gains and background offsets (tests/skypanels.py); star positions
against the output WCS, background equalisation, tiling, frame options, failure paths, and solving
a panel without a WCS (index-based rendering as in test_solver; skipped without the index)."""
import json
import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from mosaic.core import assembly as asm
from mosaic.core.assembly import AssemblyError, AssemblyOptions, assemble, load_panels, plan_frame
from mosaic.core.calibration import Cancelled
from mosaic.core.fitsio import read_fits
from mosaic.core.registration import detect_stars
from mosaic.core.solver import solution_from_header
from skypanels import SPECS, PanelSpec, write_panels


@pytest.fixture(scope="module")
def panels(tmp_path_factory):
    d = tmp_path_factory.mktemp("panels")
    paths, radec, flux = write_panels(d, nan_border=6)      # stack-like NaN rows at each panel's top
    return d, paths, radec, flux


@pytest.fixture(scope="module")
def mosaic(panels):
    d, paths, _radec, _flux = panels
    out = d / "out" / "mosaic.fits"
    rec, disp = assemble(paths, out, AssemblyOptions(workers=0))
    img, hdr = read_fits(out)
    return rec, disp, img, hdr, out


def star_errors(img, hdr, radec, flux, min_flux=1e4, isolation_px=10.0, edge_px=12):
    """Centroid - WCS position (px) of the bright isolated stars fully inside the covered area."""
    exp = asm.make_wcs(hdr).all_world2pix(radec, 0)
    h, w = img.shape
    nn = cKDTree(exp).query(exp, k=2)[0][:, 1]
    covered = np.isfinite(img)
    keep = []
    for i, (x, y) in enumerate(exp):
        xi, yi = int(round(x)), int(round(y))
        inside = edge_px <= xi < w - edge_px and edge_px <= yi < h - edge_px
        if flux[i] < min_flux or nn[i] < isolation_px or not inside:
            continue
        if covered[yi - edge_px:yi + edge_px + 1, xi - edge_px:xi + edge_px + 1].all():
            keep.append(i)
    keep = np.array(keep)
    filled = np.where(covered, img, np.nanmedian(img)).astype(np.float32)
    stars = detect_stars(filled, max_stars=2000)
    dist, k = cKDTree(stars.xy).query(exp[keep], distance_upper_bound=1.0)
    found = np.isfinite(dist)
    return stars.xy[k[found]] - exp[keep][found], len(keep)


def background_boxes(img, box=32):
    """Medians of the star-masked, fully covered box x box cells; and the background noise."""
    from qhy178 import analysis
    import cv2
    covered = np.isfinite(img)
    filled = np.where(covered, img, np.nanmedian(img)).astype(np.float32)
    bg, noise = analysis.background(filled)
    stars = cv2.dilate((filled > bg + 3 * noise).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    meds = []
    h, w = img.shape
    for y in range(0, h - box + 1, box):
        for x in range(0, w - box + 1, box):
            c = covered[y:y + box, x:x + box]
            ok = c & ~stars[y:y + box, x:x + box]
            if c.all() and ok.mean() > 0.8:
                meds.append(float(np.median(img[y:y + box, x:x + box][ok])))
    return np.array(meds), float(noise)


def test_stars_land_where_the_wcs_says(panels, mosaic):
    _d, paths, radec, flux = panels
    rec, disp, img, hdr, out = mosaic
    assert img.dtype == np.float32 and img.shape == tuple(rec["output"]["shape"])
    err, n = star_errors(img, hdr, radec, flux)
    e = np.hypot(err[:, 0], err[:, 1])
    print(f"{len(e)} of {n} stars: median {np.median(e):.4f} px, max {e.max():.4f} px, mean {err.mean(0)}")
    assert len(e) >= 100 and len(e) >= 0.95 * n
    assert e.max() < 0.1
    assert np.median(e) < 0.02
    # the mapping was verified against astropy, the SIP panel included
    assert all(p["map_error_px"] < 0.01 for p in rec["panels"])
    assert [p["wcs_source"] for p in rec["panels"]] == ["header"] * 4
    # files and header
    assert hdr["NPANELS"] == 4 and hdr["CTYPE1"] == "RA---TAN" and hdr["BGMATCH"] == "additive+scale"
    wimg, whdr = read_fits(out.with_name("mosaic_weights.fits"))
    assert wimg.shape == img.shape and whdr["IMAGETYP"] == "Weight Map"
    assert np.array_equal(wimg > 0, np.isfinite(img))
    assert json.loads(out.with_suffix(".json").read_text())["npanels"] == 4
    assert not list(out.parent.glob(".mosaic-assembly-*")) and not list(out.parent.glob("*.part"))
    # default frame: median scale, mean rotation (3, 8, -4 and 183 deg average to ~ -0.0 here)
    sol = solution_from_header(hdr, img.shape)
    assert sol.scale_arcsec == pytest.approx(np.median([s.scale for s in SPECS]), rel=1e-6)
    assert sol.flipped is False
    assert disp.shape == img.shape and np.isfinite(disp).all()


def test_backgrounds_and_gains_are_equalised(panels, mosaic):
    _d, paths, _radec, _flux = panels
    rec, _disp, img, _hdr, _out = mosaic
    meds, noise = background_boxes(img)
    print(f"{len(meds)} boxes: background range {np.ptp(meds):.3f} ADU, noise {noise:.3f}")
    assert len(meds) > 200
    assert np.ptp(meds) < noise                     # no seam step of 1 sigma anywhere
    # what each panel puts out per pixel scales with gain x pixel area; the corrections equalise it
    eff = np.array([p["scale"] * s.gain * (s.scale / 2.0) ** 2 for p, s in zip(rec["panels"], SPECS)])
    assert np.ptp(eff) / eff.mean() < 0.01
    assert len(rec["pairs"]) == 6 and all(abs(p["residual"]) < 0.1 * noise for p in rec["pairs"])
    # without matching the panels differ by tens of sigma
    raw, _ = assemble(paths, _d / "raw" / "raw.fits", AssemblyOptions(workers=0, background="none"))
    meds_raw, _ = background_boxes(read_fits(_d / "raw" / "raw.fits")[0])
    assert np.ptp(meds_raw) > 20 * noise


def test_tiled_output_equals_an_untiled_run(panels, tmp_path):
    _d, paths, _radec, _flux = panels
    ref, _ = assemble(paths, tmp_path / "ref.fits", AssemblyOptions(workers=0, tile_size=4096))
    tiled, _ = assemble(paths, tmp_path / "tiled.fits", AssemblyOptions(workers=2, tile_size=100))
    assert ref["output"]["tiles"] == 1 and tiled["output"]["tiles"] > 50
    for name in ("{}.fits", "{}_weights.fits"):
        a, _ = read_fits(tmp_path / name.format("ref"))
        b, _ = read_fits(tmp_path / name.format("tiled"))
        assert np.array_equal(a, b, equal_nan=True)
    # no blending: also identical when tiled; every covered pixel comes from exactly one panel
    nb1, _ = assemble(paths, tmp_path / "nb1.fits", AssemblyOptions(workers=0, blend="none", tile_size=4096))
    nb2, _ = assemble(paths, tmp_path / "nb2.fits", AssemblyOptions(workers=0, blend="none", tile_size=97))
    a, b = read_fits(tmp_path / "nb1.fits")[0], read_fits(tmp_path / "nb2.fits")[0]
    assert np.array_equal(a, b, equal_nan=True)
    assert np.array_equal(np.isfinite(a), np.isfinite(read_fits(tmp_path / "ref.fits")[0]))


def test_frame_options(panels):
    _d, paths, _radec, _flux = panels
    ps = load_panels(paths)
    f = plan_frame(ps, AssemblyOptions(north_up=True))
    assert f.header["CD1_2"] == pytest.approx(0, abs=1e-15) and f.header["CD2_2"] > 0 > f.header["CD1_1"]
    f = plan_frame(ps, AssemblyOptions(rotation_deg=30.0, scale_arcsec=3.0, centre=(150.1, 30.05)))
    assert (f.header["CRVAL1"], f.header["CRVAL2"]) == (pytest.approx(150.1), pytest.approx(30.05))
    # scale and rotation hold at the tangent point (elsewhere the meridians converge)
    at_tangent = dict(f.header, CRPIX1=(f.shape[1] + 1) / 2, CRPIX2=(f.shape[0] + 1) / 2)
    sol = solution_from_header(at_tangent, f.shape)
    assert sol.scale_arcsec == pytest.approx(3.0, rel=1e-6)
    assert sol.rotation_deg == pytest.approx(30.0, abs=1e-4)
    # every panel outline lies inside the frame
    h, w = f.shape
    for o in f.outlines:
        assert o[:, 0].min() >= -0.5 and o[:, 1].min() >= -0.5 and o[:, 0].max() <= w - 0.5 and o[:, 1].max() <= h - 0.5
    # default centre: the middle of the panels' bounding box
    f = plan_frame(ps, AssemblyOptions())
    allx = np.concatenate([o[:, 0] for o in f.outlines])
    ally = np.concatenate([o[:, 1] for o in f.outlines])
    crpix = (f.header["CRPIX1"] - 1, f.header["CRPIX2"] - 1)
    assert crpix == (pytest.approx((allx.min() + allx.max()) / 2, abs=0.05),
                     pytest.approx((ally.min() + ally.max()) / 2, abs=0.05))


def test_lone_panel_and_weight_map(tmp_path):
    specs = (SPECS[0], SPECS[2], PanelSpec(+0.8, 0.0, 10.0, 2.0, 1.2, 250.0))     # the third overlaps nothing
    paths, _radec, _flux = write_panels(tmp_path, specs=specs, shape=(240, 320), n_stars=400)
    # a stacking weight map: the left half of panel 1 counts double
    from qhy178.io import write_fits
    wmap = np.ones((240, 320), np.float32)
    wmap[:, :160] = 2.0
    write_fits(asm.weights_path_for(paths[0]), wmap, {"IMAGETYP": "Weight Map"})
    rec, _ = assemble(paths, tmp_path / "out" / "m.fits", AssemblyOptions(workers=0))
    assert rec["panels"][0]["weight_map"] == str(asm.weights_path_for(paths[0]))
    assert any("panel_3.fits: overlaps no other panel" in n for n in rec["notes"]), rec["notes"]
    p = rec["panels"]
    levels = [q["scale"] * q["background"] + q["offset"] for q in p]
    assert abs(levels[2] - np.median(levels[:2])) < 1.0
    assert p[2]["scale"] == 1.0
    # a weight map is not a panel
    with pytest.raises(AssemblyError, match="is a weight map"):
        load_panels([paths[0], asm.weights_path_for(paths[0])])


def test_bad_inputs_and_cancel(panels, tmp_path):
    _d, paths, _radec, _flux = panels
    for kw, msg in ((dict(blend="median"), "blend"), (dict(feather_px=0), "feather"), (dict(map_step=48), "map_step"),
                    (dict(centre=(10, 95)), "centre"), (dict(background="x"), "background")):
        with pytest.raises(AssemblyError, match=msg):
            AssemblyOptions(**kw).validate()
    with pytest.raises(AssemblyError, match="more than 1 MP"):
        assemble(paths, tmp_path / "big.fits", AssemblyOptions(workers=0, scale_arcsec=0.5, max_output_mp=1))
    # a panel without a WCS and no solver
    (tmp_path / "nowcs").mkdir()
    nowcs, _r, _f = write_panels(tmp_path / "nowcs", specs=SPECS[:2], with_wcs=(True, False))

    class NoSolver:
        def available(self):
            return False

        def why_unavailable(self):
            return "no index files"
    with pytest.raises(AssemblyError, match="panel_2.fits: no WCS in the header.*no index files"):
        assemble(nowcs, tmp_path / "x.fits", AssemblyOptions(workers=0), solver=NoSolver())
    # cancel during the tiles: nothing is left behind
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > 6
    with pytest.raises(Cancelled):
        assemble(paths, tmp_path / "c" / "c.fits", AssemblyOptions(workers=0, tile_size=128), cancelled=cancelled)
    assert sorted(p.name for p in (tmp_path / "c").iterdir()) == []


def test_preview_export(mosaic, tmp_path):
    import cv2
    _rec, _disp, img, _hdr, out = mosaic
    for name in ("p.png", "p.tif"):
        asm.export_preview(out, tmp_path / name)
        pv = cv2.imread(str(tmp_path / name), cv2.IMREAD_UNCHANGED)
        assert pv.dtype == np.uint16 and pv.shape == img.shape
        assert pv[~np.isfinite(img)].max() == 0
        med = np.median(pv[np.isfinite(img)]) / 65535
        assert 0.15 < med < 0.35                          # background near the 0.25 target
    with pytest.raises(AssemblyError):
        asm.export_preview(out, tmp_path / "p.jpg")


# --- solving a panel without a WCS (astrometry.net index needed) ------------------------------------
from test_solver import catalogue_stars, needs_solver, render, tan_header as solver_tan_header  # noqa: E402


@needs_solver
def test_panel_without_wcs_is_solved(tmp_path):
    from qhy178.io import write_fits
    w, h, scale = 1528, 1024, 1.32
    ra0, dec0 = 83.95, -5.25
    stars = catalogue_stars(ra0, dec0, 0.9)
    dra = 0.16 / math.cos(math.radians(dec0))
    truth = [solver_tan_header(ra0 - dra, dec0, scale, 30.0, w, h),
             solver_tan_header(ra0 + dra, dec0, scale * 1.01, 34.0, w, h)]
    paths = []
    for i, hdr in enumerate(truth):
        img, _n = render(hdr, w, h, stars, seed=10 + i)
        cards = {k: v for k, v in hdr.items() if not k.startswith("NAXIS")} if i == 0 else {}
        p = tmp_path / f"m42_{i + 1}.fits"
        write_fits(p, img.astype(np.float32), cards)
        paths.append(p)
    rec, _ = assemble(paths, tmp_path / "out" / "m42.fits", AssemblyOptions(workers=0, background="additive"))
    p2 = rec["panels"][1]
    assert [p["wcs_source"] for p in rec["panels"]] == ["header", "solved"]
    print(f"solved in {p2['solve_s']:.1f} s; {p2['wcs']['CTYPE1']}")
    # the solved WCS agrees with the truth over the whole panel
    gx, gy = np.meshgrid(np.linspace(0, w - 1, 9), np.linspace(0, h - 1, 7))
    pix = np.stack([gx.ravel(), gy.ravel()], 1)
    sky = asm.make_wcs(p2["wcs"]).all_pix2world(pix, 0)
    back = asm.make_wcs(truth[1]).all_world2pix(sky, 0)
    dev = np.hypot(*(back - pix).T)
    print(f"solved vs true WCS: max {dev.max():.3f} px, median {np.median(dev):.3f} px")
    assert dev.max() < 0.5
    # catalogue stars in the mosaic sit where its WCS says
    img, hdr = read_fits(tmp_path / "out" / "m42.fits")
    radec = np.array(stars)[:, :2]
    err, n = star_errors(img, hdr, radec, np.full(len(radec), 1e5))
    e = np.hypot(err[:, 0], err[:, 1])
    print(f"{len(e)} of {n} catalogue stars: median {np.median(e):.3f} px, max {e.max():.3f} px")
    assert len(e) > 30 and np.median(e) < 0.1
