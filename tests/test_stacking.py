"""Stacking: combination methods on synthetic stacks (SNR, rejection of trails and cosmic rays,
strips identical to the whole array, NaN = not covered), and the whole pipeline on synthetic
FITS light frames (normalisation, calibration, Sessions rejections, provenance, workers, cancel)."""
import datetime as dt
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from mosaic.core import calibration as cal
from mosaic.core import stacking as stk
from mosaic.core.events import Bus
from mosaic.core.fitsio import read_fits
from qhy178.io import write_fits
from starfield import frame_matrix, render, stars_in_ref, to_frame

SHAPE = (240, 320)
T0 = dt.datetime(2026, 12, 1, 20, 0, 0, tzinfo=dt.timezone.utc)


def light_header(i=0, exposure=10.0, gain=30, offset=10):
    return {"EXPTIME": exposure, "GAIN": gain, "OFFSET": offset, "BITDEPTH": 16, "XBINNING": 1, "YBINNING": 1,
            "XORGSUBF": 0, "YORGSUBF": 0, "FRAMETYP": "LIGHT", "OBJECT": "M42",
            "DATE-OBS": (T0 + dt.timedelta(seconds=15 * i)).strftime("%Y-%m-%dT%H:%M:%S.%f")}


def save(path, img, hdr):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_fits(path, np.clip(np.round(img), 0, 65535).astype(np.uint16), hdr)
    return path


# --- combine() ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("method,efficiency", [("average", 1.0), ("kappa-sigma", 0.97), ("winsorized", 0.95),
                                               ("median", 0.75)])
def test_snr_grows_as_sqrt_n(method, efficiency):
    rng = np.random.default_rng(1)
    n, sigma = 16, 10.0
    stack = rng.normal(500, sigma, (n, 200, 200)).astype(np.float32)
    img, wsum, kept, _rej = stk.combine(stack, np.ones(n), method)
    gain = sigma / img.std()
    # the median of normal data has ~80% of the mean's efficiency (sqrt(2/pi) for large n)
    assert efficiency * np.sqrt(n) * 0.93 < gain < np.sqrt(n) * 1.07, gain
    assert abs(img.mean() - 500) < 0.1


def test_weighted_mean_and_nan_coverage():
    rng = np.random.default_rng(2)
    stack = rng.normal(100, 5, (5, 30, 40)).astype(np.float32)
    w = np.array([1.0, 0.5, 0.25, 1.0, 0.8])
    img, wsum, kept, _ = stk.combine(stack, w, "average")
    np.testing.assert_allclose(img, np.average(stack, axis=0, weights=w), rtol=1e-6)
    np.testing.assert_allclose(wsum, w.sum(), rtol=1e-6)
    stack[1, :10] = np.nan                      # frame 1 does not cover the top rows
    stack[:, 0, 0] = np.nan                     # nothing covers pixel (0, 0)
    for method in stk.METHODS:
        img, wsum, kept, _ = stk.combine(stack, w, method)
        assert np.isnan(img[0, 0]) and wsum[0, 0] == 0 and kept[0, 0] == 0
        assert np.all(np.isfinite(img[1:])) and np.all(kept[1:10] <= 4)
    img, wsum, _, _ = stk.combine(stack, w, "average")
    keep = [0, 2, 3, 4]
    np.testing.assert_allclose(img[1:10], np.average(stack[keep, 1:10], axis=0, weights=w[keep]), rtol=1e-6)
    np.testing.assert_allclose(wsum[1:10], w[keep].sum(), rtol=1e-6)


@pytest.mark.parametrize("method", ["kappa-sigma", "winsorized"])
def test_clipping_removes_trails_and_cosmic_rays(method):
    rng = np.random.default_rng(3)
    n, sigma = 12, 5.0
    truth = 200.0
    stack = rng.normal(truth, sigma, (n, 100, 150)).astype(np.float32)
    yy, xx = np.mgrid[0:100, 0:150]
    trail = np.abs(yy - (0.5 * xx + 10)) < 1.5               # a satellite trail, 3 px wide
    stack[4][trail] += 400.0
    cr = (rng.integers(0, 100, 40), rng.integers(0, 150, 40))
    stack[7][cr] += 3000.0                                   # cosmic-ray hits
    mean, _, _, _ = stk.combine(stack, np.ones(n), "average")
    assert np.abs(mean[trail] - truth).mean() > 25            # the plain mean keeps them
    img, _, kept, rej = stk.combine(stack, np.ones(n), method)
    sigma_mean = sigma / np.sqrt(n - 1)                       # what is left: noise of the other frames
    for where in (trail, cr):
        err = np.abs(img[where] - truth)
        assert err.mean() < 1.2 * sigma_mean and err.max() < 5 * sigma_mean
    assert rej[4] >= trail.sum() and rej[7] >= 40
    clean = ~trail
    clean[cr] = False
    assert (n - kept[clean]).mean() / n < 0.015                # and little else (pure noise: ~0.1% / ~0.8%)


@pytest.mark.parametrize("method", stk.METHODS)
def test_strips_identical_to_whole_array(method):
    rng = np.random.default_rng(4)
    stack = rng.normal(300, 8, (9, 53, 61)).astype(np.float32)
    stack[2, 5:20, 7:30] += 500
    stack[5, :, :9] = np.nan
    w = rng.uniform(0.3, 1.0, 9)
    whole = stk.combine(stack, w, method)
    parts = [stk.combine(stack[:, r0:r0 + 7], w, method) for r0 in range(0, 53, 7)]
    for k in range(3):
        assert np.array_equal(whole[k], np.concatenate([p[k] for p in parts]), equal_nan=True)
    assert np.array_equal(whole[3], np.sum([p[3] for p in parts], axis=0))


# --- the pipeline -------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def lights(tmp_path_factory):
    """8 frames: shifted and rotated, with different sky levels and transparency (scale)."""
    tmp = tmp_path_factory.mktemp("lights")
    rng = np.random.default_rng(7)
    xy, flux = stars_in_ref(rng, 70, SHAPE, flux=(3e3, 8e4))
    frames = []
    for i in range(8):
        m = frame_matrix(dx=rng.uniform(-6, 6), dy=rng.uniform(-6, 6), rot_deg=rng.uniform(-1.5, 1.5),
                         centre=(160, 120))
        sky, trans = 400.0 + 120 * i, 1.0 - 0.06 * i
        img = render(SHAPE, to_frame(m, xy), flux * trans, bg=sky, noise=6.0, rng=rng)
        frames.append(dict(path=save(tmp / f"M42_LIGHT_{i:03d}.fits", img, light_header(i)), sky=sky, trans=trans,
                           matrix=m))
    return dict(tmp=tmp, frames=frames, xy=xy, flux=flux)


def run(lights, tmp_path, **kw):
    opt = stk.StackOptions(workers=0, **kw)
    return stk.stack([f["path"] for f in lights["frames"]], tmp_path / "out.fits", opt)


def test_normalisation_equalises_background_and_transparency(lights, tmp_path):
    rec, img = run(lights, tmp_path, reference=str(lights["frames"][0]["path"]), method="average")
    ref = lights["frames"][0]
    assert rec["nframes"] == 8 and Path(rec["reference"]) == ref["path"]
    for f, e in zip(lights["frames"], rec["frames"]):
        assert e["registration"]["ok"]
        assert abs(e["scale"] - ref["trans"] / f["trans"]) < 0.01 * e["scale"]      # flux scale recovered
        assert abs(e["scale"] * f["sky"] + e["offset"] - ref["sky"]) < 1.0          # background matched
    bg = np.median(img)
    assert abs(bg - ref["sky"]) < 1.0
    # star fluxes in the stack match the reference frame's (the scale undid the transparency)
    from mosaic.core.registration import detect_stars
    s_stack = detect_stars(img)
    s_ref = detect_stars(read_fits(ref["path"])[0].astype(np.float32))
    from scipy.spatial import cKDTree
    d, j = cKDTree(s_ref.xy).query(s_stack.xy[:20])
    ratio = s_stack.flux[:20][d < 0.5] / s_ref.flux[j[d < 0.5]]
    assert abs(np.median(ratio) - 1.0) < 0.02
    # without normalisation the sky of the stack is the (weighted) mean sky, and the spread of the sky
    # levels hides outliers from the clipping: nothing is rejected
    rec2, img2 = run(lights, tmp_path, reference=str(ref["path"]), method="kappa-sigma", normalization="none",
                     weighting="none")
    assert abs(np.median(img2) - np.mean([f["sky"] for f in lights["frames"]])) < 2.0
    assert rec2["rejected_fraction"] == 0.0


def test_registered_stack_is_sharp_and_quieter(lights, tmp_path):
    rec, img = run(lights, tmp_path)
    from mosaic.core.registration import detect_stars
    best = min(rec["frames"], key=lambda e: e["hfr"])
    assert rec["reference"] == best["path"]                     # best HFR by default
    s = detect_stars(img)
    assert s.median_hfr < 1.15 * best["hfr"]                    # registration did not smear the stars
    from qhy178 import analysis
    noise_stack = analysis.background(img)[1]
    # inverse-variance weighted mean of the normalised frames (noise a_i * sigma_i): its noise is
    # 1 / sqrt(sum 1 / (a_i sigma_i)^2); the interpolation smooths the noise a little more
    expected = 1.0 / np.sqrt(sum(1.0 / (e["scale"] * e["noise"]) ** 2 for e in rec["frames"]))
    assert 0.8 * expected < noise_stack < 1.08 * expected, (noise_stack, expected)
    ref_noise = next(e["noise"] for e in rec["frames"] if e["path"] == rec["reference"])
    assert noise_stack < ref_noise / 2


def test_strip_size_does_not_change_the_result(lights, tmp_path):
    _, a = run(lights, tmp_path, strip_rows=7, method="winsorized")
    _, b = run(lights, tmp_path, strip_rows=SHAPE[0], method="winsorized")
    assert np.array_equal(a, b)


def test_output_and_provenance(lights, tmp_path):
    out = tmp_path / "stacks" / "m42.fits"
    rec, img = stk.stack([f["path"] for f in lights["frames"]], out, stk.StackOptions(workers=0))
    data, hdr = read_fits(out)
    assert data.dtype == np.float32 and np.array_equal(data, img)
    assert hdr["NCOMBINE"] == 8 and hdr["COMBMETH"] == "kappa-sigma" and hdr["STACKED"] is True
    assert hdr["IMCMB001"].startswith("M42_LIGHT_") and hdr["OBJECT"] == "M42" and hdr["CLIPKAPL"] == 3.0
    assert hdr["REFFRAME"] == rec["reference"].split("/")[-1] and hdr["TOTALEXP"] == 80.0
    wmap, whdr = read_fits(tmp_path / "stacks" / "m42_weights.fits")
    assert wmap.shape == SHAPE and whdr["STACKID"] == rec["id"]
    assert wmap.max() <= 8.0 + 1e-3 and wmap.min() > 0
    side = json.loads(out.with_suffix(".json").read_text())
    assert side["id"] == rec["id"] and len(side["frames"]) == 8
    assert all("weight" in f and "rejected_fraction" in f for f in side["frames"])
    assert not list((tmp_path / "stacks").glob(".mosaic-stack-*"))        # work files removed
    for f in lights["frames"]:                                            # raw files untouched
        assert read_fits(f["path"])[0].dtype == np.uint16


def test_frames_rejected_in_sessions_are_skipped(lights, tmp_path):
    from mosaic.core.library import Library as Sessions
    root = tmp_path / "root"
    paths = []
    for f in lights["frames"][:5]:
        dst = root / "2026-12-01" / "M42" / "LIGHT" / f["path"].name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(f["path"].read_bytes())
        paths.append(dst)
    lib = Sessions(root, workers=0)
    lib.scan()
    assert lib.set_decision([paths[2]], "reject") == 1
    rec, _ = stk.stack(paths, tmp_path / "s.fits", stk.StackOptions(workers=0), session_library=lib)
    assert rec["nframes"] == 4
    assert rec["skipped"] == [{"path": str(paths[2]), "reason": "rejected in Sessions"}]
    rec, _ = stk.stack(paths, tmp_path / "s.fits", stk.StackOptions(workers=0, include_rejected=True),
                       session_library=lib)
    assert rec["nframes"] == 5
    with pytest.raises(stk.StackError, match="rejected in Sessions"):
        stk.stack(paths, tmp_path / "s.fits", stk.StackOptions(workers=0, reference=str(paths[2])),
                  session_library=lib)
    lib.close()


def test_calibration_plan_is_applied(lights, tmp_path):
    """A master dark with a strong fixed pattern, added to every light, is removed by stacking."""
    rng = np.random.default_rng(9)
    pattern = 1000.0 + rng.normal(0, 40, SHAPE)
    pattern[rng.integers(0, SHAPE[0], 30), rng.integers(0, SHAPE[1], 30)] += 3000    # hot pixels
    storage = tmp_path / "storage"
    darks = [save(tmp_path / f"dark_{i}.fits", pattern + rng.normal(0, 2, SHAPE),
                  dict(light_header(i), FRAMETYP="DARK", OBJECT="")) for i in range(5)]
    lib = cal.Library(str(storage))
    mode = cal.mode_from_header(dict(light_header(), NAXIS1=SHAPE[1], NAXIS2=SHAPE[0]))
    out = lib.new_path("DARK", mode, 10.0)
    lib.register(cal.build_master("DARK", darks, out), root=out.parent)
    lights_cal = []
    for i, f in enumerate(lights["frames"][:5]):
        img = read_fits(f["path"])[0].astype(np.float64) + pattern
        lights_cal.append(save(tmp_path / "raw" / f"L_{i}.fits", img, light_header(i)))
    opt = dict(workers=0, method="average", reference=str(lights_cal[0]))
    rec, img = stk.stack(lights_cal, tmp_path / "c.fits", stk.StackOptions(**opt), calib_library=lib)
    assert all(e["calibration"] == "dark 10 s" for e in rec["frames"])
    rec0, img0 = stk.stack(lights_cal, tmp_path / "u.fits", stk.StackOptions(calibrate=False, **opt),
                           calib_library=lib)
    assert rec0["frames"][0]["calibration"] == "none"
    sky = lights["frames"][0]["sky"]
    assert abs(np.median(img) - sky) < 2.0 and abs(np.median(img0) - sky - 1000) < 5
    from qhy178 import analysis
    assert analysis.background(img)[1] < analysis.background(img0)[1] / 3     # the fixed pattern is gone


def test_unregistrable_frame_is_left_out_with_reason(lights, tmp_path):
    rng = np.random.default_rng(12)
    blank = save(tmp_path / "blank.fits", rng.normal(500, 6, SHAPE), light_header(9))
    paths = [f["path"] for f in lights["frames"][:4]] + [blank]
    rec, _ = stk.stack(paths, tmp_path / "x.fits", stk.StackOptions(workers=0))
    assert rec["nframes"] == 4
    assert rec["skipped"][0]["path"] == str(blank) and "too few stars" in rec["skipped"][0]["reason"]
    dark = save(tmp_path / "dark.fits", rng.normal(500, 6, SHAPE), dict(light_header(), FRAMETYP="DARK"))
    with pytest.raises(stk.StackError, match="DARK frame"):
        stk.stack(paths + [dark], tmp_path / "x.fits", stk.StackOptions(workers=0))
    small = save(tmp_path / "small.fits", rng.normal(500, 6, (100, 100)), light_header())
    with pytest.raises(stk.StackError, match="small.fits: width"):
        stk.stack(paths + [small], tmp_path / "x.fits", stk.StackOptions(workers=0))


def test_runner_in_worker_processes_and_cancel(lights, tmp_path):
    bus = Bus()
    events = []
    bus.subscribe("stack.*", lambda t, **d: events.append((t, d)))
    runner = stk.StackRunner(bus)
    paths = [f["path"] for f in lights["frames"]]
    runner.start(paths, tmp_path / "w.fits", stk.StackOptions(workers=2))
    assert runner.wait(120)
    states = [d["state"] for t, d in events if t == "stack.state"]
    assert states == ["running", "done"], events[-1]
    done = [d for t, d in events if t == "stack.state"][-1]
    assert done["record"]["nframes"] == 8 and done["image"].shape == SHAPE
    fr = [d["fraction"] for t, d in events if t == "stack.progress"]
    assert fr == sorted(fr) and fr[-1] == 1.0
    _, inline = stk.stack(paths, tmp_path / "i.fits", stk.StackOptions(workers=0))
    assert np.array_equal(done["image"], inline)                    # processes change nothing
    # cancel during the first stage
    events.clear()
    started = threading.Event()
    bus.subscribe("stack.progress", lambda t, **d: (started.set(), runner.cancel()))
    runner.start(paths, tmp_path / "c.fits", stk.StackOptions(workers=1))
    assert runner.wait(120)
    assert [d["state"] for t, d in events if t == "stack.state"] == ["running", "cancelled"]
    assert not (tmp_path / "c.fits").exists() and not list(tmp_path.glob(".mosaic-stack-*"))


def test_options_are_validated():
    with pytest.raises(stk.StackError):
        stk.StackOptions(method="mean").validate()
    with pytest.raises(stk.StackError):
        stk.StackOptions(kappa_low=0).validate()
    with pytest.raises(stk.StackError):
        stk.StackOptions(normalization="multiplicative").validate()

