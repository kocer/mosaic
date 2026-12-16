"""Calibration core: masters from synthetic frames with a known truth, validation, library
matching, applying, and building from frames the sequencer saved on the simulated camera."""
import datetime as dt
import json
import threading
import time

import numpy as np
import pytest

from mosaic.core import calibration as cal
from mosaic.core.fitsio import read_fits
from qhy178.io import write_fits

H, W = 48, 80
BIAS = 1000.0
READ_NOISE = 6.0
DARK_RATE = 40.0          # ADU/s
T0 = dt.datetime(2026, 12, 1, 20, 0, 0, tzinfo=dt.timezone.utc)


def header(kind, exposure=0.0001, gain=30, offset=10, bits=16, binning=1, x0=0, y0=0, when=T0):
    return {"EXPTIME": exposure, "GAIN": gain, "OFFSET": offset, "BITDEPTH": bits, "XBINNING": binning,
            "YBINNING": binning, "XORGSUBF": x0, "YORGSUBF": y0, "FRAMETYP": kind,
            "DATE-OBS": when.strftime("%Y-%m-%dT%H:%M:%S.%f")}


def save(path, img, hdr):
    write_fits(path, np.clip(np.round(img), 0, 65535).astype(np.uint16), hdr)
    return path


@pytest.fixture(scope="module")
def truth():
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:H, 0:W]
    bias = BIAS + rng.normal(0, 3, (H, W))                      # fixed pattern
    hot = np.zeros((H, W), bool)
    hot[rng.integers(0, H, 12), rng.integers(0, W, 12)] = True
    dark_rate = np.full((H, W), DARK_RATE)
    dark_rate[hot] = 3000.0
    r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / ((W / 2) ** 2 + (H / 2) ** 2)
    vignette = 1.0 - 0.4 * r2
    return dict(bias=bias, hot=hot, dark_rate=dark_rate, vignette=vignette, rng=rng)


def make_set(tmp, truth, kind, n, exposure, level=0.0, **hk):
    rng = truth["rng"]
    paths = []
    for i in range(n):
        img = truth["bias"] + truth["dark_rate"] * exposure + level * truth["vignette"]
        img = img + rng.normal(0, READ_NOISE, img.shape)
        if level:
            img = img + rng.normal(0, 1, img.shape) * np.sqrt(level * truth["vignette"])
        when = hk.pop("when", T0) if i == 0 else T0
        p = tmp / f"{kind.lower()}_{exposure:g}_{i:03d}.fits"
        paths.append(save(p, img, header(kind, exposure, when=when + dt.timedelta(seconds=i), **hk)))
    return paths


def test_bias_master_recovers_bias_and_rejects_outliers(tmp_path, truth):
    paths = make_set(tmp_path, truth, "BIAS", 15, 0.0001)
    img, hdr = read_fits(paths[3])                                # a cosmic ray in one frame
    img = img.copy()
    img[10, 20] = 60000
    write_fits(paths[3], img, {**header("BIAS"), "DATE-OBS": hdr["DATE-OBS"]})
    out = tmp_path / "mb.fits"
    rec = cal.build_master("BIAS", paths, out)
    m, mh = read_fits(out)
    assert m.dtype == np.float32 and m.shape == (H, W)
    err = m - truth["bias"]
    assert abs(err.mean()) < 0.5 and err.std() < 3 * READ_NOISE / np.sqrt(15)
    assert abs(m[10, 20] - truth["bias"][10, 20]) < 6                      # the outlier was clipped
    mean_only = cal.build_master("BIAS", paths, tmp_path / "mean.fits", cal.BuildOptions(kappa=1e9))
    assert mean_only["rejected_fraction"] == 0
    assert abs(read_fits(tmp_path / "mean.fits")[0][10, 20] - truth["bias"][10, 20]) > 3000
    assert mh["NCOMBINE"] == 15 and mh["COMBMETH"] == "sigma-clip" and mh["CLIPKAPP"] == 3.0
    assert mh["FRAMETYP"] == "BIAS" and mh["MASTER"] is True and mh["IMCMB001"] == paths[0].name
    assert mh["GAIN"] == 30 and mh["OFFSET"] == 10 and mh["BITDEPTH"] == 16
    side = json.loads(out.with_suffix(".json").read_text())
    assert side["sources"] == [str(p) for p in paths] and side["nframes"] == rec["nframes"] == 15


def test_dark_and_flat_masters_and_calibration_recover_truth(tmp_path, truth):
    bias_rec = cal.build_master("BIAS", make_set(tmp_path, truth, "BIAS", 15, 0.0001), tmp_path / "b.fits")
    dark_paths = make_set(tmp_path, truth, "DARK", 15, 10.0)
    cal.build_master("DARK", dark_paths, tmp_path / "d.fits")
    d, _ = read_fits(tmp_path / "d.fits")
    expect = truth["bias"] + truth["dark_rate"] * 10
    assert np.abs(d - expect)[~truth["hot"]].mean() < 2.5
    dbs = cal.build_master("DARK", dark_paths, tmp_path / "dbs.fits", bias=tmp_path / "b.fits")
    assert dbs["subtracted"] == {"type": "BIAS", "file": "b.fits"}
    d2, h2 = read_fits(tmp_path / "dbs.fits")
    assert abs(np.median(d2) - DARK_RATE * 10) < 1.5 and h2["CALSUB"] == "b.fits"

    flats = make_set(tmp_path, truth, "FLAT", 12, 0.5, level=20000)
    cal.build_master("FLAT", flats, tmp_path / "f.fits", bias=tmp_path / "b.fits")
    f, fh = read_fits(tmp_path / "f.fits")
    v = truth["vignette"]
    expect_flat = (v + truth["dark_rate"] * 0.5 / 20000) / np.median(v + truth["dark_rate"] * 0.5 / 20000)
    assert abs(np.median(f) - 1) < 1e-6 and 15000 < fh["FLATLEVL"] < 21000 and abs(fh["FLATNORM"] - 1) < 0.01
    assert np.abs(f / expect_flat - 1)[~truth["hot"]].max() < 0.01

    sky = 5000.0
    light = truth["bias"] + truth["dark_rate"] * 10 + sky * v
    out = cal.calibrate(light, dark=d, flat=f)
    assert out.dtype == np.float32
    flat_sky = sky * np.median(v)                              # what a flat-fielded sky must look like
    assert np.abs(out / flat_sky - 1)[~truth["hot"]].max() < 0.01
    out2 = cal.calibrate(light, dark=d2, bias=read_fits(tmp_path / "b.fits")[0], flat=f)
    assert np.abs(out2 / flat_sky - 1)[~truth["hot"]].max() < 0.01
    assert bias_rec["frames_start"] == T0.timestamp()


def test_hot_pixels_and_cosmetic_correction(tmp_path, truth):
    cal.build_master("DARK", make_set(tmp_path, truth, "DARK", 9, 10.0), tmp_path / "d.fits")
    d, _ = read_fits(tmp_path / "d.fits")
    hot = cal.hot_pixel_map(d, k=8)
    assert np.array_equal(hot, truth["hot"])
    img = np.full((H, W), 100.0, np.float32)
    img[hot] = 9000
    fixed = cal.cosmetic_correct(img, hot)
    assert np.allclose(fixed, 100) and img[hot].min() == 9000            # input untouched


def test_safe_flat_handles_zeros_and_negatives():
    flat = np.ones((4, 4), np.float32)
    flat[0, 0], flat[1, 1], flat[2, 2] = 0, -0.5, np.nan
    out = cal.calibrate(np.full((4, 4), 10, np.uint16), flat=flat)
    assert np.isfinite(out).all() and out[0, 0] == out[1, 1] == out[2, 2] == 10
    _, bad = cal.safe_flat(flat)
    assert bad.sum() == 3


@pytest.mark.parametrize("kind,method", [("BIAS", "sigma-clip"), ("FLAT", "sigma-clip"), ("DARK", "median")])
def test_strips_equal_whole_array(tmp_path, truth, kind, method):
    paths = make_set(tmp_path, truth, kind, 7, 0.5 if kind != "BIAS" else 0.0001, level=20000 if kind == "FLAT" else 0)
    outs = []
    for rows in (1, 5, H):
        rec = cal.build_master(kind, paths, tmp_path / f"m{rows}.fits", cal.BuildOptions(method=method, strip_rows=rows))
        outs.append(read_fits(tmp_path / f"m{rows}.fits")[0])
        assert rec["method"] == method
    assert np.array_equal(outs[0], outs[1]) and np.array_equal(outs[0], outs[2])
    # and the strip builder agrees with combining the whole stack in memory
    stack = np.stack([read_fits(p)[0].astype(np.float32) for p in paths])
    if kind == "FLAT":
        stack = np.stack([s * np.float32(1 / np.median(s)) for s in stack])
    whole = cal.combine_stack(stack, method)[0]
    if kind == "FLAT":
        whole = whole / np.float32(np.median(whole))
    assert np.array_equal(outs[0], whole)


def test_sigma_clip_matches_reference():
    rng = np.random.default_rng(3)
    stack = rng.normal(100, 5, (20, 6, 7)).astype(np.float32)
    stack[4, 2, 3] = 1000
    stack[9, 1, 1] = -500
    got, kept = cal.combine_stack(stack, kappa=2.5, iterations=10)
    for y in range(6):
        for x in range(7):                       # straightforward per-pixel reference
            v = stack[:, y, x].astype(np.float64)
            keep = np.ones(v.size, bool)
            for _ in range(10):
                c, s = np.median(v[keep]), v[keep].std()
                new = keep & (np.abs(v - c) <= 2.5 * s)
                if (new == keep).all():
                    break
                keep = new
            assert kept[y, x] == keep.sum()
            assert abs(got[y, x] - v[keep].mean()) < 1e-4
    assert kept[2, 3] < 20 and kept[1, 1] < 20


def test_validation_names_the_odd_file(tmp_path, truth):
    good = make_set(tmp_path, truth, "DARK", 4, 10.0)

    def odd(name, **hk):
        p = tmp_path / name
        save(p, truth["bias"], header("DARK", **{"exposure": 10.0, **hk}))
        return p
    cases = [(odd("g.fits", gain=20), "g.fits: gain is 20"), (odd("o.fits", offset=11), "o.fits: offset"),
             (odd("r.fits", x0=16), "r.fits: ROI x"), (odd("b.fits", binning=2), "b.fits: binning"),
             (odd("bits.fits", bits=8), "bits.fits: bit depth"), (odd("e.fits", exposure=10.2), "e.fits: exposure")]
    for p, msg in cases:
        with pytest.raises(cal.CalibrationError, match=msg.replace("(", r"\(")):
            cal.build_master("DARK", good + [p], tmp_path / "x.fits")
    small = tmp_path / "small.fits"
    write_fits(small, np.zeros((H, W - 16), np.uint16), header("DARK", 10.0))
    with pytest.raises(cal.CalibrationError, match="small.fits: width"):
        cal.build_master("DARK", good + [small], tmp_path / "x.fits")
    with pytest.raises(cal.CalibrationError, match="is a DARK frame, not BIAS"):
        cal.build_master("BIAS", good, tmp_path / "x.fits")
    ok = odd("e_ok.fits", exposure=10.05)                       # within 1%
    cal.build_master("DARK", good + [ok], tmp_path / "x.fits")
    with pytest.raises(cal.CalibrationError, match="already a master"):
        cal.build_master("DARK", good + [tmp_path / "x.fits"], tmp_path / "y.fits")
    assert not (tmp_path / "y.fits").exists()


def test_subtracted_master_must_fit(tmp_path, truth):
    bias = tmp_path / "b.fits"
    cal.build_master("BIAS", make_set(tmp_path, truth, "BIAS", 3, 0.0001), bias)
    other = tmp_path / "b20.fits"
    cal.build_master("BIAS", make_set(tmp_path, truth, "BIAS", 3, 0.0001, gain=20), other)
    df = tmp_path / "df.fits"
    cal.build_master("DARKFLAT", make_set(tmp_path, truth, "DARKFLAT", 3, 0.5), df)
    flats = make_set(tmp_path, truth, "FLAT", 3, 0.5, level=20000)
    with pytest.raises(cal.CalibrationError, match="b20.fits does not fit these frames: gain 20 != 30"):
        cal.build_master("FLAT", flats, tmp_path / "f.fits", bias=other)
    with pytest.raises(cal.CalibrationError, match="df.fits is not a master bias"):
        cal.build_master("FLAT", flats, tmp_path / "f.fits", bias=df)
    with pytest.raises(cal.CalibrationError, match="exposure"):
        cal.build_master("FLAT", make_set(tmp_path, truth, "FLAT", 3, 1.0, level=20000), tmp_path / "f.fits", dark=df)
    rec = cal.build_master("FLAT", flats, tmp_path / "f.fits", dark=df)
    assert rec["subtracted"] == {"type": "DARKFLAT", "file": "df.fits"}


def _rec(kind, exposure=10.0, gain=30, end=None, subtracted=None, **mode):
    m = dict(width=W, height=H, bits=16, bin=1, x0=0, y0=0, gain=gain, offset=10)
    m.update(mode)
    return {"id": f"{kind}{exposure}{gain}{end}{mode}", "type": kind, "file": "f.fits", **m, "exposure_s": exposure,
            "frames_end": end, "created": end, "subtracted": subtracted, "nframes": 5}


def test_library_matching(tmp_path):
    lib = cal.Library(tmp_path)
    lib.root.mkdir(parents=True)
    (lib.root / "f.fits").write_bytes(b"")
    now = T0.timestamp()
    for r in (_rec("DARK", 10.0, end=now - 3600), _rec("DARK", 10.0, end=now - 600), _rec("DARK", 5.0, end=now - 60),
              _rec("DARK", 10.0, gain=20, end=now), _rec("DARK", 20.0, end=now - 60, subtracted={"type": "BIAS"}),
              _rec("BIAS", 0.0001, end=now - 86400 * 30), _rec("FLAT", 1.0, end=now, x0=16)):
        lib.register(r)
    mode = cal.Mode(W, H, 16, 1, 0, 0, 30, 10)
    m = lib.match("DARK", mode, 10.05, now=now)
    assert m.best.record["frames_end"] == now - 600                     # most recent exact match
    reasons = {c.record["id"]: c.reasons for c in m.candidates if not c.ok}
    assert any("gain 20 != 30" in r for rs in reasons.values() for r in rs)
    assert any("exposure 5 s != 10.05 s" in r for rs in reasons.values() for r in rs)
    assert not m.best.warnings
    old = lib.match("DARK", mode, 10.0, now=now + 7 * 3600)
    assert any("h old" in w for w in old.best.warnings)
    assert lib.match("BIAS", mode, now=now).best.warnings == []          # no age limit for bias by default

    p = lib.plan(mode, 40.0, now=now)                                    # no 40 s dark, no scaling
    assert p.dark is None and p.bias is not None and "bias only" in " ".join(p.notes)
    assert p.flat is None and "x0 16 != 0" in p.matches["FLAT"].candidates[0].reasons[0]
    p = lib.plan(mode, 40.0, now=now, allow_dark_scaling=True)           # only the bias-subtracted one scales
    assert p.dark.record["exposure_s"] == 20.0 and p.dark.scale == 2.0 and p.bias is not None
    assert "bias + dark 20 s x2" in p.describe()
    p = lib.plan(mode, 10.0, now=now)
    assert p.dark.record["frames_end"] == now - 600 and p.bias is None   # raw dark contains the bias

    lib2 = cal.Library(tmp_path)                                         # index persisted
    assert len(lib2.entries()) == 7
    assert lib2.remove(lib2.entries()[0]["id"]) and len(cal.Library(tmp_path).entries()) == 6


def test_mode_from_settings_matches_saved_frames():
    from qhy178 import Settings
    m = cal.mode_from_settings(Settings(gain=12, offset=3, bits=8, bin=2, roi=(1216, 904, 640, 480)))
    assert m == cal.Mode(320, 240, 8, 2, 1216, 904, 12, 3)


# --- sequencer integration (simulated camera) ---------------------------------------------------
@pytest.fixture
def rig(tmp_path):
    from mosaic.core.camera import CameraDevice
    from mosaic.core.events import Bus
    from mosaic.core.profile import Profile
    from mosaic.core.sequence import Sequencer
    from mosaic.core.storage import Storage
    from qhy178.sim import SimTransport
    bus = Bus()
    profile = Profile(storage_root=str(tmp_path / "frames"))
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.05))
    dev.connect()
    yield bus, dev, Sequencer(bus, dev, Storage(profile)), profile
    dev.disconnect()


def test_step_tracker_and_builder_on_sequencer_frames(rig):
    from mosaic.core.sequence import Sequence, Step
    bus, dev, seq, profile = rig
    tracker = cal.StepTracker(bus)
    roi = (1376, 904, 320, 240)
    events = []
    done = threading.Event()
    bus.subscribe("calibration.*", lambda t, **d: (events.append((t, d)),
                                                   done.set() if t == "calibration.build" and d["state"] != "running"
                                                   else None))
    seq.start(Sequence(steps=[Step("BIAS", count=3, gain=20, roi=roi), Step("DARK", count=4, exposure_s=0.02, gain=20,
                                                                           roi=roi)]))
    assert seq.wait(60)
    assert [(s["kind"], len(s["paths"]), s["complete"]) for s in tracker.ready] == [("BIAS", 3, True), ("DARK", 4, True)]
    lib = cal.Library(profile.storage_root)
    builder = cal.MasterBuilder(bus, lib, use_process=False)
    for step in tracker.ready:
        done.clear()
        builder.start(step["kind"], step["paths"])
        assert done.wait(30) and builder.wait(5)
    states = [d["state"] for t, d in events if t == "calibration.build"]
    assert states == ["running", "done", "running", "done"], events
    entries = lib.entries()
    assert [e["type"] for e in entries] == ["BIAS", "DARK"] and all(e["gain"] == 20 for e in entries)
    assert (lib.root / "index.json").is_file() and str(lib.root).startswith(profile.storage_root)
    from qhy178 import Settings
    mode = cal.mode_from_settings(Settings(gain=20, roi=roi))
    plan = lib.plan(mode, 0.02)
    assert plan.dark is not None and plan.dark.record["nframes"] == 4
    img, hdr = read_fits(lib.path_of(plan.dark.record))
    assert img.shape == (240, 320) and hdr["XORGSUBF"] == 1376 and hdr["NCOMBINE"] == 4


def test_builder_in_worker_process_reports_memory_and_can_cancel(tmp_path, truth):
    from mosaic.core.events import Bus
    bus = Bus()
    lib = cal.Library(tmp_path / "root")
    out = []
    finished = threading.Event()
    bus.subscribe("calibration.build", lambda t, **d: (out.append(d), finished.set() if d["state"] != "running" else None))
    paths = make_set(tmp_path, truth, "BIAS", 5, 0.0001)
    b = cal.MasterBuilder(bus, lib)
    b.start("BIAS", paths, cal.BuildOptions(strip_rows=4))
    assert finished.wait(60) and b.wait(5)
    rec = out[-1]["record"]
    assert out[-1]["state"] == "done" and rec["peak_rss_mb"] > 0 and rec["peak_traced_mb"] >= 0
    assert lib.entries()[0]["id"] == rec["id"]
    finished.clear()
    b.start("BIAS", paths, cal.BuildOptions(strip_rows=1))
    with pytest.raises(RuntimeError, match="already"):
        b.start("BIAS", paths)
    b.cancel()
    assert finished.wait(60) and b.wait(5)
    assert out[-1]["state"] == "cancelled" and len(lib.entries()) == 1
    assert sorted(p.name for p in lib.root.iterdir()) == sorted([rec["file"], rec["file"][:-5] + ".json",
                                                                 "index.json"])          # nothing half-built left
    with pytest.raises(cal.Cancelled):
        cal.build_master("BIAS", paths, tmp_path / "c.fits", cancelled=lambda: True)
    assert not (tmp_path / "c.fits").exists()


def test_live_calibration_is_display_only(tmp_path, truth):
    from mosaic.core.events import Bus
    from qhy178 import Settings
    bus = Bus()
    lib = cal.Library(tmp_path)
    rec = cal.build_master("DARK", make_set(tmp_path, truth, "DARK", 5, 0.05, gain=30, offset=0),
                           lib.root / "d.fits")
    rec = dict(rec, width=320, height=240, x0=1376, y0=904)
    d = np.full((240, 320), 1000, np.float32)
    write_fits(lib.root / "d.fits", d, {})
    lib.register(rec)
    live = cal.LiveCalibration(bus, lib)
    got = threading.Event()
    seen = []
    bus.subscribe("calibration.frame", lambda t, **kw: (seen.append(kw), got.set()))

    class F:
        settings = Settings(gain=30, offset=0, exposure_us=50000, roi=(1376, 904, 320, 240))
        exposure_us = 50000
    raw = np.full((240, 320), 1500, np.uint16)
    bus.emit("camera.frame", frame=F(), image=raw, source="live")
    time.sleep(0.05)
    assert not seen                                   # disabled: nothing
    live.set_enabled(True)
    bus.emit("camera.frame", frame=F(), image=raw, source="sequence")
    bus.emit("camera.frame", frame=F(), image=raw, source="live")
    assert got.wait(5)
    assert len(seen) == 1 and seen[0]["applied"] and np.all(seen[0]["image"] == 500)
    assert raw.dtype == np.uint16 and np.all(raw == 1500)
    d[5, 7] = 60000                                  # a hot pixel in the dark: corrected when asked
    write_fits(lib.root / "d.fits", d, {})
    live.cosmetic_k = 5.0
    got.clear()
    bus.emit("camera.frame", frame=F(), image=raw, source="live")
    assert got.wait(5) and seen[-1]["image"][5, 7] == 500 and np.all(seen[-1]["image"] == 500)
    live.close()


def test_library_follows_root_and_recovers_index(tmp_path, truth):
    roots = [tmp_path / "a"]
    lib = cal.Library(lambda: roots[0])
    out = lib.new_path("BIAS", cal.Mode(W, H, 16, 1, 0, 0, 30, 10), 0.0001)
    rec = cal.build_master("BIAS", make_set(tmp_path, truth, "BIAS", 3, 0.0001), out)
    roots[0] = tmp_path / "b"                        # storage root moved while the master was built
    lib.register(rec, root=out.parent)
    assert lib.entries() == [] and not (tmp_path / "b" / "calibration").exists()
    roots[0] = tmp_path / "a"
    assert [e["id"] for e in lib.entries()] == [rec["id"]]
    (lib.root / "index.json").write_text('{"masters": null}')       # damaged index: rebuilt from sidecars
    assert [e["id"] for e in lib.reload()] == [rec["id"]]
    (lib.root / "index.json").unlink()
    assert [e["id"] for e in lib.reload()] == [rec["id"]]


def test_flats_of_mixed_exposure_get_no_darkflat(tmp_path, truth):
    lib = cal.Library(tmp_path / "root")
    df = cal.build_master("DARKFLAT", make_set(tmp_path, truth, "DARKFLAT", 3, 0.5), lib.root / "df.fits")
    lib.register(df)
    flats = make_set(tmp_path, truth, "FLAT", 2, 0.5, level=20000) + make_set(tmp_path, truth, "FLAT", 1, 1.0,
                                                                                level=20000)
    assert cal.auto_inputs(lib, "FLAT", flats[:2])[1] == str(lib.root / "df.fits")
    assert cal.auto_inputs(lib, "FLAT", flats)[1] is None
    with pytest.raises(cal.CalibrationError, match="flat_1_000.fits: exposure 1.0 s differs"):
        cal.build_master("FLAT", flats, tmp_path / "f.fits", dark=lib.root / "df.fits")


def test_live_calibration_rebuilds_after_library_change(tmp_path, truth):
    from mosaic.core.events import Bus
    from qhy178 import Settings
    bus = Bus()
    lib = cal.Library(tmp_path)
    live = cal.LiveCalibration(bus, lib)

    class F:
        settings = Settings(gain=30, offset=10, exposure_us=50000, roi=None)
        exposure_us = 50000
    assert live.calibrator_for(F())[0] is None
    gen = live._generation
    bus.emit("calibration.library", entries=[])     # e.g. a build finished while a plan was computed
    assert live._generation == gen + 1 and live._cache_key[-1] == gen
    live.close()
