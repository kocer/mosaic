"""Session library (Qt-free): scan, header cache, metrics, grading, decisions, sequencer follow-up."""
import datetime as dt
import os
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erf

from mosaic.core import library as lib
from mosaic.core.events import Bus
from mosaic.core.library import GradingParams, Library, grade, measure_image
from qhy178.io import write_fits

NIGHT, TARGET = "2026-12-15", "M42"
H, W, N_STARS = 400, 600, 40
SIGMA = 1.3                     # PSF sigma of the good frames (px)
T0 = dt.datetime(2026, 12, 15, 20, 0, tzinfo=dt.timezone.utc)


def _profile(n, c, s):
    """Fraction of a unit 1-D Gaussian (centre c, sigma s) in each of n pixels."""
    edges = (np.arange(n + 1) - 0.5 - c) / (np.sqrt(2) * s)
    return 0.5 * np.diff(erf(edges))


def star_field(sigma_x=SIGMA, sigma_y=None, bg=1000.0, noise=20.0, flux_scale=1.0, seed=0):
    """uint16 frame with N_STARS pixel-integrated Gaussian stars on a noisy background.
    Star positions and fluxes are the same in every frame (seed 42); the noise follows `seed`."""
    sigma_y = sigma_x if sigma_y is None else sigma_y
    pos = np.random.default_rng(42)
    xs, ys, fluxes = [], [], []
    while len(xs) < N_STARS:
        x, y = pos.uniform(25, W - 25), pos.uniform(25, H - 25)
        if all((x - a) ** 2 + (y - b) ** 2 > 30 ** 2 for a, b in zip(xs, ys)):
            xs.append(x)
            ys.append(y)
    fluxes = 10 ** pos.uniform(4.3, 5.3, N_STARS) * flux_scale
    img = np.full((H, W), bg)
    for x, y, f in zip(xs, ys, fluxes):
        x0, y0 = int(x) - 15, int(y) - 15
        img[y0:y0 + 31, x0:x0 + 31] += f * np.outer(_profile(31, y - y0, sigma_y), _profile(31, x - x0, sigma_x))
    img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(np.round(img), 0, 65535).astype(np.uint16)


def write_frame(root, img, i, target=TARGET, ftype="LIGHT", night=NIGHT):
    folder = root / night / target / ftype
    folder.mkdir(parents=True, exist_ok=True)
    when = T0 + dt.timedelta(minutes=i)
    hdr = {"DATE-OBS": when.strftime("%Y-%m-%dT%H:%M:%S.%f"), "EXPTIME": 30.0, "GAIN": 20, "OFFSET": 10,
           "IMAGETYP": "Light Frame" if ftype == "LIGHT" else "Dark Frame", "FRAMETYP": ftype}
    if ftype == "LIGHT":
        hdr["OBJECT"] = target
    path = folder / f"{target}_{ftype}_30s_g20_{i + 1:04d}.fits"
    write_fits(path, img, hdr)
    return path


BLURRED, JUMP, CLOUDY = 4, 7, 8


@pytest.fixture
def lib_root(tmp_path):
    """10 lights (one blurred, one with a background jump, one through clouds), 2 darks and a
    truncated light of another target."""
    root = tmp_path / "frames"
    lights = []
    for i in range(10):
        kw = dict(seed=i)
        if i == BLURRED:
            kw["sigma_x"] = 2.6
        elif i == JUMP:
            kw["bg"] = 1600.0
        elif i == CLOUDY:
            kw["flux_scale"] = 0.01
        lights.append(write_frame(root, star_field(**kw), i))
    for i in range(2):
        rng = np.random.default_rng(100 + i)
        write_frame(root, rng.normal(800, 10, (H, W)).astype(np.uint16), i, target="calibration", ftype="DARK")
    bad = write_frame(root, star_field(), 0, target="NGC7000")
    bad.write_bytes(bad.read_bytes()[:2880 * 2 + 1000])       # cut inside the data
    return root, lights, bad


def all_files(root):
    return sorted(str(p) for p in root.rglob("*") if p.is_file() and not p.name.startswith(".mosaic-library"))


def test_scan_model_and_header_cache(lib_root, monkeypatch):
    root, lights, bad = lib_root
    before = all_files(root)
    L = Library(root, workers=0)
    st = L.scan()
    assert (st.files, st.read, st.reused, st.errors) == (13, 13, 0, 1)
    assert L.groups() == {(NIGHT, "M42", "LIGHT"): (10, 0), (NIGHT, "calibration", "DARK"): (2, 0),
                          (NIGHT, "NGC7000", "LIGHT"): (1, 1)}
    fs = L.frames(NIGHT, "M42", "LIGHT")
    assert [f.path for f in fs] == [str(p) for p in lights]        # sorted by DATE-OBS
    f0 = fs[0]
    assert f0.exposure_s == 30.0 and f0.gain == 20 and f0.header["OBJECT"] == "M42"
    assert f0.header["NAXIS1"] == W and f0.time == T0.timestamp()
    assert f0.metrics is None                                       # metrics are lazy
    b = L.frame(bad)
    assert b.error.startswith("truncated") and b.rejected and "unreadable" in b.flags[0]
    assert L.cache_path.exists()
    L.close()

    # a second scan (new Library: nothing in memory) reads no header: only stat() per file
    calls = []
    real = lib.read_fits_header
    monkeypatch.setattr(lib, "read_fits_header", lambda p: calls.append(p) or real(p))
    L2 = Library(root, workers=0)
    st2 = L2.scan()
    assert (st2.files, st2.read, st2.reused) == (13, 0, 13) and calls == []
    assert L2.frame(bad).error.startswith("truncated")
    # a changed file is re-read, a deleted one leaves the cache
    os.utime(lights[0], ns=(time.time_ns(), time.time_ns()))
    keep = lights[1].read_bytes()
    lights[1].unlink()
    st3 = L2.scan()
    assert (st3.read, st3.removed, st3.files) == (1, 1, 12) and calls == [str(lights[0])]
    lights[1].write_bytes(keep)
    L2.close()
    assert all_files(root) == before


def test_scan_speed_thousand_files(tmp_path):
    """Re-scan of 1000 unchanged files must not read them; timings are printed (pytest -s)."""
    root = tmp_path / "frames"
    img = np.zeros((64, 64), np.uint16)
    folder = root / NIGHT / "T" / "LIGHT"
    folder.mkdir(parents=True)
    for i in range(1000):
        write_fits(folder / f"T_{i:04d}.fits", img, {"DATE-OBS": "2026-12-15T20:00:00.000000", "EXPTIME": 1.0})
    L = Library(root, workers=0)
    t = time.perf_counter()
    st1 = L.scan()
    t1 = time.perf_counter() - t
    L.close()
    L = Library(root, workers=0)
    t = time.perf_counter()
    st2 = L.scan()
    t2 = time.perf_counter() - t
    L.close()
    print(f"\nscan 1000 files: first {t1 * 1000:.0f} ms ({st1.read} headers read), "
          f"second {t2 * 1000:.0f} ms ({st2.read} read, {st2.reused} from cache)")
    assert st1.read == 1000 and st2.read == 0 and st2.reused == 1000


def test_metrics_within_tolerance(lib_root):
    root, lights, _ = lib_root
    L = Library(root, workers=0)
    L.scan()
    m = L.ensure_metrics(lights[0])
    assert abs(m["bg"] - 1000) < 5 and abs(m["noise"] - 20) < 2
    assert abs(m["fwhm"] - 2.3548 * SIGMA) < 0.1 * 2.3548 * SIGMA
    assert abs(m["hfr"] - 1.1774 * SIGMA) < 0.1 * 1.1774 * SIGMA      # HFR = FWHM / 2 for a Gaussian
    assert N_STARS - 2 <= m["stars"] <= N_STARS and m["measured"] == lib.STARS_MEASURED
    assert m["ecc"] < 0.25
    mb = L.ensure_metrics(lights[BLURRED])
    assert abs(mb["hfr"] - 1.1774 * 2.6) < 0.1 * 1.1774 * 2.6
    assert L.ensure_metrics(lights[CLOUDY])["stars"] < N_STARS / 2
    assert abs(L.ensure_metrics(lights[JUMP])["bg"] - 1600) < 5
    L.close()


@pytest.mark.parametrize("sx,sy", [(2.0, 1.4), (1.5, 2.5), (1.6, 1.6)])
def test_eccentricity(sx, sy):
    m = measure_image(star_field(sigma_x=sx, sigma_y=sy))
    want = np.sqrt(1 - (min(sx, sy) / max(sx, sy)) ** 2)
    assert abs(m["ecc"] - want) < (0.05 if want > 0.3 else 0.2), (m["ecc"], want)


def test_grading_flags_and_decisions(lib_root):
    root, lights, bad = lib_root
    bus = Bus()
    progress = []
    bus.subscribe("library.progress", lambda t, **d: progress.append(d))
    L = Library(root, bus=bus, workers=2)              # worker processes (spawn)
    L.scan()
    assert L.measure() == 12                           # the truncated file is not measured
    assert L.wait_idle(120)
    assert progress[-1]["running"] is False and max(p["done"] for p in progress) == 12
    fs = {f.path: f for f in L.frames(NIGHT, "M42", "LIGHT")}
    flagged = {i: fs[str(p)].flags for i, p in enumerate(lights) if fs[str(p)].flags}
    assert set(flagged) == {BLURRED, JUMP, CLOUDY}, flagged
    assert flagged[BLURRED][0].startswith("HFR") and len(flagged[BLURRED]) == 1
    assert flagged[JUMP][0].startswith("background") and len(flagged[JUMP]) == 1
    assert any("stars <" in r for r in flagged[CLOUDY])
    assert all(not f.flags for f in L.frames(NIGHT, "calibration", "DARK"))
    assert L.groups()[(NIGHT, "M42", "LIGHT")] == (10, 3)

    # the user overrides: accept the blurred one, reject a good one; persisted in the cache
    L.set_decision([lights[BLURRED]], "accept")
    L.set_decision([lights[0]], "reject")
    assert not L.frame(lights[BLURRED]).rejected and L.frame(lights[0]).rejected
    assert L.frame(lights[0]).status == "rejected" and L.frame(lights[JUMP]).status == "flagged"
    with pytest.raises(ValueError):
        L.set_decision([lights[0]], "maybe")
    L.close()
    L2 = Library(root, workers=0)
    L2.scan()
    f = L2.frame(lights[0])
    assert f.decision == "reject" and f.metrics is not None      # metrics come from the cache too
    assert L2.frame(lights[BLURRED]).decision == "accept" and L2.measure() == 0
    L2.set_decision([lights[0]], None)
    assert not L2.frame(lights[0]).rejected
    L2.close()
    assert all(Path(p).exists() for p in lights + [bad])


def test_grade_needs_enough_frames():
    class F:
        def __init__(self, i, hfr):
            self.path, self.frame_type, self.error = f"f{i}", "LIGHT", None
            self.metrics = {"hfr": hfr, "stars": 50, "bg": 1000.0, "noise": 20.0, "ecc": 0.2}
    few = [F(i, 2.0) for i in range(3)] + [F(9, 9.0)]
    assert not any(grade(few).values())                      # 4 < min_frames
    many = [F(i, 2.0 + 0.01 * i) for i in range(8)] + [F(9, 9.0)]
    out = grade(many, GradingParams(k=3))
    assert [p for p, r in out.items() if r] == ["f9"]
    assert not any(grade(many, GradingParams(k=1000)).values())


def test_follows_sequencer(tmp_path):
    from mosaic.core.camera import CameraDevice
    from mosaic.core.profile import Profile
    from mosaic.core.sequence import Sequence, Sequencer, Step
    from mosaic.core.storage import Storage
    from qhy178.sim import SimTransport

    bus = Bus()
    changed = []
    bus.subscribe("library.changed", lambda t, **d: changed.append(d))
    root = tmp_path / "frames"
    L = Library(root, bus=bus, workers=0)
    L.scan()                                            # root does not exist yet: empty, no cache
    assert len(L) == 0 and not L.cache_path.exists()
    L.attach()
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.2))
    dev.connect()
    try:
        seqr = Sequencer(bus, dev, Storage(Profile(storage_root=str(root))))
        seqr.start(Sequence(target="M 42", steps=[Step("LIGHT", count=3, exposure_s=1.0, gain=20)]))
        assert seqr.wait(30)
    finally:
        dev.disconnect()
    assert L.wait_idle(60)
    fs = L.frames()
    assert len(fs) == 3 and {f.key for f in fs} == {(fs[0].night, "M_42", "LIGHT")}
    assert all(f.metrics and f.metrics["stars"] > 0 and f.metrics["hfr"] for f in fs)
    assert [d["reason"] for d in changed].count("added") == 3
    assert [d["reason"] for d in changed].count("metrics") == 3
    L.close()


def test_measure_priority(lib_root):
    """measure(first=True) (the group the user looks at) overtakes frames queued before it."""
    root, lights, _ = lib_root
    bus = Bus()
    order = []
    bus.subscribe("library.changed", lambda t, paths, reason: reason == "metrics" and order.extend(paths))
    L = Library(root, bus=bus, workers=0)
    L.scan()
    darks = [f.path for f in L.frames(NIGHT, "calibration", "DARK")]
    with L._lock:            # the worker cannot start measuring before both requests are queued
        L.measure([str(p) for p in lights])
        L.measure(darks, first=True)
    assert L.wait_idle(60)
    assert len(order) == 12 and set(order[1:3]) == set(darks)   # one light was already taken
    L.close()
