"""Lucky imaging on a synthetic Jupiter (tests/planetsim.py): detection, quality ranking, global
and multi-point alignment, stacking, worker processes, events, sharpening and export.

Metrics (planetsim.compare_to_truth): the relative RMS residual against the noise-free,
undistorted, unblurred planet after sub-pixel registration and a linear gain/offset fit inside
0.9 of the disc radius (lower = closer to the truth: sharper, less noise, less geometric
distortion), and the relative sharpness (Laplacian energy over the disc / signal^2, divided by
the truth's: 1 = as sharp as the truth).
"""
import json

import cv2
import numpy as np
import pytest

import planetsim
from mosaic.core import planetary as P
from mosaic.core import sharpen
from mosaic.core.calibration import Cancelled
from mosaic.core.events import Bus
from mosaic.core.ser import SerReader

SIZE = (192, 192)
RADIUS = 50.0


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """200 frames, seeing blur 0.6..3 px, distortion field 1.5 px RMS, shifts 2.5 px, haze 0.7..1."""
    path = tmp_path_factory.mktemp("planet") / "jupiter.ser"
    info = planetsim.write_video(path, 200, np.random.default_rng(7), size=SIZE, radius=RADIUS, distortion_px=1.5)
    truth = planetsim.render(SIZE, info["centre"], RADIUS, 60.0, -1.5, 20.0)
    return path, info, truth


def test_detect_disc_noise_and_frame_edge():
    rng = np.random.default_rng(1)
    centre = (101.3, 87.6)
    img = planetsim.render((200, 220), centre, 45.0, 30.0, 0.0, 0.0, flattening=0.0)
    noisy = img + rng.normal(0, 12.0, img.shape).astype(np.float32)        # SNR ~ 15 per pixel
    d = P.detect_disc(noisy)
    assert d is not None and not d.touches_edge
    assert abs(d.cx - centre[0]) < 0.3 and abs(d.cy - centre[1]) < 0.3
    # cut by the left edge: the circle through the limb points that are not on the edge
    edge = planetsim.render((200, 220), (20.0, 90.0), 45.0, 30.0, 0.0, 0.0, flattening=0.0)
    edge += rng.normal(0, 4.0, edge.shape).astype(np.float32)
    d = P.detect_disc(edge)
    assert d.touches_edge
    assert abs(d.cx - 20.0) < 1.5 and abs(d.cy - 90.0) < 1.0 and abs(d.radius / 45.0 - 1) < 0.05
    assert P.detect_disc(rng.normal(10, 2, (100, 100)).astype(np.float32)) is None     # noise only
    # a large frame is searched binned: same answer
    big = planetsim.render((800, 900), (450.2, 380.7), 120.0, 30.0, 0.0, 0.0, flattening=0.0, supersample=1)
    d = P.detect_disc(big)
    assert abs(d.cx - 450.2) < 0.5 and abs(d.cy - 380.7) < 0.5 and abs(d.radius / 120 - 1) < 0.03


def test_quality_ranks_sharp_frames_first(video):
    path, info, _ = video
    sc = P.scan(path)
    blur = info["blur"]
    from scipy.stats import spearmanr
    assert spearmanr(sc.quality, blur).statistic < -0.95
    sharp, blurred = sc.quality[blur < 1.0], sc.quality[blur > 2.5]
    assert len(sharp) > 10 and len(blurred) > 10 and sharp.min() > blurred.max()
    # brightness (haze) does not change the metric
    img = SerReader(path)[0].astype(np.float32)
    d = P.detect_disc(img)
    darker = (img - d.background) * 0.5 + d.background
    assert P.frame_quality(darker, P.detect_disc(darker)) == pytest.approx(P.frame_quality(img, d), rel=0.05)


def _average_of_all(path):
    """The baseline: every frame centred on its disc centroid and averaged."""
    rd = SerReader(path)
    acc = np.zeros(SIZE)
    for i in range(len(rd)):
        f = rd[i].astype(np.float32)
        d = P.detect_disc(f)
        acc += P.cutout(f, d.cx, d.cy, SIZE[0])
    return (acc / len(rd)).astype(np.float32)


def test_stack_beats_the_average_of_all_frames(video, tmp_path):
    path, info, truth = video
    out = tmp_path / "stack.fits"
    rec, img = P.process_ser(path, out, P.PlanetaryOptions(keep_percent=20, workers=0, target="Jupiter"))
    assert rec["kept"] == 40 and rec["frames"] == 200 and rec["aps"] > 10 and not rec["rejected"]
    assert rec["uncovered_pixels"] == 0 and img.dtype == np.float32
    avg_rms, avg_sharp = planetsim.compare_to_truth(_average_of_all(path), truth)
    rms, sharp = planetsim.compare_to_truth(img, truth)
    best = SerReader(path)[int(np.argmin(info["blur"]))].astype(np.float32)
    best_rms, best_sharp = planetsim.compare_to_truth(best, truth)
    # measured: stack rms 0.012 sharpness 0.62; average 0.028 / 0.27; best single frame 0.052 / 0.85
    assert rms < 0.6 * avg_rms and sharp > 1.8 * avg_sharp
    assert rms < 0.5 * best_rms                     # 40 frames average the noise down
    from mosaic.core.fitsio import read_fits
    data, hdr = read_fits(out)
    assert np.array_equal(data, img) and hdr["OBJECT"] == "Jupiter" and hdr["NCOMBINE"] == 40
    ts = SerReader(path).timestamps
    t_mid = float(np.mean(ts[[f["index"] for f in rec["frames_used"]]]))
    from mosaic.core.derotation import header_time
    assert header_time(hdr) == pytest.approx(t_mid, abs=1e-3)       # DATE-AVG: the mean time of the kept frames
    side = json.loads(out.with_suffix(".json").read_text())
    assert side["kept"] == 40 and len(side["frames_used"]) == 40


def test_multi_point_alignment_beats_global(video):
    path, _, truth = video
    _, glob = P.process_ser(path, None, P.PlanetaryOptions(keep_percent=25, ap_size=0, workers=0))
    rec, mp = P.process_ser(path, None, P.PlanetaryOptions(keep_percent=25, ap_size=32, workers=0))
    g_rms, g_sharp = planetsim.compare_to_truth(glob, truth)
    m_rms, m_sharp = planetsim.compare_to_truth(mp, truth)
    # measured: global 0.018 / 0.44, multi-point 0.012 / 0.64
    assert rec["aps"] > 20
    assert m_rms < 0.8 * g_rms and m_sharp > 1.25 * g_sharp


def test_workers_sigma_clip_and_rejects(tmp_path):
    """Spawned worker processes give the same stack as inline; sigma clipping removes a streak
    that a plain mean keeps; frames without the planet (cloud) are rejected with a reason."""
    from qhy178.io import SerWriter

    def write(path, frames):
        with SerWriter(path, 128, 128, 8) as w:
            for i, f in enumerate(frames):
                w.write(f, 1.8e9 + i * 0.02)
    clean_path, streak_path = tmp_path / "clean.ser", tmp_path / "streak.ser"
    planetsim.write_video(clean_path, 60, np.random.default_rng(3), size=(128, 128), radius=30.0,
                          distortion_px=0.5)
    rd = SerReader(clean_path)
    frames = np.array(rd.frames(0, len(rd)))
    rd.close()
    frames[5] = 8                                         # a cloud: no planet
    frames[9] = (frames[9] * 0.2).astype(np.uint8)        # thin cloud: too dark
    write(clean_path, frames)
    frames[10:50:4, 25, 5:40] = 255                       # a short streak beside the planet in 10 frames
    write(streak_path, frames)
    opt = dict(keep_percent=100, ap_size=0, chunk=8)
    rec0, inline = P.process_ser(streak_path, None, P.PlanetaryOptions(workers=0, **opt))
    assert set(rec0["rejected"]) == {"5", "9"} and "no planet" in rec0["rejected"]["5"]
    assert "cloud" in rec0["rejected"]["9"] and rec0["kept"] == 58
    _, spawned = P.process_ser(streak_path, None, P.PlanetaryOptions(workers=2, **opt))
    np.testing.assert_allclose(spawned, inline, atol=1e-3)
    rec2, clipped = P.process_ser(streak_path, None, P.PlanetaryOptions(workers=0, sigma_clip=True, kappa=2.5, **opt))
    _, clean = P.process_ser(clean_path, None, P.PlanetaryOptions(workers=0, sigma_clip=True, kappa=2.5, **opt))
    _, clean_mean = P.process_ser(clean_path, None, P.PlanetaryOptions(workers=0, **opt))
    assert rec2["clipped_values"] > 0
    assert np.abs(inline - clean_mean).max() > 8          # the streak shows in the plain mean
    assert np.abs(clipped - clean).max() < 2.5            # gone after clipping (noise of the frames left out)


def test_runner_events_and_cancel(video, tmp_path):
    path, _, _ = video
    bus = Bus()
    seen = []
    bus.subscribe("planetary.*", lambda t, **d: seen.append((t, d)))
    r = P.PlanetaryRunner(bus)
    r.start(path, tmp_path / "s.fits", P.PlanetaryOptions(keep_percent=10, workers=0, chunk=16))
    assert r.wait(60)
    states = [d["state"] for t, d in seen if t == "planetary.state"]
    assert states == ["running", "done"] and r.last[0]["kept"] == 20
    fractions = [d["fraction"] for t, d in seen if t == "planetary.progress"]
    assert fractions and fractions == sorted(fractions) and 0 <= fractions[0] and fractions[-1] == 1.0
    seen.clear()
    r.start(path, None, P.PlanetaryOptions(workers=0, chunk=4))
    r.cancel()
    assert r.wait(60)
    assert [d["state"] for t, d in seen if t == "planetary.state"][-1] == "cancelled"
    with pytest.raises(Cancelled):
        P.process_ser(path, None, P.PlanetaryOptions(workers=0), cancelled=lambda: True)
    with pytest.raises(P.PlanetaryError):
        P.PlanetaryOptions(keep_percent=0).validate()


# --- sharpening ----------------------------------------------------------------------------------------
def test_wavelets_and_richardson_lucy():
    truth = planetsim.render((160, 160), (79.5, 79.5), 60.0, 100.0)
    rng = np.random.default_rng(2)
    blurred = cv2.GaussianBlur(truth, (0, 0), 1.6) + rng.normal(0, 0.3, truth.shape).astype(np.float32)
    layers, residual = sharpen.atrous(blurred)
    np.testing.assert_allclose(sum(layers) + residual, blurred, atol=1e-3)     # exact reconstruction
    assert np.array_equal(sharpen.sharpen(blurred, sharpen.SharpenSettings()), blurred.astype(np.float32))
    base_rms, base_sharp = planetsim.compare_to_truth(blurred, truth)
    wav = sharpen.sharpen(blurred, sharpen.SharpenSettings(gains=[3.0, 2.0, 1.0, 1.0, 1.0, 1.0],
                                                           denoise=[1.0, 0, 0, 0, 0, 0]))
    w_rms, w_sharp = planetsim.compare_to_truth(wav, truth)
    assert w_sharp > 1.5 * base_sharp and w_rms < base_rms
    rl = sharpen.sharpen(blurred, sharpen.SharpenSettings(rl_iterations=10, rl_sigma=1.6))
    r_rms, r_sharp = planetsim.compare_to_truth(rl, truth)
    # measured: blurred 0.013 / 0.39, wavelets 0.007 / 0.84, Richardson-Lucy 0.0045 / 0.92
    assert r_rms < 0.5 * base_rms and r_sharp > 2 * base_sharp
    # denoising a layer lowers its noise
    noisy = truth + rng.normal(0, 5.0, truth.shape).astype(np.float32)
    d = sharpen.sharpen(noisy, sharpen.SharpenSettings(denoise=[3.0, 2.0, 0, 0, 0, 0]))
    sky = (slice(0, 15), slice(0, 15))
    assert d[sky].std() < 0.6 * noisy[sky].std()
    with pytest.raises(ValueError):
        sharpen.SharpenSettings(gains=[1.0], denoise=[0.0, 0.0]).validate()


def test_save_fits_png_tiff(tmp_path):
    img = planetsim.render((64, 96), (47.5, 31.5), 20.0, 0.0)
    from mosaic.core.fitsio import read_fits
    sharpen.save(img, tmp_path / "a.fits", {"OBJECT": "Jupiter"})
    back, hdr = read_fits(tmp_path / "a.fits")
    assert back.dtype.kind == "f" and np.array_equal(back, img) and hdr["OBJECT"] == "Jupiter"
    for ext in (".png", ".tif"):
        sharpen.save(img, tmp_path / f"a{ext}")
        im16 = cv2.imread(str(tmp_path / f"a{ext}"), cv2.IMREAD_UNCHANGED)
        assert im16.dtype == np.uint16 and im16.shape == (64, 96) and im16.max() > 60000 and im16.min() == 0
    with pytest.raises(ValueError):
        sharpen.save(img, tmp_path / "a.jpg")
