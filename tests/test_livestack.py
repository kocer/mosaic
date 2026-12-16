"""Live stacking: end to end on the simulated camera through the Sequencer (the star field drifts
between frames), the per-pixel outlier guard, and frame rejections with reasons."""
import numpy as np
import pytest

from mosaic.core import calibration as cal
from mosaic.core.events import Bus
from mosaic.core.livestack import LiveStacker, LiveStackOptions
from mosaic.core.registration import detect_stars
from qhy178 import analysis
from qhy178.io import write_fits
from qhy178.sim import SimTransport
from starfield import render, stars_in_ref

ROI = (1208, 784, 640, 480)


class DriftSim(SimTransport):
    """The simulator with the whole star field moving by `step` px per rendered frame."""

    def __init__(self, step=(1.3, -0.8), **kw):
        super().__init__(**kw)
        self.step = np.asarray(step, float)

    def render(self, blank=False):
        if not blank:
            self._stars = self._stars + self.step
            self._field_cache = (None, None)
        return super().render(blank)


@pytest.fixture
def rig(tmp_path):
    from mosaic.core.camera import CameraDevice
    from mosaic.core.profile import Profile
    from mosaic.core.sequence import Sequencer
    from mosaic.core.storage import Storage
    bus = Bus()
    profile = Profile(storage_root=str(tmp_path / "frames"))
    dev = CameraDevice(bus, transport_factory=lambda: DriftSim(time_scale=0.05, n_stars=1500, seed=3))
    dev.connect()
    yield bus, dev, Sequencer(bus, dev, Storage(profile)), profile
    dev.disconnect()


def test_live_stack_follows_the_sequencer(rig):
    from mosaic.core.sequence import Sequence, Step
    bus, dev, seqr, profile = rig
    live = LiveStacker(bus, cal.Library(profile.storage_root))
    events, saved = [], []
    bus.subscribe("stack.live", lambda t, **d: events.append(d))
    bus.subscribe("sequence.saved", lambda t, path, **_: saved.append(path))
    live.set_enabled(True)
    seq = Sequence(target="M42", steps=[Step("LIGHT", count=6, exposure_s=0.5, gain=30, roi=ROI),
                                        Step("DARK", count=1, exposure_s=0.5, gain=30, roi=ROI)])
    seqr.start(seq)
    assert seqr.wait(60)
    assert live.wait_idle(60)
    assert len(events) == 6                                       # the DARK frame is not stacked
    last = events[-1]
    assert last["frames_used"] == 6 and last["frames_rejected"] == 0, last["rejected"]
    assert last["reference"] == saved[0] and last["image"].dtype == np.float32
    assert last["image"].shape == (480, 640) and last["total_exposure_s"] == pytest.approx(3.0, rel=1e-3)
    shifts = [e["last"]["registration"] for e in events[1:]]
    assert all("dx" in s for s in shifts)
    assert len(set(shifts)) == 5                                  # the field moved between frames
    from mosaic.core.fitsio import read_fits
    single = read_fits(saved[0])[0].astype(np.float32)
    s_one, s_stack = detect_stars(single), detect_stars(last["image"])
    assert s_stack.median_hfr < 1.15 * s_one.median_hfr            # registered, not smeared
    assert analysis.background(last["image"])[1] < analysis.background(single)[1] / 1.8
    # timing of one frame on this machine (not a hard limit: the test runs in parallel with others)
    assert max(e["last"]["ms"] for e in events) < 3000
    # a new sequence starts a new stack
    seqr.start(Sequence(target="M42", steps=[Step("LIGHT", count=2, exposure_s=0.5, gain=30, roi=ROI)]))
    assert seqr.wait(60) and live.wait_idle(60)
    assert events[-1]["frames_used"] == 2 and events[-1]["reference"] == saved[-2]
    live.set_enabled(False)
    seqr.start(Sequence(target="M42", steps=[Step("LIGHT", count=1, exposure_s=0.5, gain=30, roi=ROI)]))
    assert seqr.wait(60) and live.wait_idle(60)
    assert events[-1]["frames_used"] == 2                         # disabled: nothing added
    live.close()


def save(path, img, exposure=10.0):
    write_fits(path, np.clip(np.round(img), 0, 65535).astype(np.uint16),
               {"FRAMETYP": "LIGHT", "EXPTIME": exposure, "GAIN": 30, "OFFSET": 10, "BITDEPTH": 16})
    return str(path)


def test_guard_rejects_outlier_pixels_and_bad_frames(tmp_path):
    rng = np.random.default_rng(4)
    shape = (200, 260)
    xy, flux = stars_in_ref(rng, 50, shape, flux=(3e3, 5e4))
    bus = Bus()
    live = LiveStacker(bus, None, LiveStackOptions(guard_after=3))
    clean, shifts = [], []
    for i in range(6):
        shift = rng.uniform(-3, 3, 2)
        shifts.append(shift)
        img = render(shape, xy + shift, flux, bg=500, noise=6.0, rng=rng)
        if i == 4:
            img[100:103, :] += 3000                                # a satellite trail, after the guard started
        clean.append(live.add(save(tmp_path / f"l{i}.fits", img)))
    assert all(r["accepted"] for r in clean), [r["reason"] for r in clean]
    assert clean[4]["rejected_pixels"] >= 3 * 260 * 0.9
    stack = live.image
    sky = render(shape, xy + shifts[0], flux, bg=0)[100:103, 10:-10] < 3     # trail pixels away from stars
    assert sky.sum() > 500
    assert np.abs(stack[100:103, 10:-10][sky] - 500).max() < 15     # the trail is kept out (3000 / 5 frames otherwise)
    # bad frames are refused with a reason and do not change the stack
    blank = live.add(save(tmp_path / "blank.fits", rng.normal(500, 6, shape)))
    assert not blank["accepted"] and "too few stars" in blank["reason"]
    other = live.add(save(tmp_path / "small.fits", render((100, 100), xy[:20], flux[:20], bg=500, rng=rng)))
    assert not other["accepted"] and "differs" in other["reason"]
    blurred = live.add(save(tmp_path / "blur.fits", render(shape, xy, flux, sigma=4.0, bg=500, noise=6.0, rng=rng)))
    assert not blurred["accepted"] and "HFR" in blurred["reason"]
    assert np.array_equal(live.image, stack)
    assert live.frames_used == 6 and live.n_rejected == 3 and len(live.rejected) == 3
    live.reset()
    assert live.image is None and live.frames_used == 0
    live.close()
