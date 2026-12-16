"""Core (Qt-free) tests on the simulated camera."""
import datetime as dt
import threading
import time

import pytest

from mosaic.core.camera import CameraBusy, CameraDevice
from mosaic.core.events import Bus
from mosaic.core.profile import Profile
from mosaic.core.sequence import Sequence, Sequencer, Step
from mosaic.core.storage import Storage, observing_night, safe_name
from qhy178.sim import SimTransport


class Recorder:
    def __init__(self, bus):
        self.events = []
        self.cond = threading.Condition()
        bus.subscribe("*", self)

    def __call__(self, topic, **data):
        with self.cond:
            self.events.append((topic, data))
            self.cond.notify_all()

    def topics(self, prefix):
        return [d for t, d in self.events if t == prefix]

    def wait_for(self, topic, timeout=20.0, pred=lambda d: True):
        deadline = time.monotonic() + timeout
        with self.cond:
            while True:
                for t, d in self.events:
                    if t == topic and pred(d):
                        return d
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(topic)
                self.cond.wait(left)


@pytest.fixture
def rig(tmp_path):
    bus = Bus()
    rec = Recorder(bus)
    profile = Profile(storage_root=str(tmp_path), focal_length_mm=750, aperture_mm=150, observer="tester",
                      site_lat_deg=41.0, site_lon_deg=29.0)
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.2))
    dev.connect()
    yield bus, rec, profile, dev
    dev.disconnect()


def _read_header(path):
    b = path.read_bytes()
    cards = [b[i:i + 80].decode("latin-1") for i in range(0, 2880 * 4, 80)]
    out = {}
    for c in cards:
        if c.startswith("END "):
            break
        if c[8:10] == "= ":
            v = c[10:].lstrip()
            if v.startswith("'"):          # quoted string: '' is an escaped quote, ' ends it
                i, txt = 1, ""
                while i < len(v):
                    if v[i] == "'" and v[i + 1:i + 2] == "'":
                        txt, i = txt + "'", i + 2
                    elif v[i] == "'":
                        break
                    else:
                        txt, i = txt + v[i], i + 1
                out[c[:8].strip()] = txt.rstrip()
            else:
                out[c[:8].strip()] = v.split(" / ")[0].strip()
    return out


def test_sequence_saves_frames_with_headers(rig):
    bus, rec, profile, dev = rig
    seqr = Sequencer(bus, dev, Storage(profile))
    seq = Sequence(target="M 42 / Orion", steps=[
        Step("LIGHT", count=3, exposure_s=0.05, gain=20, bits=16, roi=(1000, 600, 320, 240)),
        Step("DARK", count=2, exposure_s=0.05, gain=20, bits=16, roi=(1000, 600, 320, 240)),
    ])
    seqr.start(seq)
    done = rec.wait_for("sequence.finished", timeout=30)
    assert done["completed"], done["message"]
    saved = rec.topics("sequence.saved")
    assert [s["frame_type"] for s in saved] == ["LIGHT"] * 3 + ["DARK"] * 2
    paths = [Path(s["path"]) for s in saved]
    assert all(p.exists() for p in paths)
    assert paths[0].parent.name == "LIGHT" and paths[0].parent.parent.name == "M_42_Orion"
    assert paths[3].parent.parent.name == "calibration"
    assert len({p.name for p in paths}) == 5
    h = _read_header(paths[0])
    assert h["IMAGETYP"] == "Light Frame" and h["OBJECT"] == "M 42 / Orion" and h["FOCALLEN"].startswith("750")
    assert h["NAXIS1"] == "320" and h["NAXIS2"] == "240" and h["GAIN"] == "20"
    assert _read_header(paths[3])["IMAGETYP"] == "Dark Frame"
    prog = rec.topics("sequence.progress")
    assert prog[-1]["frames_done"] == prog[-1]["frames_total"] == 5
    assert rec.topics("sequence.state")[-1]["state"] == "idle"
    assert dev.owner is None


def test_sequence_numbering_continues(rig, tmp_path):
    bus, rec, profile, dev = rig
    storage = Storage(profile)
    for _ in range(2):
        seqr = Sequencer(bus, dev, Storage(profile))
        seqr.start(Sequence(target="t", steps=[Step("LIGHT", count=2, exposure_s=0.02, roi=(1000, 600, 320, 240))]))
        assert seqr.wait(30)
    names = sorted(p.name for p in tmp_path.rglob("*.fits"))
    assert [n.rsplit("_", 1)[1] for n in names] == ["0001.fits", "0002.fits", "0003.fits", "0004.fits"]
    assert storage  # silence linters


def test_abort_interrupts_long_exposure(rig):
    bus, rec, profile, dev = rig
    seqr = Sequencer(bus, dev, Storage(profile))
    seqr.start(Sequence(target="t", steps=[Step("LIGHT", count=5, exposure_s=30)]))
    time.sleep(0.5)
    t0 = time.monotonic()
    seqr.abort()
    assert seqr.wait(10)
    assert time.monotonic() - t0 < 5
    done = rec.wait_for("sequence.finished")
    assert not done["completed"] and "aborted" in done["message"]
    assert dev.owner is None


def test_pause_resume(rig):
    bus, rec, profile, dev = rig
    seqr = Sequencer(bus, dev, Storage(profile))
    seqr.start(Sequence(target="t", steps=[Step("LIGHT", count=4, exposure_s=0.05, roi=(1000, 600, 320, 240))]))
    rec.wait_for("sequence.saved")
    seqr.pause()
    time.sleep(0.6)
    n_paused = len(rec.topics("sequence.saved"))
    time.sleep(0.6)
    assert len(rec.topics("sequence.saved")) <= n_paused + 1    # at most the frame in progress
    seqr.resume()
    assert rec.wait_for("sequence.finished", timeout=30)["completed"]
    assert len(rec.topics("sequence.saved")) == 4


def test_live_and_sequence_ownership(rig):
    bus, rec, profile, dev = rig
    dev.set(bits=8, roi=(1000, 600, 320, 240), exposure_us=5000)
    dev.start_live()
    rec.wait_for("camera.frame", pred=lambda d: d["source"] == "live")
    with pytest.raises(CameraBusy):
        dev.acquire("someone", preempt_live=False)
    seqr = Sequencer(bus, dev, Storage(profile))
    seqr.start(Sequence(target="t", steps=[Step("LIGHT", count=1, exposure_s=0.02, roi=(1000, 600, 320, 240))]))
    assert not dev.live                    # the sequence took the camera from live view
    assert rec.wait_for("sequence.finished", timeout=30)["completed"]
    assert rec.topics("live.state")[-1]["running"] is False


def test_validation():
    with pytest.raises(ValueError):
        Sequence(steps=[Step("LIGHT", count=1)]).validate()              # no target
    with pytest.raises(ValueError):
        Sequence(target="t", steps=[Step("LIGHT", gain=99)]).validate()
    with pytest.raises(ValueError):
        Sequence(target="t", steps=[Step("NOPE")]).validate()
    with pytest.raises(ValueError):
        Profile(name_template="{nope}").validate()
    s = Sequence(target="t", steps=[Step("LIGHT", count=2), Step("BIAS", count=3, exposure_s=1)])
    assert Sequence.from_json(s.to_json()) == s.validate()


def test_observing_night_and_names():
    tz = dt.timezone(dt.timedelta(hours=3))
    assert observing_night(dt.datetime(2026, 12, 17, 2, 30, tzinfo=tz)) == dt.date(2026, 12, 16)
    assert observing_night(dt.datetime(2026, 12, 16, 21, 0, tzinfo=tz)) == dt.date(2026, 12, 16)
    assert safe_name("M 42 / Orion") == "M_42_Orion" and safe_name("../..") == "untitled"


def test_profile_roundtrip(tmp_path):
    p = Profile(focal_length_mm=750, site_lat_deg=41.1)
    p.save(tmp_path / "p.json")
    assert Profile.load(tmp_path / "p.json") == p
    assert abs(p.pixel_scale_arcsec() - 0.66) < 0.01


from pathlib import Path  # noqa: E402  (used above in tests)
