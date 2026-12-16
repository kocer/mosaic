"""Planetary recording on the simulator (qhy178.sim.SimTransport rendering a planet) through
CameraDevice ownership: ROI around the planet, SER read back, timestamps, dropped frames,
stop, and the camera's stream API."""
import json
import time

import numpy as np
import pytest
from qhy178.camera import StreamError

import planetsim
from mosaic.core.camera import CameraBusy, CameraDevice
from mosaic.core.events import Bus
from mosaic.core.planetcapture import PlanetaryRecorder, RecordSettings, roi_for_planet
from mosaic.core.ser import SerReader

CENTRE = (1700.0, 900.0)


@pytest.fixture
def rig():
    bus = Bus()
    events = []
    bus.subscribe("*", lambda t, **d: events.append((t, d)))
    dev = CameraDevice(bus, transport_factory=lambda: planetsim.PlanetSimTransport(centre=CENTRE, radius=60.0))
    dev.connect()
    rec = PlanetaryRecorder(bus, dev)
    yield bus, dev, rec, events
    rec.stop()
    rec.wait(10)
    dev.disconnect(force=True)


def test_roi_for_planet_geometry():
    img = planetsim.render((300, 400), (250.0, 120.0), 30.0, 0.0, flattening=0.0)

    class G:
        x, y = 1000, 500

    class S:
        bin = 2

    class F:
        geom, settings = G, S
    roi, disc = roi_for_planet(img, F, margin=1.5, drift_px=16)
    x, y, w, h = roi
    # the centre in sensor pixels: origin + (image pixel + 0.5) * binning
    assert abs(x + w / 2 - (1000 + 250.5 * 2)) <= 3 and abs(y + h / 2 - (500 + 120.5 * 2)) <= 1
    assert x % 4 == 0 and w % 16 == 0 and w >= 1.5 * 2 * 30 * 2 + 32
    roi, _ = roi_for_planet(planetsim.render((100, 100), (5.0, 50.0), 20.0, 0.0), margin=2.0)
    assert roi[0] == 0                                      # clipped to the sensor
    assert roi_for_planet(np.full((50, 50), 8, np.float32)) is None


def test_record_end_to_end(rig, tmp_path):
    bus, dev, rec, events = rig
    roi, disc, frame, image = rec.snap_roi(exposure_ms=5.0, gain=20)
    assert roi is not None and dev.owner is None
    x, y, w, h = roi
    assert x <= CENTRE[0] - 60 and x + w >= CENTRE[0] + 60 and y <= CENTRE[1] - 60 and y + h >= CENTRE[1] + 60
    t0 = time.time()
    path = rec.start(RecordSettings(target="Jupiter", exposure_ms=5.0, gain=20, bits=8, roi=roi, frames=40,
                                    duration_s=None), tmp_path / "jup.ser")
    assert dev.owner.startswith("planetary:")
    with pytest.raises(CameraBusy):
        dev.acquire("sequence:99")                         # the recording holds the camera
    assert rec.wait(30)
    t1 = time.time()
    assert dev.owner is None
    states = [d["state"] for t, d in events if t == "planetary.record"]
    assert states == ["running", "done"]
    stats = rec.last
    assert stats["frames"] == 40 and stats["dropped"] == 0 and stats["sequence_gaps"] == 0
    assert stats["expected_frames"] is not None and stats["missing"] is not None
    r = SerReader(path)
    assert len(r) == 40 and (r.width, r.height) == (w, h) and r.bits == 8
    ts = r.timestamps
    assert ts is not None and (np.diff(ts) > 0).all() and t0 - 1 < ts[0] and ts[-1] < t1
    # frames arrive at the programmed frame period
    assert np.median(np.diff(ts)) == pytest.approx(stats["frame_period_s"], rel=0.2)
    side = json.loads((tmp_path / "jup.ser.json").read_text())
    assert side["target"] == "Jupiter" and side["ephemeris"]["planet"] == "Jupiter" and side["frames"] == 40
    assert any(t == "camera.frame" and d["source"] == "planetary" for t, d in events)
    # the video stacks: the planet is found in every frame
    from mosaic.core.planetary import PlanetaryOptions, process_ser
    res, img = process_ser(path, None, PlanetaryOptions(keep_percent=50, workers=0))
    assert res["kept"] == 20 and not res["rejected"] and res["target"] == "Jupiter"
    assert abs(res["disc"]["radius"] / 60.0 - 1) < 0.1


def test_stop_and_stream_ownership(rig, tmp_path):
    bus, dev, rec, events = rig
    rec.start(RecordSettings(target="Saturn", exposure_ms=2.0, roi=(1600, 800, 256, 200), duration_s=30.0),
              tmp_path / "sat.ser")
    deadline = time.monotonic() + 10
    while not any(t == "planetary.record_progress" for t, _ in events) and time.monotonic() < deadline:
        time.sleep(0.02)
    rec.stop()
    assert rec.wait(10)
    assert [d["state"] for t, d in events if t == "planetary.record"][-1] == "cancelled"
    r = SerReader(tmp_path / "sat.ser")
    assert len(r) == rec.last["frames"] > 0 and r.timestamps is not None and not r.recovered
    # the stream API: owner only, abort interrupts
    with pytest.raises(CameraBusy):
        dev.open_stream("nobody")
    dev.acquire("me")
    try:
        with dev.open_stream("me", roi=(1600, 800, 128, 64), exposure_us=1000.0, bits=8) as s:
            f = next(s)
            assert f.array().shape == (64, 128) and s.frames == 1
            assert dev.abort("me")
            with pytest.raises(StreamError):
                next(s)
        assert not dev.cam.streaming
    finally:
        dev.release("me")
    with pytest.raises(ValueError):
        RecordSettings(duration_s=None, frames=None).validate()
