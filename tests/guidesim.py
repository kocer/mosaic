"""A guiding bench: the sky simulator behind the simulated mount, both on a simulated clock.

Waiting (guide moves, settling) advances the clock instead of sleeping, and every exposure advances
it by `frame_s` before the picture is taken, so an hour of drift takes seconds and the results do
not depend on how busy the computer is."""
import datetime as dt
import threading
import time

import numpy as np

from mosaic.core import astro
from mosaic.core.camera import CameraDevice
from mosaic.core.events import Bus
from mosaic.core.guiding import Guider
from mosaic.core.mount import MountDevice, SimLX200Port
from mosaic.core.profile import Profile
from mosaic.core.sequence import Sequence, Sequencer, Step
from mosaic.core.skysim import Optics, SkySimTransport, tan_header
from mosaic.core.storage import Storage
from qhy178 import Settings

FIELD = (83.8221, -5.3911)              # M42
ROI = (1000, 600, 1024, 768)
ERRORS = dict(drift_arcsec_min=(2.0, 1.2), pe_arcsec=6.0, pe_period_s=480.0, dec_backlash_arcsec=12.0)


class SimClock:
    def __init__(self, t=1000.0):
        self.t, self._lock = t, threading.Lock()

    def now(self):
        return self.t

    def advance(self, s):
        with self._lock:
            self.t += s

    def wait(self, event, s):
        if not event.is_set():
            self.advance(s)
        return event.is_set()


class Bench:
    def __init__(self, tmp_path, catalogue, optics=None, clock=None, frame_s=3.0, planets=(), roi=ROI, mount=None,
                 field=FIELD, exposure_us=300_000, gain=30, bits=16):
        self.clock, self.frame_s = clock or SimClock(), frame_s
        self.bus, self.events = Bus(), []
        self.bus.subscribe("guide.*", lambda t, **d: self.events.append((t, d)))
        self.optics = optics or Optics(400.0)
        self.port = SimLX200Port(slew_deg_s=1000, clock=self.clock.now, **{**ERRORS, "seed": 1, **(mount or {})})
        self.mount = MountDevice(self.bus, poll_s=0.05, sim_port_factory=lambda: self.port, clock=self.clock)
        self.mount.connect(sim=True)
        self.goto(*field)
        self.sky = SkySimTransport(self.port, self.optics, catalogue=catalogue, planets=planets, time_scale=0.02)
        self.device = CameraDevice(self.bus, transport_factory=lambda: self.sky)
        self.device.connect(settings=Settings(exposure_us=exposure_us, gain=gain, roi=roi, bits=bits))
        self._expose, self.device.expose = self.device.expose, self._timed_expose
        self.profile = Profile(storage_root=str(tmp_path / "frames"), focal_length_mm=self.optics.focal_length_mm)
        self.sequencer = Sequencer(self.bus, self.device, Storage(self.profile))
        self.guider = Guider(self.bus, self.device, self.mount, self.sequencer, self.profile,
                             path=tmp_path / "guiding.json")
        self.guider.update(cal_exposure_s=exposure_us / 1e6)

    def _timed_expose(self, owner, **kw):
        if isinstance(self.clock, SimClock):
            self.clock.advance(self.frame_s)
        return self._expose(owner, **kw)

    def goto(self, ra, dec):
        self.mount.goto(ra, dec)
        while self.mount.is_slewing():
            self.clock.wait(threading.Event(), 0.1)

    def topic(self, name):
        return [d for t, d in list(self.events) if t == name]

    def states(self, source):
        return [d["state"] for d in self.topic("guide.state") if d["source"] == source]

    def expected_vectors(self, dec_deg=FIELD[1], rate=0.5):
        """What the calibration should find, from the simulated optics (px per second)."""
        o = self.optics
        h = tan_header(0, dec_deg, o.scale_arcsec, o.rotation_deg, 10, 10, o.mirrored)
        inv = np.linalg.inv([[h["CD1_1"], h["CD1_2"]], [h["CD2_1"], h["CD2_2"]]]) / 3600
        v = rate * 15.041
        return inv @ (-v * np.cos(np.radians(dec_deg)), 0), inv @ (0, -v)

    def sequence(self, frames, exposure_s=0.3, roi=ROI, bin=1):
        return Sequence(target="t", steps=[Step("LIGHT", frames, exposure_s, roi=roi, bin=bin)])

    def run(self, frames, timeout=120, **kw):
        self.sequencer.start(self.sequence(frames, **kw))
        assert self.sequencer.wait(timeout), "the sequence did not end"

    def offset_px(self, ref):
        """How far the telescope really points from J2000 `ref` = (ra, dec), in pixels."""
        return astro.separation_deg(*self.pointing(), *ref) * 3600 / self.optics.scale_arcsec

    def pointing(self):
        return astro.jnow_to_j2000(*self.port.true_radec(), dt.datetime.now(dt.timezone.utc))

    def close(self):
        self.guider.close()
        self.sequencer.abort()
        self.sequencer.wait(20)
        self.device.disconnect(force=True)
        self.mount.disconnect()


def wait_for(cond, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return bool(cond())
