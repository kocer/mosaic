"""Guiding: the mount's guide moves (pulses and host-timed) and their simulation, calibration, drift
correction and dithering of sequences, guiding on a stream, and the safety rules.

The simulated mount drifts, has periodic error and Dec backlash (guidesim.ERRORS) unless a test
says otherwise. Except where real time is the subject, everything runs on a simulated clock."""
import dataclasses
import json
import math
import threading
import time

import numpy as np
import pytest

from mosaic.core.events import Bus
from mosaic.core.guidecal import (Calibration, Calibrator, CentroidMeasurer, GuideAborted, GuideError, LostTarget,
                                  fit_dec)
from mosaic.core.guiding import AxisController, Guider, GuideSettings, Watchdog
from mosaic.core.mount import LX200, MountBusy, MountDevice, SimLX200Port
from mosaic.core.planetcapture import PlanetaryRecorder, RecordSettings
from mosaic.core.sequence import Sequencer
from mosaic.core.skysim import Optics, SkyPlanet, StarCatalogue

from guidesim import Bench, SimClock, wait_for

catalogue = StarCatalogue()
needs_index = pytest.mark.skipif(not catalogue.available(), reason=catalogue.why_unavailable())
RATE = 0.5 * 15.041                      # "/s


@pytest.fixture
def bench(tmp_path):
    made = []

    def make(**kw):
        made.append(Bench(tmp_path / str(len(made)), catalogue, **kw))
        return made[-1]
    yield make
    for b in made:
        b.close()


def true_calibration(b, **kw):
    ra, dec = b.expected_vectors()
    return Calibration(tuple(ra), tuple(dec), dec_deg=-5.4, method=b.guider.settings.method, **kw)


def angle_between(a, b):
    return math.degrees(math.acos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


# --- mount -------------------------------------------------------------------------------------------------
@pytest.fixture
def mount():
    clock = SimClock()
    port = SimLX200Port(slew_deg_s=3.0, clock=clock.now, dec_backlash_arcsec=5.0)
    m = MountDevice(Bus(), poll_s=1000, sim_port_factory=lambda: port, clock=clock)
    m.connect(sim=True)
    port.ra, port.dec = 40.0, 60.0
    yield m
    m.disconnect()


@pytest.mark.parametrize("method", ["pulse", "timed"])
def test_guide_moves_the_true_pointing_with_backlash(mount, method):
    port, mount.guide_method = mount.port, method
    mount.acquire("g")
    ra0, dec0 = port.true_radec()
    assert mount.guide("g", 2000, 0)
    ra1, dec1 = port.true_radec()
    assert (ra1 - ra0) * 3600 == pytest.approx(2 * RATE, abs=0.01) and dec1 == dec0       # degrees of the RA axis
    assert mount.guide("g", -1000, 2000)                                 # both axes; the play takes 5"
    ra2, dec2 = port.true_radec()
    assert (ra2 - ra1) * 3600 == pytest.approx(-RATE, abs=0.01)
    assert (dec2 - dec1) * 3600 == pytest.approx(2 * RATE - 5.0, abs=0.01)
    mount.guide("g", 0, 1000)                                            # same way: no play
    assert (port.true_radec()[1] - dec2) * 3600 == pytest.approx(RATE, abs=0.01)
    sent = [c for c in port.log if c.startswith((":M", ":R", ":Q"))]
    if method == "pulse":
        assert sent == [":Mge2000#", ":Mgw1000#", ":Mgn2000#", ":Mgn1000#"]
    else:
        assert sent == [":RG#", ":Me#", ":Qe#", ":RG#", ":Mw#", ":Mn#", ":Qw#", ":Qn#", ":RG#", ":Mn#", ":Qn#"]


def test_simulated_periodic_error_and_sync_keeps_the_pointing():
    clock = SimClock()
    port = SimLX200Port(clock=clock.now, pe_arcsec=10, pe_period_s=400, dec_backlash_arcsec=20, slew_deg_s=1e6)
    lx = LX200(port)
    lx.goto(50.0, 30.0)
    clock.advance(1)
    ra0, _ = port.true_radec()
    clock.advance(99)                                                    # a quarter period: the crest
    assert (port.true_radec()[0] - ra0) * 3600 * math.cos(math.radians(30)) == pytest.approx(10, abs=0.3)
    before = port.true_radec()
    lx.sync(51.0, 31.0)
    assert port.true_radec() == pytest.approx(before, abs=1e-6)          # a sync turns nothing


def test_guide_needs_the_mount_and_a_slew_wins(mount):
    port, owners = mount.port, []
    mount.bus.subscribe("mount.owner", lambda t, owner, previous: owners.append(owner))
    with pytest.raises(MountBusy, match="does not hold"):
        mount.guide("g", 100, 0)
    mount.acquire("g")
    with pytest.raises(MountBusy, match="in use by g"):
        mount.acquire("other")
    mount.goto(80.0, 20.0)                                               # takes the mount away
    assert mount.owner is None and owners == ["g", None]
    with pytest.raises(MountBusy, match="does not hold"):
        mount.guide("g", 100, 0)
    mount.acquire("g")
    with pytest.raises(MountBusy, match="slewing"):
        mount.guide("g", 100, 100)
    assert not port.pulses and not port.moves_during_slew
    mount.clock.advance(60)
    assert mount.guide("g", 100, 0) and port.pulses == [("e", 100)]
    with pytest.raises(ValueError):
        mount.guide("g", 10000, 0)


@pytest.mark.parametrize("method", ["pulse", "timed"])
@pytest.mark.parametrize("how", ["cancel", "stop", "goto"])
def test_a_guide_move_in_progress_is_cut_short_and_stopped(method, how):
    """Real time: the move is 8 s long, the interruption comes from another thread."""
    port = SimLX200Port(slew_deg_s=1000)
    m = MountDevice(Bus(), poll_s=1000, sim_port_factory=lambda: port)
    m.connect(sim=True)
    m.guide_method = method
    m.acquire("g")
    cancel, result = threading.Event(), []
    t = threading.Thread(target=lambda: result.append(m.guide("g", 8000, -8000, cancel=cancel)))
    t0 = time.monotonic()
    t.start()
    try:
        assert wait_for(lambda: len(port._moves) == 2)
        {"cancel": cancel.set, "stop": m.stop, "goto": lambda: m.goto(10.0, 50.0)}[how]()
        t.join(5)
        assert result == [False] and time.monotonic() - t0 < 6 and not port.moving
        if how == "goto":                                                # the stop commands came before the slew
            slew = port.log.index(":MS#")
            assert {":Qe#", ":Qs#"} <= set(port.log[:slew]) and not any(c.startswith((":M", ":Q")) for c in port.log[slew + 1:])
    finally:
        m.disconnect()


def test_timed_move_is_stopped_when_the_line_fails(mount):
    mount.guide_method = "timed"
    mount.acquire("g")
    write, failures = mount.port.write, [2]

    def flaky(b):
        if b == b":Qe#" and failures[0]:
            failures[0] -= 1
            raise OSError("line noise")
        write(b)
    mount.port.write = flaky
    with pytest.raises(OSError):
        mount.guide("g", 500, 0)
    assert mount.port.log[-1] == ":Qe#"
    mount.clock.advance(1)
    ra = mount.port.true_radec()[0]
    mount.clock.advance(60)
    assert mount.port.true_radec()[0] == ra


def test_host_timed_moves_in_real_time():
    """The scheduler's part of the timing error; generous, as the computer may be busy."""
    port = SimLX200Port()
    m = MountDevice(Bus(), poll_s=0.02, sim_port_factory=lambda: port)       # polls wait for the move
    m.connect(sim=True)
    m.guide_method = "timed"
    m.acquire("g")
    port.dec = 0.0
    errors_ms = []
    try:
        for _ in range(8):
            before = port.true_radec()[0]
            m.guide("g", 200, 0)
            errors_ms.append((port.true_radec()[0] - before) * 3600 / RATE * 1000 - 200)
    finally:
        m.disconnect()
    print("timing errors, ms:", np.round(errors_ms, 2))
    assert min(errors_ms) > -1 and np.median(errors_ms) < 15


# --- calibration arithmetic, controllers ------------------------------------------------------------------
def test_fit_dec_finds_backlash_and_drift():
    t = np.arange(12) * 5.0
    k = np.arange(12)
    north, south = np.minimum(k, 4) * 1.0, np.maximum(0, k - 4) * 1.0
    travel = north - np.maximum(0, south - 1.7)
    xy = np.outer(travel, (3.0, -4.0)) + np.outer(t, (0.05, 0.02)) + (7, 8)
    v, w, b, rms = fit_dec(t, north, south, xy)
    assert v == pytest.approx((3, -4), abs=0.01) and w == pytest.approx((0.05, 0.02), abs=0.002)
    assert b == pytest.approx(1.7, abs=0.01) and rms < 0.01


@pytest.mark.parametrize("mirrored", [False, True])
def test_calibration_turns_with_the_camera(mirrored):
    """The vectors of a camera at 20 deg, turned to 75 deg, are those of a camera at 75 deg."""
    from mosaic.core.skysim import tan_header

    def cal(pa):
        h = tan_header(0, 0, 1.24, pa, 10, 10, mirrored)
        inv = np.linalg.inv([[h["CD1_1"], h["CD1_2"]], [h["CD2_1"], h["CD2_2"]]]) / 3600
        return Calibration(tuple(inv @ (-7.5, 0)), tuple(inv @ (0, -7.5)))
    a, b = cal(20.0), cal(75.0)
    assert a.reversed_parity is mirrored and a.implied_rotation() == pytest.approx(20.0)
    turned = a.rotated(75.0, mirrored)
    assert turned.ra == pytest.approx(b.ra) and turned.dec == pytest.approx(b.dec)
    assert not turned.dec_reversed and turned.rotated(75.0, not mirrored).dec_reversed
    times, px = a.split(np.asarray(a.ra) * 2 - np.asarray(a.dec) * 3)
    assert times == pytest.approx((2, -3)) and px == pytest.approx((2 * a.ra_rate, -3 * a.dec_rate))
    high = dataclasses.replace(a, dec_deg=0.0)
    assert high.split(a.ra, 60.0)[0][0] == pytest.approx(2.0)            # RA is half as fast on the sky at 60 deg


def test_axis_controller_and_watchdog():
    c = AxisController()
    args = dict(aggressiveness=0.5, min_move_px=0.5, max_ms=1000, reversal_px=2.0, backlash_ms=300)
    assert c.pulse_ms(1.0, 0.4, **args) == 0                             # below the minimum move
    assert c.pulse_ms(1.0, 5.0, **args) == 500 and c.pulse_ms(9.0, 50.0, **args) == 1000     # proportional, capped
    assert c.pulse_ms(-0.2, -1.5, **args) == 0                           # too small to reverse for
    assert c.pulse_ms(-1.0, -5.0, **args) == -800                        # reversal: plus the backlash
    assert c.pulse_ms(-1.0, -1.5, **args) == -500
    w = Watchdog(50)
    assert "limit" in w.check(51)
    w.reset()
    assert [bool(w.check(e)) for e in (1, 2, 4, 8, 16)] == [False] * 4 + [True]
    w.reset()
    assert not any(w.check(e) for e in (5, 6, 5, 6, 5, 6, 5))


def test_calibrator_reports_a_mount_that_ignores_it():
    moves = []
    cal = Calibrator(lambda: np.zeros(2), lambda *m: moves.append(m), lambda: 0.0, 1000)
    with pytest.raises(GuideError, match="did not move"):
        cal.run()
    assert sum(m[0] for m in moves) == 0                                 # back where it started


def test_settings_and_calibration_persist(tmp_path, mount):
    path = tmp_path / "guiding.json"
    g = Guider(mount.bus, None, mount, path=path)
    g.update(method="timed", dither_every=4)
    g._set_calibration(Calibration((6, 0), (0, -6), method="timed", backlash_s=0.4), "measured", "ok")
    with pytest.raises(ValueError):
        g.update(aggressiveness_ra=0)
    g.close()
    mount.guide_method = "pulse"
    g = Guider(mount.bus, None, mount, path=path)
    assert mount.guide_method == "timed" and g.settings.dither_every == 4 and g.calibration.backlash_s == 0.4
    assert g.why_not(1) == "" and "bin 1" in g.why_not(2)                # belongs to its binning and method
    g.update(method="pulse")
    assert "calibrate again" in g.why_not(1)
    g.close()
    path.write_text(json.dumps({"method": "telepathy"}))
    g = Guider(mount.bus, None, mount, path=path)
    assert g.settings == GuideSettings() and g.calibration is None
    g.close()


def test_plate_solution_turns_or_invalidates_the_calibration(tmp_path, mount):
    g = Guider(mount.bus, None, mount, path=tmp_path / "g.json")
    g._set_calibration(Calibration((6.0, 0.0), (0.0, -6.0)), "measured", "ok")       # camera at 0 deg

    def solved(rotation, flipped=False, source="camera"):
        mount.bus.emit("pointing.solved", rotation_deg=rotation, flipped=flipped, scale_arcsec=2.5, binning=2,
                       source=source)
    solved(90.0, source="image")
    solved(0.5)
    assert g.calibration.ra == (6.0, 0.0) and g.calibration.flipped is False and g.scale_arcsec == 1.25
    solved(90.0)
    assert g.calibration.implied_rotation(False) == pytest.approx(90.0)
    g.update(reverse_dec_after_flip=True)
    dec = np.asarray(g.calibration.dec)
    solved(-90.0)                                                        # meridian flip
    assert g.calibration.dec == pytest.approx(tuple(dec)) and g.calibration.dec_reversed
    solved(-90.0, flipped=True)                                          # a diagonal was put in
    assert g.calibration is None
    g.close()


# --- calibration on the sky ----------------------------------------------------------------------------------
@needs_index
@pytest.mark.parametrize("rotation,mirrored", [(0, False), (37, False), (200, False), (37, True)])
def test_calibration_recovers_the_axes(bench, rotation, mirrored):
    """Within 1 deg, 2% of the rates and 10% of the backlash, under drift and periodic error."""
    b = bench(optics=Optics(400.0, rotation, mirrored))
    cal = b.guider.calibrate()
    ra, dec = b.expected_vectors()
    backlash = 12.0 / RATE
    print(f"{rotation} deg, mirrored {mirrored}: RA off {angle_between(cal.ra, ra):.2f} deg "
          f"{100 * (cal.ra_rate / np.linalg.norm(ra) - 1):+.2f}%, Dec off {angle_between(cal.dec, dec):.2f} deg "
          f"{100 * (cal.dec_rate / np.linalg.norm(dec) - 1):+.2f}%, backlash {cal.backlash_s / backlash - 1:+.1%}")
    assert angle_between(cal.ra, ra) < 1.0 and angle_between(cal.dec, dec) < 1.0
    assert cal.ra_rate == pytest.approx(np.linalg.norm(ra), rel=0.02)
    assert cal.dec_rate == pytest.approx(np.linalg.norm(dec), rel=0.02)
    assert cal.backlash_s == pytest.approx(backlash, rel=0.1)
    assert cal.reversed_parity is mirrored and cal.ortho_error_deg < 1.0
    assert abs((cal.implied_rotation() - rotation + 180) % 360 - 180) < 1.0
    assert b.states("calibration") == ["running", "done"] and b.topic("guide.progress")[-1]["stage"] == "south"
    assert b.device.owner is None and b.mount.owner is None
    assert Guider(b.bus, b.device, b.mount, path=b.guider.path).calibration == cal


@needs_index
def test_controller_without_pulse_guide_is_noticed_and_timed_moves_work(bench):
    b = bench(mount=dict(ignore_pulses=True, latency_jitter_s=0.015))
    with pytest.raises(GuideError, match="other one"):
        b.guider.calibrate()
    assert b.states("calibration") == ["running", "failed"]
    b.guider.update(method="timed")
    cal = b.guider.calibrate()
    ra, dec = b.expected_vectors()
    assert angle_between(cal.ra, ra) < 1.5 and cal.dec_rate == pytest.approx(np.linalg.norm(dec), rel=0.04)
    assert cal.method == "timed"


# --- sequences -------------------------------------------------------------------------------------------------
@needs_index
@pytest.mark.parametrize("method", ["pulse", "timed"])
def test_drift_correction_holds_the_field(bench, method):
    """20 frames of 60 s with 2"/min + 1.2"/min of drift, 6" of periodic error, 12" of backlash; timed
    moves with 15 ms of timing scatter. The timed fallback must do as well as pulses."""
    result = {}
    for guided in (False, True):
        b = bench(optics=Optics(400.0, 37.0), frame_s=60.0, mount=dict(latency_jitter_s=0.015))
        b.guider.update(method=method, sequence_enabled=guided)
        b.guider.calibration = true_calibration(b, backlash_s=12.0 / RATE)
        saved = []
        b.bus.subscribe("sequence.saved", lambda *_, **__: saved.append(b.port.true_radec()))
        b.run(20)
        d = np.array(saved) - saved[0]
        d[:, 0] = (d[:, 0] + 180) % 360 - 180
        result[guided] = np.hypot(d[:, 0] * math.cos(math.radians(-5.4)), d[:, 1]) * 3600
    print(f"{method}: unguided {result[False][-1]:.1f}\" at the end, guided max {result[True].max():.1f}\", "
          f"rms {np.sqrt((result[True][1:] ** 2).mean()):.1f}\"")
    assert result[False][-1] > 30                                        # runs away
    assert result[True].max() < 11 and result[True][-5:].mean() < 8      # stays (one frame of drift and PE)
    frames, sent = b.topic("guide.frame"), b.topic("guide.correction")
    assert len(frames) == 20 and all(f["ok"] and f["unit"] == "arcsec" for f in frames) and len(sent) == 19
    measured = np.array([math.hypot(f["ra"], f["dec"]) for f in frames])
    assert np.abs(measured - result[True]).max() < 0.5                   # what was measured is what happened
    assert frames[-1]["rms_total"] == pytest.approx(np.sqrt((measured ** 2).mean()), rel=0.01)
    assert b.states("sequence") == ["running", "done"] and b.mount.owner is None
    assert all(max(abs(s["ra_ms"]), abs(s["dec_ms"])) <= 2500 + 1700 for s in sent)


@needs_index
def test_dither_moves_and_settles(bench):
    b = bench(optics=Optics(400.0, 200.0), frame_s=20.0, mount=dict(drift_arcsec_min=(0.6, 0.3), pe_arcsec=1.0))
    b.guider.calibration = true_calibration(b, backlash_s=12.0 / RATE)
    b.guider.update(sequence_enabled=True, dither_every=3, dither_px=15.0, settle_px=2.5, settle_s=7.0)
    b.run(13)
    moving = [d for d in b.topic("guide.dither") if d["state"] == "moving"]
    settled = [d for d in b.topic("guide.dither") if d["state"] == "settled"]
    aims = [(d["dx"], d["dy"]) for d in moving]
    assert len(moving) == 4 and len(settled) >= 3 and len(set(aims)) == 4
    assert all(math.hypot(*a) <= 15.0 for a in aims) and max(math.hypot(*a) for a in aims) > 3
    frames = b.topic("guide.frame")
    # the frames after a dither really sit at the new aim, measured from the first frame
    at = {f["aim"]: math.hypot(f["dx"], f["dy"]) for f in frames}
    assert len(at) == 5 and max(at.values()) < 3.0
    assert not any(f["settled"] is False and f["rms_total"] is None for f in frames)


@needs_index
def test_sequence_ends_guiding_safely(bench):
    """A goto in the middle of the run: no correction during the slew, none afterwards."""
    b = bench(frame_s=20.0)
    b.guider.calibration = true_calibration(b)
    b.guider.update(sequence_enabled=True)
    n = []

    def slew(*_, **__):
        n.append(1)
        if len(n) == 4:
            b.port.slew_deg_s = 0.001
            b.mount.goto(84.5, -5.0)
    b.bus.subscribe("sequence.saved", slew)
    b.run(6)
    assert b.states("sequence") == ["running", "stopped"] and "elsewhere" in b.topic("guide.state")[-1]["message"]
    assert len(b.topic("guide.correction")) == 3 and b.port.moves_during_slew == 0
    b.port.slew_deg_s = 1000

    # a slew the guider was not told about (the hand box): refused by the mount
    b.goto(84.5, -5.0)
    b.guider.calibration = true_calibration(b)
    b.port._slew = (b.clock.now(), (84.5, -5.0), (84.5, -5.0), 1e6)
    b.events.clear()
    pulses = len(b.port.pulses)
    b.run(3)
    assert [d["skipped"] for d in b.topic("guide.correction")] == ["", "the mount is slewing"]   # 1st: no error yet
    assert len(b.port.pulses) == pulses and b.port.moves_during_slew == 0


@needs_index
def test_lost_stars_stop_guiding_not_the_sequence(bench):
    b = bench(frame_s=20.0)
    b.guider.calibration = true_calibration(b)
    b.guider.update(sequence_enabled=True, lost_limit=2)
    n, finished = [], []

    def clouds(*_, **__):
        n.append(1)
        if len(n) == 3:
            b.sky.flux_base = -3.0
    b.bus.subscribe("sequence.saved", clouds)
    b.bus.subscribe("sequence.finished", lambda t, **d: finished.append(d["completed"]))
    b.run(8)
    assert finished == [True] and len(n) == 8
    assert b.states("sequence") == ["running", "lost"]
    assert [f["ok"] for f in b.topic("guide.frame")] == [True] * 3 + [False] * 2
    assert len(b.topic("guide.correction")) == 3


@needs_index
def test_wrong_calibration_stops_before_it_runs_away(bench):
    b = bench(frame_s=20.0)
    good = true_calibration(b)
    b.guider.calibration = dataclasses.replace(good, ra=(-good.ra[0], -good.ra[1]), dec=(-good.dec[0], -good.dec[1]))
    b.guider.update(sequence_enabled=True, max_error_px=40)
    b.run(20)
    assert b.states("sequence") == ["running", "lost"]
    assert len(b.topic("guide.correction")) < 12


@needs_index
def test_abort_interrupts_the_settling_and_the_calibration(bench):
    b = bench(clock=RealTime())
    b.guider.calibration = true_calibration(b)
    b.guider.update(sequence_enabled=True, dither_every=1, dither_px=3.0, settle_s=60.0)
    b.sequencer.start(b.sequence(5))
    assert wait_for(lambda: any(d["state"] == "moving" for d in b.topic("guide.dither")))
    t0 = time.monotonic()
    b.sequencer.abort()
    assert b.sequencer.wait(20) and time.monotonic() - t0 < 15
    assert b.mount.owner is None and b.states("sequence") == ["running", "done"]

    b.guider.update(cal_step_ms=9000)
    old, error = b.guider.calibration, []
    t = threading.Thread(target=lambda: error.append(pytest.raises(GuideAborted, b.guider.calibrate)))
    t.start()
    assert wait_for(lambda: b.port._moves)
    b.guider.stop()
    t.join(20)
    assert error and b.states("calibration") == ["running", "aborted"] and b.guider.calibration is old
    assert not b.port.moving and b.device.owner is None and b.mount.owner is None


def test_frame_hooks_run_between_exposures_and_cannot_fail_the_run(tmp_path):
    from mosaic.core.camera import CameraDevice
    from mosaic.core.profile import Profile
    from mosaic.core.sequence import Sequence, Step
    from mosaic.core.storage import Storage
    from qhy178.sim import SimTransport
    bus, order = Bus(), []
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.02))
    dev.connect()
    seq = Sequencer(bus, dev, Storage(Profile(storage_root=str(tmp_path))))
    bus.subscribe("sequence.saved", lambda *_, **__: order.append("saved"))
    expose = dev.expose
    dev.expose = lambda *a, **k: (order.append("expose"), expose(*a, **k))[1]

    def hook(s):
        order.append(("hook", s.more))
        raise RuntimeError("boom")
    remove = seq.add_frame_hook(hook)
    try:
        s = Sequence(target="t", steps=[Step("LIGHT", 2, 0.01, roi=(0, 0, 64, 64)), Step("DARK", 1, 0.01, roi=(0, 0, 64, 64))])
        seq.start(s)
        assert seq.wait(30)
        assert order == ["expose", "saved", ("hook", True)] * 2 + ["expose", "saved", ("hook", False)]
        remove()
        order.clear()
        seq.start(s)
        assert seq.wait(30) and not any(isinstance(o, tuple) for o in order)
    finally:
        dev.disconnect(force=True)


# --- streams --------------------------------------------------------------------------------------------------------
class RealTime:
    """The wall clock, with SimClock's interface."""
    now = staticmethod(time.monotonic)

    @staticmethod
    def wait(event, s):
        return event.wait(s)


PLANET_ROI = (1368, 864, 320, 320)
STREAM_DRIFT = dict(drift_arcsec_min=(90.0, 60.0), pe_arcsec=3.0, pe_period_s=30.0, dec_backlash_arcsec=2.0)


def planet_bench(bench, **kw):
    """A planet in the middle of the sensor, drifting 1.45 px/s when nobody guides."""
    b = bench(clock=RealTime(), mount=STREAM_DRIFT, roi=PLANET_ROI, exposure_us=10_000, bits=8, gain=30)
    ra, dec = b.pointing()
    b.sky.planets = (SkyPlanet(ra, dec, radius_px=30.0, e_per_s=1.0e6),)
    b.sky._sky_key = None
    b.sky.time_scale = 1.0
    b.guider.calibration = true_calibration(b, backlash_s=2.0 / RATE)
    b.guider.update(roi_enabled=True, roi_interval_s=0.5, min_move_px=0.2, **kw)
    return b


@needs_index
def test_planet_stays_put_while_it_is_recorded(bench, tmp_path):
    b = planet_bench(bench)
    recorder = PlanetaryRecorder(b.bus, b.device, b.profile)
    st = RecordSettings(target="Jupiter", exposure_ms=10, gain=30, roi=PLANET_ROI, duration_s=11.0, preview_fps=10)
    track, m = [], CentroidMeasurer("planet")

    def look(topic, frame, image, source, **_):
        track.append((time.monotonic(), *m.position(image, frame)))
    ends = {}
    for guided in (False, True):
        b.guider.update(roi_enabled=guided)
        track.clear()
        unsubscribe = b.bus.subscribe("camera.frame", look)
        recorder.start(st, tmp_path / f"v{guided}.ser")
        assert recorder.wait(60)
        unsubscribe()
        t = np.array(track)
        ends[guided] = np.linalg.norm(t[:, 1:] - t[0, 1:], axis=1)
        assert recorder.last["frames"] > 20
    print(f"unguided {ends[False].max():.1f} px, guided max {ends[True].max():.1f} px, "
          f"mean {ends[True].mean():.2f} px, {len(b.topic('guide.correction'))} corrections")
    assert ends[False].max() > 10 and ends[True].max() < 5
    assert wait_for(lambda: b.states("roi") == ["running", "done"])       # ended with the stream
    assert not b.guider.guiding_stream and b.mount.owner is None and len(b.topic("guide.correction")) >= 5


@needs_index
def test_stream_guiding_ends_when_the_target_is_lost_or_the_mount_leaves(bench):
    b = planet_bench(bench, lost_s=0.5)
    b.device.acquire("test")
    seen, planets = [], b.sky.planets
    with b.device.open_stream("test") as stream:
        def on_frame(frame, image):
            seen.append(1)
            if len(b.topic("guide.frame")) == 2 and b.sky.planets:
                b.sky.planets = ()
                b.sky._sky_key = None

        def frames():
            for f in stream:
                if not b.guider.guiding_stream:
                    return
                yield f
        b.guider.guide_stream(frames(), on_frame)
        assert b.states("roi") == ["running", "lost"] and seen
        assert b.mount.owner is None

        b.sky.planets, b.sky._sky_key = planets, None
        b.events.clear()

        def slew(*_):
            if len(b.topic("guide.frame")) == 2 and b.guider.guiding_stream:
                b.mount.goto(84.0, -5.0)
        b.guider.guide_stream(frames(), slew)
        assert b.states("roi") == ["running", "stopped"] and b.port.moves_during_slew == 0
    b.device.release("test")


def test_star_centroid_follows_one_star_and_notices_its_loss():
    def field(*stars):
        yy, xx = np.mgrid[0:200, 0:240]
        img = np.random.default_rng(0).normal(100, 3, yy.shape)
        for x, y, f in stars:
            img += f * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
        return img
    m = CentroidMeasurer("star")
    assert m.position(field((60.3, 80.6, 900), (150, 90, 600))) == pytest.approx((60.3, 80.6), abs=0.1)
    # another star outshines it now: stay with the one near the last position
    assert m.position(field((63.0, 82.0, 700), (150, 90, 2000))) == pytest.approx((63.0, 82.0), abs=0.1)
    with pytest.raises(LostTarget):
        m.position(field((150, 90, 2000)))
