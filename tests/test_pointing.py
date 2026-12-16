"""Pointing (solve, sync, centre) on the simulated mount and the sky simulator."""
import threading
import time

import pytest

from mosaic.core import astro
from mosaic.core.camera import CameraDevice
from mosaic.core.events import Bus
from mosaic.core.mount import MountDevice, SimLX200Port
from mosaic.core.pointing import Pointing, PointingBusy, sensor_centre_pixel
from mosaic.core.profile import Profile
from mosaic.core.skysim import Optics, SkySimTransport, StarCatalogue
from mosaic.core.solver import AstrometryNet, SolveError
from qhy178 import Settings
from qhy178.sim import SimTransport

from test_core import Recorder

M42 = (83.8221, -5.3911)
OPTICS = Optics(400, rotation_deg=15.0)

catalogue = StarCatalogue()
solver = AstrometryNet()
needs_index = pytest.mark.skipif(not catalogue.available() or not solver.available(),
                                 reason=catalogue.why_unavailable() or solver.why_unavailable())


class Rig:
    """Bus, simulated mount (0.5 deg pointing-model error), camera, Pointing."""

    def __init__(self, solver, sky=True, slew_deg_s=300.0, error=(0.5, -0.3), focal_length_mm=400.0):
        self.bus = Bus()
        self.rec = Recorder(self.bus)
        self.port = SimLX200Port(slew_deg_s=slew_deg_s, pointing_error_deg=error, slew_noise_arcsec=5.0,
                                 drift_arcsec_min=(2.0, 1.0), seed=7)
        self.mount = MountDevice(self.bus, poll_s=0.2, sim_port_factory=lambda: self.port)
        self.sims = []

        def transport():
            t = SkySimTransport(self.port, OPTICS, catalogue=catalogue, time_scale=0.05) if sky \
                else SimTransport(time_scale=0.05)
            self.sims.append(t)
            return t
        self.camera = CameraDevice(self.bus, transport_factory=transport)
        self.profile = Profile(focal_length_mm=focal_length_mm)
        self.pointing = Pointing(self.bus, self.camera, self.mount, solver, self.profile, settle_s=0.0,
                                 solve_timeout_s=30)
        self.mount.connect(sim=True)
        self.camera.connect(settings=Settings(exposure_us=50_000, gain=30))

    def true_offset_arcsec(self, ra, dec):
        return astro.separation_deg(*self.sims[-1].true_pointing(), ra, dec) * 3600

    def close(self):
        self.camera.disconnect()
        self.mount.disconnect()


@pytest.fixture
def rig():
    r = Rig(solver)
    yield r
    r.close()


def test_sensor_centre_pixel():
    assert sensor_centre_pixel(Settings(), (2048, 3056)) == (1527.5, 1023.5)
    assert sensor_centre_pixel(Settings(bin=2), (1024, 1528)) == (763.5, 511.5)
    assert sensor_centre_pixel(Settings(roi=(0, 0, 1024, 768)), (768, 1024)) == (1527.5, 1023.5)
    assert sensor_centre_pixel(Settings(roi=(1000, 600, 640, 480), bin=2), (240, 320)) == (263.5, 211.5)
    assert sensor_centre_pixel(Settings(), (100, 200)) == (99.5, 49.5)        # not from this sensor


@needs_index
def test_center_m42_from_half_a_degree(rig):
    rig.port.slew_deg_s = 300
    r = rig.pointing.center(*M42, tolerance_arcsec=30, max_iterations=5, exposure_s=0.2)
    assert r.success, r.message
    assert r.iterations <= 3
    assert r.residual_arcsec <= 30
    assert rig.true_offset_arcsec(*M42) <= 30            # the telescope REALLY points at M42 now
    solved = rig.rec.topics("pointing.solved")
    assert len(solved) == r.iterations
    assert solved[0]["mount_offset_arcsec"] > 1000       # the first solve found the 0.5 deg error
    assert all(abs(d["rotation_deg"] - 15.0) < 0.2 for d in solved)
    progress = [d for d in rig.rec.topics("pointing.progress") if d["stage"] == "solved"]
    assert [d["iteration"] for d in progress] == list(range(1, r.iterations + 1))
    assert all(d["residual_arcsec"] is not None and d["rotation_deg"] is not None for d in progress)
    assert len(rig.rec.topics("pointing.synced")) == r.iterations - 1
    fin = rig.rec.topics("pointing.finished")[-1]
    assert fin["success"] and fin["operation"] == "center" and abs(fin["rotation_deg"] - 15.0) < 0.2
    assert rig.camera.owner is None and not rig.pointing.busy
    assert rig.camera.settings.exposure_us == 50_000       # the solve exposure was put back
    print(r.message, [round(d["residual_arcsec"], 1) for d in progress])


@needs_index
def test_center_by_offset_keeps_the_mount_model(rig):
    r = rig.pointing.center(*M42, tolerance_arcsec=30, exposure_s=0.2, method="offset")
    assert r.success and r.iterations <= 3, r.message
    assert not rig.rec.topics("pointing.synced")
    assert rig.true_offset_arcsec(*M42) <= 30


@needs_index
def test_solve_and_sync_and_off_centre_roi(rig):
    rig.mount.goto(*M42)
    rig.mount.wait_slew(timeout=10, poll=0.02)
    rig.camera.set(roi=(0, 0, 1528, 1024), bin=2)          # a corner of the sensor, binned
    solved = rig.pointing.solve_and_sync(exposure_s=0.2)
    truth = rig.sims[-1].true_pointing()
    # the reported position is the sensor centre, outside the image that was solved
    assert astro.separation_deg(solved.ra, solved.dec, *truth) * 3600 < 5
    assert astro.separation_deg(solved.solution.ra, solved.solution.dec, *truth) > 0.2
    assert solved.binning == 2
    assert astro.separation_deg(*rig.mount.read_position(), *truth) * 3600 < 15
    assert rig.rec.topics("pointing.synced")[0]["correction_arcsec"] > 1000


class FlakySolver:
    """Fails the first `fail` solves, then hands over to the real solver."""

    def __init__(self, fail, real=None):
        self.fail, self.real, self.calls = fail, real, []

    def solve(self, image, **kw):
        self.calls.append(kw)
        if len(self.calls) <= self.fail or self.real is None:
            raise SolveError("no solution (simulated)")
        return self.real.solve(image, **kw)


@needs_index
def test_failed_solve_is_retried_with_a_longer_exposure():
    # 3 = every rung of the solve ladder (hinted, without scale, blind) fails at the first exposure
    r = Rig(FlakySolver(3, solver))
    try:
        r.mount.goto(*M42)
        r.mount.wait_slew(timeout=10, poll=0.02)
        solved = r.pointing.solve_current(exposure_s=0.1, retries=2)
        failed = r.rec.topics("pointing.solve_failed")
        assert len(failed) == 1 and failed[0]["exposure_s"] == 0.1 and failed[0]["retry_exposure_s"] == 0.2
        frames = [d["frame"] for d in r.rec.topics("camera.frame") if d["source"] == "pointing"]
        assert [round(f.settings.exposure_us) for f in frames] == [100_000, 200_000]
        assert solved.source == "camera" and r.rec.topics("pointing.finished")[-1]["success"]
    finally:
        r.close()


def test_failing_solves_stop_cleanly():
    r = Rig(FlakySolver(99), sky=False)
    try:
        res = r.pointing.center(*M42, exposure_s=0.02, retries=2, max_exposure_s=0.05)
        assert not res.success and not res.aborted and "no solution" in res.message
        failed = r.rec.topics("pointing.solve_failed")
        assert [d["exposure_s"] for d in failed] == [0.02, 0.04, 0.05]
        assert [d["retry_exposure_s"] for d in failed] == [0.04, 0.05, None]
        fin = r.rec.topics("pointing.finished")[-1]
        assert not fin["success"] and fin["operation"] == "center"
        assert r.camera.owner is None and not r.pointing.busy
        with pytest.raises(SolveError):
            r.pointing.solve_current(exposure_s=0.02, retries=0)
        assert r.camera.owner is None
    finally:
        r.close()


def test_abort_during_slew_stops_the_mount():
    r = Rig(FlakySolver(99), sky=False, slew_deg_s=2.0)
    try:
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("r", r.pointing.center(*M42)))
        t.start()
        r.rec.wait_for("pointing.progress", 5, lambda d: d["stage"] == "slewing")
        time.sleep(0.3)
        assert r.port._slew is not None
        with pytest.raises(PointingBusy):
            r.pointing.solve_current()
        t0 = time.monotonic()
        r.pointing.abort()
        t.join(5)
        assert not t.is_alive() and time.monotonic() - t0 < 2
        res = out["r"]
        assert res.aborted and not res.success and "aborted" in res.message
        assert r.port._slew is None                         # the slew was stopped
        assert ":Q#" in r.port.log
        assert r.camera.owner is None and not r.pointing.busy
        assert r.rec.topics("pointing.finished")[-1]["aborted"]
    finally:
        r.close()


def test_abort_during_solve():
    class SlowSolver:
        def solve(self, image, cancel=None, **kw):
            while not cancel.wait(0.02):
                pass
            raise SolveError("cancelled")
    r = Rig(SlowSolver(), sky=False)
    try:
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("r", r.pointing.center(*M42, exposure_s=0.05)))
        t.start()
        r.rec.wait_for("pointing.progress", 10, lambda d: d["stage"] == "solving")
        r.pointing.abort()
        t.join(5)
        assert out["r"].aborted and not r.rec.topics("pointing.solve_failed")
        assert r.camera.owner is None
    finally:
        r.close()


class FixedSolver:
    """Answers every solve with the same WCS (no index files needed)."""

    def solve(self, image, **kw):
        from mosaic.core.skysim import tan_header
        from mosaic.core.solver import solution_from_header
        h, w = image.shape
        return solution_from_header(tan_header(*M42, 1.24, 15.0, w, h), (h, w))


def test_live_view_is_restarted_and_exposure_restored():
    r = Rig(FixedSolver(), sky=False)
    try:
        r.camera.start_live()
        r.rec.wait_for("camera.frame", 10, lambda d: d["source"] == "live")
        solved = r.pointing.solve_current(exposure_s=0.05)
        assert solved.ra == pytest.approx(M42[0]) and abs(solved.solution.rotation_deg - 15.0) < 1e-6
        assert r.camera.live and r.camera.owner == CameraDevice.LIVE
        assert r.camera.settings.exposure_us == 50_000
        states = [d["running"] for d in r.rec.topics("live.state")]
        assert states == [True, False, True]
        r.camera.stop_live()
    finally:
        r.close()


def test_solve_ladder_falls_back_when_the_focal_length_is_wrong():
    """Hints that are wrong (here: the profile's focal length is off by 2x) must not make a
    solvable frame unsolvable: the ladder drops the scale hint, then solves."""
    from mosaic.core.events import Bus
    from mosaic.core.pointing import Pointing
    from mosaic.core.profile import Profile
    from mosaic.core.solver import SolveError

    calls = []

    class FakeSolver:
        def solve(self, image, scale_arcsec=None, ra=None, dec=None, **kw):
            calls.append((scale_arcsec, ra))
            if scale_arcsec is not None:
                raise SolveError("no solution (with hints)")
            raise _Solved()

    class _Solved(Exception):
        pass

    p = Pointing(Bus(), None, None, FakeSolver(), Profile(focal_length_mm=400))
    with pytest.raises(_Solved):
        p._solve_ladder(None, 2.5, 83.8, -5.4)
    assert calls == [(2.5, 83.8), (None, 83.8)]
    calls.clear()

    class NeverSolver(FakeSolver):
        def solve(self, image, scale_arcsec=None, ra=None, dec=None, **kw):
            calls.append((scale_arcsec, ra))
            raise SolveError("nothing")

    p.solver = NeverSolver()
    with pytest.raises(SolveError):
        p._solve_ladder(None, 2.5, 83.8, -5.4)
    assert calls == [(2.5, 83.8), (None, 83.8), (None, None)]
