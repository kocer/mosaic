"""MosaicRunner: per-panel centring and capture, resume after a restart, failures, skip/redo,
pause/abort; and an end-to-end 2x2 mosaic of M42 on the sky simulator and the simulated mount."""
import json
import threading

import pytest

from mosaic.core import astro
from mosaic.core.camera import CameraDevice
from mosaic.core.events import Bus
from mosaic.core.fitsio import read_fits
from mosaic.core.mosaicplan import MosaicPlan, panel_size
from mosaic.core.mosaicrun import MosaicError, MosaicRunner, Progress, progress_path
from mosaic.core.pointing import CenterResult, Solved
from mosaic.core.profile import Profile
from mosaic.core.sequence import Sequence, Sequencer, Step
from mosaic.core.solver import Solution
from mosaic.core.storage import Storage
from qhy178 import Settings
from qhy178.sim import SimTransport

from test_core import Recorder

M42 = (83.8221, -5.3911)
ROI = (1464, 960, 128, 128)       # a tiny window: fast frames


class FakeMount:
    connected = True

    def require(self):
        return self


class FakePointing:
    """Pointing.center stand-in: succeeds or fails as scripted (results popped per call)."""

    def __init__(self, device, results=()):
        self.device, self.mount = device, FakeMount()
        self.results = list(results)
        self.calls, self.aborts = [], 0
        self.busy = False

    def center(self, ra, dec, **kw):
        self.calls.append((ra, dec, kw))
        ok = self.results.pop(0) if self.results else True
        sol = Solution(ra, dec, 1.24, 0.5, False, 1.05, 0.70, (2048, 3056))
        solved = Solved(sol, ra, dec, 1, "camera")
        return CenterResult(ok, 1, 4.0 if ok else 900.0, "centred" if ok else "still 15.0' off", solved)

    def abort(self):
        self.aborts += 1


class Rig:
    def __init__(self, tmp_path, results=()):
        self.bus = Bus()
        self.rec = Recorder(self.bus)
        self.camera = CameraDevice(self.bus, transport_factory=lambda: SimTransport(time_scale=0.02))
        self.camera.connect(settings=Settings(exposure_us=10_000))
        self.profile = Profile(focal_length_mm=400.0, storage_root=str(tmp_path / "frames"))
        self.sequencer = Sequencer(self.bus, self.camera, Storage(self.profile))
        self.pointing = FakePointing(self.camera, results)
        self.runner = MosaicRunner(self.bus, self.pointing, self.sequencer)

    def close(self):
        self.camera.disconnect()


def make_plan(rows=2, cols=2, frames=3):
    p = MosaicPlan(name="test", ra=M42[0], dec=M42[1], rows=rows, cols=cols, panel_width_deg=1.05,
                   panel_height_deg=0.70)
    p.set_template(Sequence(steps=[Step(count=frames, exposure_s=0.01, roi=ROI), Step("DARK", count=2, exposure_s=0.01)]))
    p.resolve_order("top-left")
    return p


def test_runs_every_panel_then_resumes_after_an_abort(tmp_path):
    plan = make_plan()
    path = tmp_path / "plan.json"
    plan.save(path)
    rig = Rig(tmp_path)
    saved = []

    def on_saved(topic, path, **_):
        saved.append(path)
        if len(saved) == 5:                      # panel 1 done, 2 frames into panel 2
            rig.runner.abort()
    rig.bus.subscribe("sequence.saved", on_saved)
    rig.camera.set(roi=None, bin=2)
    rig.runner.start(plan, path)
    assert rig.runner.wait(20)
    fin = rig.rec.topics("mosaic.finished")[-1]
    assert fin["aborted"] and not fin["completed"] and fin["done"] == ["P11"]
    prog = json.loads(progress_path(path).read_text())
    assert prog["panels"]["P11"]["state"] == "done" and prog["panels"]["P11"]["frames"] == 3
    second = plan.ordered_panels()[1].id
    assert second == "P21"                      # a 2x2 of wide panels: down the column first (shorter hop)
    assert prog["panels"][second]["state"] == "planned" and prog["panels"][second]["frames"] == 2
    assert rig.camera.settings.roi is None and rig.camera.settings.bin == 2       # put back
    assert [c[2]["tolerance_arcsec"] for c in rig.pointing.calls] == [60.0, 60.0]
    rig.close()

    # "restart": everything new, same plan file
    rig = Rig(tmp_path)
    plan2 = MosaicPlan.load(path)
    rig.runner.start(plan2, path)
    assert rig.runner.wait(20)
    fin = rig.rec.topics("mosaic.finished")[-1]
    assert fin["completed"] and sorted(fin["done"]) == ["P11", "P12", "P21", "P22"]
    centred = [(round(c[0], 6), round(c[1], 6)) for c in rig.pointing.calls]
    order = [p for p in plan2.ordered_panels() if p.id != "P11"]
    assert centred == [(round(p.ra, 6), round(p.dec, 6)) for p in order]        # P11 not again
    prog = Progress.load(progress_path(path), plan2)
    assert {pid: pp.frames for pid, pp in prog.panels.items()} == {"P11": 3, "P12": 3, "P21": 3, "P22": 3}
    new = [d for d in rig.rec.topics("sequence.saved")]
    assert len(new) == 1 + 3 + 3                               # P21 only took its missing frame
    assert all(d["frame_type"] == "LIGHT" for d in new)       # DARK steps of the template are left out
    for pid, pp in prog.panels.items():
        assert len(pp.files) == 3
        for f in pp.files:
            img, hdr = read_fits(f)
            assert hdr["MOSPANEL"] == pid and hdr["MOSPLAN"] == "test" and hdr["OBJECT"] == f"test_{pid}"
            assert hdr["MOSNROW"] == 2 and hdr["MOSFP"] == plan2.fingerprint()
            assert f"/test_{pid}/LIGHT/" in f and img.shape == (128, 128)
            p = plan2.panel(pid)
            assert hdr["MOSPRA"] == pytest.approx(p.ra, abs=1e-6) and hdr["MOSROW"] == p.row + 1
    states = [d["state"] for d in rig.rec.topics("mosaic.panel") if d["panel"] == "P22"]
    assert states[0] == "centring" and "capturing" in states and states[-1] == "done"
    rig.close()


def test_centring_failure_is_retried_once_then_the_panel_fails(tmp_path):
    plan = make_plan(frames=1)
    # route P11, P21, P22, P12. P11: fails, then works; P21: fails twice -> failed; P22, P12: fine
    rig = Rig(tmp_path, results=[False, True, False, False])
    try:
        rig.runner.start(plan, tmp_path / "p.json")
        assert rig.runner.wait(20)
        fin = rig.rec.topics("mosaic.finished")[-1]
        assert fin["completed"] and fin["failed"] == ["P21"] and sorted(fin["done"]) == ["P11", "P12", "P22"]
        assert "failed P21" in fin["message"]
        prog = rig.runner.progress
        assert prog.panels["P11"].attempts == 2 and prog.panels["P21"].attempts == 2
        assert "still" in prog.panels["P21"].message and prog.panels["P21"].frames == 0
        assert len(rig.pointing.calls) == 6
        # redo the failed panel: only it is shot by the next run
        rig.runner.redo("P21")
        rig.pointing.calls.clear()
        rig.runner.start(plan, tmp_path / "p.json")
        assert rig.runner.wait(20)
        assert len(rig.pointing.calls) == 1 and rig.runner.progress.count("done") == 4
    finally:
        rig.close()


def test_skip_pause_and_layout_check(tmp_path):
    plan = make_plan(frames=4)
    path = tmp_path / "p.json"
    rig = Rig(tmp_path)
    try:
        rig.runner.load(plan, path)
        rig.runner.skip("P22")                       # idle: left out
        paused = threading.Event()
        frames = []

        def on_saved(topic, **d):
            frames.append(rig.runner.current)
            if len(frames) == 1:
                rig.runner.pause()
                paused.set()
            elif len(frames) == 5:                   # P21 is being shot: skip it
                rig.runner.skip()
        rig.bus.subscribe("sequence.saved", on_saved)
        rig.runner.start(plan, path)
        assert paused.wait(10)
        rig.rec.wait_for("sequence.state", 5, lambda d: d["state"] == "paused")
        assert rig.runner.state == "paused" and len(frames) == 1
        rig.runner.resume()
        assert rig.runner.wait(20)
        fin = rig.rec.topics("mosaic.finished")[-1]
        assert fin["completed"] and fin["skipped"] == ["P21", "P22"] and fin["done"] == ["P11", "P12"]
        assert rig.runner.progress.panels["P21"].frames == 1
        assert "P22" not in frames
        # a plan whose panels moved refuses the stored progress
        moved = MosaicPlan.from_dict({**plan.to_dict(), "overlap": 0.3})
        with pytest.raises(ValueError):
            Progress.load(progress_path(path), moved)
        with pytest.raises(MosaicError):
            rig.runner.start(MosaicPlan.from_dict({**plan.to_dict(), "template": None}), path)
    finally:
        rig.close()


# --- end to end on the sky simulator ----------------------------------------------------------
from mosaic.core.skysim import StarCatalogue  # noqa: E402
from mosaic.core.solver import AstrometryNet  # noqa: E402

catalogue = StarCatalogue()
solver = AstrometryNet()
needs_index = pytest.mark.skipif(not catalogue.available() or not solver.available(),
                                 reason=catalogue.why_unavailable() or solver.why_unavailable())


@needs_index
def test_m42_2x2_on_the_sky_simulator(tmp_path):
    from test_pointing import Rig as PointingRig
    rig = PointingRig(solver)
    try:
        rig.profile.storage_root = str(tmp_path / "frames")
        seq = Sequencer(rig.bus, rig.camera, Storage(rig.profile))
        runner = MosaicRunner(rig.bus, rig.pointing, seq, tolerance_arcsec=30, solve_exposure_s=0.2)
        w, h = panel_size(rig.profile)
        plan = MosaicPlan(name="M42", ra=M42[0], dec=M42[1], rows=2, cols=2, panel_width_deg=w,
                          panel_height_deg=h, camera_rotation_deg=15.0, object="M42")
        plan.set_template(Sequence(steps=[Step(count=2, exposure_s=0.05, roi=ROI)]))
        plan.resolve_order("top-left")
        truth = {}

        def on_saved(topic, path, **_):          # where the telescope REALLY pointed for each frame
            truth[path] = rig.sims[-1].true_pointing()
        rig.bus.subscribe("sequence.saved", on_saved)
        runner.start(plan, tmp_path / "m42.json")
        assert runner.wait(150)
        fin = rig.rec.topics("mosaic.finished")[-1]
        assert fin["completed"] and len(fin["done"]) == 4, fin["message"]
        centred = [d for d in rig.rec.topics("pointing.finished") if d["operation"] == "center"]
        assert len(centred) == 4 and all(d["success"] for d in centred)
        prog = runner.progress
        for p in plan.panels():
            pp = prog.panels[p.id]
            assert pp.state == "done" and pp.frames == 2 and pp.solved["residual_arcsec"] <= 30
            assert abs(pp.solved["rotation_deg"] - 15.0) < 0.5
            for f in pp.files:
                _, hdr = read_fits(f)
                assert hdr["MOSPANEL"] == p.id and hdr["MOSOBJ"] == "M42"
                # ROI window centre vs sensor centre: (1528 - 1527.5, 1024 - 1023.5) px, negligible
                assert astro.separation_deg(*truth[f], p.ra, p.dec) * 3600 < 45
        assert rig.camera.settings.roi is None                 # the full frame was given back for solving
        print("centring per panel (iterations, residual):",
              [(d["iterations"], round(d["residual_arcsec"], 1)) for d in centred],
              "solves:", len(rig.rec.topics("pointing.solved")))
    finally:
        rig.close()
