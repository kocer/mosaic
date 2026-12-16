"""Regression tests for the cross-module review (REVIEW.md, findings 1-10 and 12; the GUI parts of 2,
5, 7, 8, 9 and 10, and findings 11 and 13 are in test_gui_integration_fixes.py). Timing is injected
through hooks (event subscribers, monkeypatched functions, gates inside the camera's snap) so no
test depends on a race being won or lost; a call that the unfixed code would never return from
runs on a daemon thread (`bounded`). Windows-only problems are emulated (a `resource` module that
fails to import, `solver._windows()`, fake Popen/taskkill)."""
import inspect
import os
import stat
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from mosaic.core import calibration, mosaicrun, solver as solver_mod
from mosaic.core import sequence as sq
from mosaic.core.camera import CameraBusy, CameraDevice
from mosaic.core.events import Bus
from mosaic.core.fitsio import read_fits
from mosaic.core.mosaicplan import MosaicPlan
from mosaic.core.mosaicrun import MosaicRunner, Progress
from mosaic.core.pointing import Pointing
from mosaic.core.profile import Profile
from mosaic.core.sequence import Sequence, Sequencer, Step
from mosaic.core.solver import AstrometryNet, Solution, SolveError
from mosaic.core.storage import Storage
from qhy178 import Settings
from qhy178.camera import StreamError
from qhy178.sim import SimTransport

from test_core import Recorder
from test_mosaicrun import ROI, Rig, make_plan

FAST = dict(exposure_us=10_000, roi=ROI)


# --- helpers ---------------------------------------------------------------------------------------------
class StubMount:
    """Just enough of MountDevice for Pointing.center; counts gotos."""
    connected = True

    def __init__(self):
        self.gotos = 0

    def require(self):
        if not self.connected:
            raise RuntimeError("mount not connected")
        return self

    def goto(self, ra, dec):
        self.gotos += 1

    def slewing(self):
        return False

    def read_position(self):
        return None

    def sync(self, ra, dec):
        pass

    def stop(self):
        pass


class TargetSolver:
    """'Solves' every frame at the coordinates Pointing.center was asked for."""
    target = (0.0, 0.0)

    def solve(self, image, **kw):
        h, w = image.shape
        s = Solution(*self.target, 1.24, 0.0, False, 1.05, 0.7, (h, w))
        s.pixel_to_sky = lambda x, y: self.target
        return s


class RealRig:
    """MosaicRunner on the real Pointing and Sequencer (stub mount, stub solver, simulated camera)."""

    def __init__(self, tmp_path, solver=None):
        self.bus = Bus()
        self.rec = Recorder(self.bus)
        self.profile = Profile(focal_length_mm=400.0, storage_root=str(tmp_path / "frames"))
        self.camera = CameraDevice(self.bus, transport_factory=lambda: SimTransport(time_scale=0.02))
        self.camera.connect(settings=Settings(**FAST))
        self.mount = StubMount()
        self.solver = solver or TargetSolver()
        self.pointing = Pointing(self.bus, self.camera, self.mount, self.solver, self.profile, settle_s=0)
        orig = self.pointing.center

        def center(ra, dec, **kw):
            self.solver.target = (ra, dec)
            return orig(ra, dec, **kw)
        self.pointing.center = center
        self.sequencer = Sequencer(self.bus, self.camera, Storage(self.profile))
        self.runner = MosaicRunner(self.bus, self.pointing, self.sequencer)

    def close(self):
        if self.camera.connected:
            self.camera.disconnect()


def bounded(fn, timeout=10.0):
    """Run fn() on a daemon thread; (finished, result or exception). A defect that makes fn spin
    forever fails the test instead of hanging the suite."""
    out = []

    def run():
        try:
            out.append(fn())
        except BaseException as e:     # noqa: BLE001
            out.append(e)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    return (not t.is_alive()), (out[0] if out else None)


class WaitSignal(threading.Event):
    """An Event that reports (`blocked`) when a thread starts waiting on it while it is clear: a
    deterministic "the worker is now parked here" signal."""

    def __init__(self):
        super().__init__()
        self.blocked = threading.Event()

    def wait(self, timeout=None):
        if not self.is_set():
            self.blocked.set()
        return super().wait(timeout)


def light_files(root):
    return sorted(str(p) for p in Path(root).rglob("*.fits") if "LIGHT" in p.parts)


def tiny_plan(rows=2, cols=3, frames=2):
    plan = MosaicPlan(name="cascade", ra=83.82, dec=-5.39, rows=rows, cols=cols, panel_width_deg=1.05,
                      panel_height_deg=0.70)
    plan.resolve_order("top-left")
    return plan, Sequence(steps=[Step(count=frames, exposure_s=0.01, roi=ROI)])


# --- 1. long targets ------------------------------------------------------------------------------------
def test_long_target_names_keep_the_sequence_number(tmp_path):
    bus = Bus()
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.02))
    dev.connect(settings=Settings(**FAST))
    seqr = Sequencer(bus, dev, Storage(Profile(storage_root=str(tmp_path / "frames"))))
    target = "NGC7000_North_America_and_Pelican_2x3_mosaic_P12"         # what MosaicRunner builds
    seqr.start(Sequence(target=target, steps=[Step(count=3, exposure_s=0.01, roi=ROI)]))
    finished = seqr.wait(10)
    files = light_files(tmp_path / "frames")
    owner = dev.owner
    if finished:
        dev.disconnect()
    assert finished, f"the sequencer is stuck after {len(files)} file(s); camera owner {owner}"
    assert len(files) == 3 and len(set(files)) == 3
    assert all(len(Path(f).stem) <= 64 and "P12" in Path(f).stem for f in files)
    assert [Path(f).stem[-4:] for f in files] == ["0001", "0002", "0003"]


@pytest.mark.parametrize("template", ["{target}_{type}", "{target}_{seq!s:.0}",
                                      "{target}_{type}_{exposure}_g{gain}_{seq:04d}"])
def test_file_names_never_repeat_and_the_name_loop_is_bounded(tmp_path, template):
    prof = Profile(storage_root=str(tmp_path / "frames"), name_template=template)
    st = Storage(prof)
    s = Settings(**FAST)
    target = "NGC7000_North_America_and_Pelican_Nebulae_2x3_mosaic_P12"     # 56 chars
    paths = []
    for _ in range(3):
        finished, p = bounded(lambda: st.next_path(target, "LIGHT", s, 1.0), timeout=5)
        assert finished, "next_path spins forever looking for a free name"
        assert isinstance(p, Path), p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
        paths.append(p)
    assert len(set(paths)) == 3 and all(len(p.stem) <= 64 for p in paths), paths
    assert all("P12" in p.stem for p in paths), paths       # the panel id survives the length cut


def test_next_path_gives_up_instead_of_looping_forever(tmp_path, monkeypatch):
    from mosaic.core import storage
    st = Storage(Profile(storage_root=str(tmp_path / "frames")))
    monkeypatch.setattr(storage.Path, "exists", lambda self: True)       # every name is taken
    monkeypatch.setattr(storage, "MAX_SEQ_TRIES", 50, raising=False)
    finished, res = bounded(lambda: st.next_path("M42", "LIGHT", Settings(**FAST), 1.0), timeout=5)
    assert finished, "next_path spins forever when every name is taken"
    assert isinstance(res, OSError), res


# --- 2. systemic failures --------------------------------------------------------------------------------
def test_camera_lost_stops_the_mosaic_and_a_rerun_finishes_it(tmp_path):
    rig = RealRig(tmp_path)
    plan, tmpl = tiny_plan()
    path = tmp_path / "cascade.json"
    plan.save(path)

    def on_panel(topic, panel, state, **_):     # mosaic thread: the USB cable is pulled after P11
        if state == "done" and rig.camera.connected:
            rig.camera.disconnect("USB cable pulled")
    unsub = rig.bus.subscribe("mosaic.panel", on_panel)
    rig.runner.start(plan, path, template=tmpl)
    assert rig.runner.wait(30)
    unsub()
    fin = rig.rec.topics("mosaic.finished")[-1]
    states = {pid: pp.state for pid, pp in rig.runner.progress.panels.items()}
    assert not fin["completed"] and fin["done"] == ["P11"], fin
    assert fin["failed"] == [], states                          # nothing was the panels' fault
    assert all(s == "planned" for pid, s in states.items() if pid != "P11"), states
    assert "camera" in fin["message"], fin["message"]

    rig.camera.connect(settings=Settings(**FAST))               # plugged back in
    rig.runner.start(plan, path, template=tmpl)
    assert rig.runner.wait(60)
    fin = rig.rec.topics("mosaic.finished")[-1]
    assert fin["completed"] and len(fin["done"]) == 6, fin["message"]
    rig.close()


def test_mount_lost_stops_the_mosaic_and_leaves_the_panels_planned(tmp_path):
    rig = RealRig(tmp_path)
    plan, tmpl = tiny_plan()

    def on_panel(topic, panel, state, **_):     # mosaic thread: the mount's cable is pulled after P11
        if state == "done":
            rig.mount.connected = False
    rig.bus.subscribe("mosaic.panel", on_panel)
    rig.runner.start(plan, None, template=tmpl)
    assert rig.runner.wait(30)
    fin = rig.rec.topics("mosaic.finished")[-1]
    states = {pid: pp.state for pid, pp in rig.runner.progress.panels.items()}
    assert fin["done"] == ["P11"] and fin["failed"] == [], (fin, states)
    assert all(s == "planned" for pid, s in states.items() if pid != "P11"), states
    assert "mount" in fin["message"], fin["message"]
    rig.close()


def test_stream_error_mid_panel_stops_the_run_and_keeps_the_frames(tmp_path):
    rig = RealRig(tmp_path)
    plan, tmpl = tiny_plan(rows=1, cols=3, frames=3)
    saved = []
    orig_snap = rig.camera.cam.snap

    def snap(*a, **kw):
        if len(saved) == 4:                     # P11 done (3), one frame into P12
            raise StreamError("USB transfer failed")
        return orig_snap(*a, **kw)
    rig.camera.cam.snap = snap
    rig.bus.subscribe("sequence.saved", lambda t, path, **_: saved.append(path))
    rig.runner.start(plan, None, template=tmpl)
    assert rig.runner.wait(30)
    panels = rig.runner.progress.panels
    p2 = plan.ordered_panels()[1].id
    fin = rig.rec.topics("mosaic.finished")[-1]
    assert not fin["completed"]
    assert panels[p2].state == "planned" and panels[p2].frames == 1, (panels[p2].state, panels[p2].frames)
    assert panels[plan.ordered_panels()[2].id].state == "planned"
    rig.close()


def test_missing_solver_stops_the_run_at_the_first_panel(tmp_path):
    empty = tmp_path / "no-index"
    empty.mkdir()
    rig = RealRig(tmp_path, solver=AstrometryNet(index_dir=empty, solve_field=str(tmp_path / "no-solve-field")))
    rig.pointing.center = Pointing.center.__get__(rig.pointing)           # no target trick needed
    plan, tmpl = tiny_plan()
    rig.runner.start(plan, None, template=tmpl)
    assert rig.runner.wait(30)
    states = {pp.state for pp in rig.runner.progress.panels.values()}
    fin = rig.rec.topics("mosaic.finished")[-1]
    assert states == {"planned"}, rig.runner.progress.panels
    assert not fin["completed"] and "index files" in fin["message"], fin["message"]
    rig.close()


def test_consecutive_panel_failures_stop_the_run_and_leave_the_panels_resumable(tmp_path):
    rig = Rig(tmp_path, results=[False] * 50)
    rig.runner.center_attempts = 1
    rig.runner.max_consecutive_failures = 3
    plan = make_plan(rows=2, cols=3, frames=1)
    rig.runner.start(plan, None)
    assert rig.runner.wait(30)
    assert len(rig.pointing.calls) == 3
    fin = rig.rec.topics("mosaic.finished")[-1]
    assert not fin["completed"] and "in a row" in fin["message"]
    assert {pp.state for pp in rig.runner.progress.panels.values()} == {"planned"}
    rig.close()


def test_retry_failed_panels_keeps_the_frames_taken(tmp_path):
    rig = Rig(tmp_path)
    plan = make_plan(rows=1, cols=2, frames=3)
    prog = Progress.fresh(plan)
    pp = prog.panels["P11"]
    pp.state, pp.frames, pp.files, pp.attempts = "failed", 2, ["a.fits", "b.fits"], 2
    prog.panels["P12"].state = "done"
    prog.panels["P12"].frames = 3
    rig.runner.load(plan)
    rig.runner.progress = prog
    assert rig.runner.retry_failed() == ["P11"]
    assert pp.state == "planned" and pp.frames == 2 and pp.files == ["a.fits", "b.fits"]
    rig.runner.start(plan, None, progress=prog)
    assert rig.runner.wait(20)
    assert pp.state == "done" and pp.frames == 3
    assert len(rig.rec.topics("sequence.saved")) == 1           # only the missing frame
    rig.close()


# --- 3. calibration without `resource` (Windows) ------------------------------------------------------------
def _bias_frames(tmp_path, n=5):
    bus = Bus()
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.02))
    dev.connect(settings=Settings(**FAST))
    seqr = Sequencer(bus, dev, Storage(Profile(storage_root=str(tmp_path / "frames"))))
    seqr.start(Sequence(steps=[Step("BIAS", count=n, exposure_s=0.0, roi=ROI)]))
    assert seqr.wait(30)
    dev.disconnect()
    return sorted(str(p) for p in (tmp_path / "frames").rglob("BIAS/*.fits"))


@pytest.mark.parametrize("use_process", [True, False])
def test_master_build_works_without_the_resource_module(tmp_path, monkeypatch, use_process):
    paths = _bias_frames(tmp_path)
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "resource.py").write_text("raise ImportError(\"No module named 'resource'\")\n")
    monkeypatch.syspath_prepend(str(shim))                  # the spawned worker gets this sys.path
    monkeypatch.setitem(sys.modules, "resource", None)      # and here: `import resource` fails
    bus = Bus()
    out = []
    bus.subscribe("calibration.build", lambda t, **d: out.append((d["state"], d["message"])))
    mb = calibration.MasterBuilder(bus, calibration.Library(str(tmp_path / "frames")), use_process=use_process)
    mb.start("BIAS", paths)
    assert mb.wait(60), "the builder never finished"
    assert out[-1][0] == "done", out[-1]


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")   # the helper dies on purpose
def test_thread_build_reports_a_dead_helper_thread(tmp_path, monkeypatch):
    paths = _bias_frames(tmp_path)

    def dies(*a, **kw):
        raise SystemExit("helper died before reporting")
    monkeypatch.setattr(calibration, "_build_entry", dies)
    bus = Bus()
    out = []
    bus.subscribe("calibration.build", lambda t, **d: out.append(d["state"]))
    mb = calibration.MasterBuilder(bus, calibration.Library(str(tmp_path / "frames")), use_process=False)
    mb.start("BIAS", paths)
    assert mb.wait(10), "MasterBuilder waits forever for a dead helper thread"
    assert out[-1] == "failed" and not mb.busy


# --- 4. Pointing.abort only aborts its own exposure -----------------------------------------------------------
class BlockingSolver:
    def __init__(self):
        self.started = threading.Event()

    def solve(self, image, cancel=None, **kw):
        self.started.set()
        while not cancel.is_set():
            time.sleep(0.005)
        raise SolveError("cancelled")


class NoMount:
    connected = False


def test_pointing_abort_leaves_a_sequence_exposure_alone(tmp_path):
    bus = Bus()
    done = []
    bus.subscribe("sequence.finished", lambda t, **d: done.append(d))
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.05))
    dev.connect(settings=Settings(**FAST))
    camera_aborts = []
    orig_abort = dev.cam.abort
    dev.cam.abort = lambda: (camera_aborts.append(threading.current_thread().name), orig_abort())
    exposing, release_snap = threading.Event(), threading.Event()
    orig_snap = dev.cam.snap

    def snap(*a, **kw):                      # the sequence's first exposure is in progress ...
        if not exposing.is_set():
            exposing.set()
            release_snap.wait(10)            # ... until the toolbar Solve has been aborted
        return orig_snap(*a, **kw)
    dev.cam.snap = snap
    seqr = Sequencer(bus, dev, Storage(Profile(storage_root=str(tmp_path / "frames"))))
    slv = BlockingSolver()
    pt = Pointing(bus, dev, NoMount(), slv, Profile())
    seqr.start(Sequence(target="M42", steps=[Step(count=2, exposure_s=0.2, roi=ROI)]))
    assert exposing.wait(10)
    errors = []

    def solve():
        try:
            pt.solve_image(np.zeros((64, 64), np.uint16))
        except Exception as e:     # noqa: BLE001
            errors.append(e)
    th = threading.Thread(target=solve)
    th.start()
    assert slv.started.wait(5)
    pt.abort()                               # Mount panel "Abort" during a toolbar Solve
    th.join(5)
    release_snap.set()
    assert errors and ("cancelled" in str(errors[0]) or "aborted" in str(errors[0])), errors
    assert "MainThread" not in camera_aborts, "Pointing.abort aborted an exposure it does not own"
    assert seqr.wait(20)
    assert done[-1]["completed"], done[-1]["message"]
    assert len(light_files(tmp_path / "frames")) == 2
    dev.disconnect()


# --- 5. Sequencer.start is atomic and per run --------------------------------------------------------------
def test_concurrent_sequencer_starts_cannot_both_succeed(tmp_path, monkeypatch):
    bus = Bus()
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.05))
    dev.connect(settings=Settings(**FAST))
    seqr = Sequencer(bus, dev, Storage(Profile(storage_root=str(tmp_path / "frames"))))
    a = Sequence(target="panelA", steps=[Step(count=2, exposure_s=0.05, roi=ROI)])
    b = Sequence(target="userB", steps=[Step(count=2, exposure_s=0.05, roi=ROI)])
    b_starting, b_done = threading.Event(), threading.Event()
    orig = sq.Sequence.validate

    def validate(self):
        if self is a:                        # hold A between the "already running?" check and the thread
            b_starting.wait(5)
            b_done.wait(1)                   # B's start returns at once unless start is atomic (then
        return orig(self)                    # B waits for A, and A goes on after this bounded wait)
    monkeypatch.setattr(sq.Sequence, "validate", validate)
    res = {}

    def go(s, before=None):
        if before:
            before.set()
        try:
            seqr.start(s)
            res[s.target] = "started"
        except Exception as e:     # noqa: BLE001
            res[s.target] = f"{type(e).__name__}: {e}"
        finally:
            if before:
                b_done.set()
    ta = threading.Thread(target=go, args=(a,))
    tb = threading.Thread(target=go, args=(b, b_starting))
    ta.start()
    tb.start()
    ta.join(10)
    tb.join(10)
    assert sorted(res.values()).count("started") == 1, res
    assert seqr.wait(20)
    assert dev.owner is None
    targets = {Path(f).parent.parent.name for f in light_files(tmp_path / "frames")}
    assert len(targets) == 1, targets
    dev.disconnect()


def test_each_sequence_run_owns_the_camera_with_its_own_token(tmp_path):
    bus = Bus()
    rec = Recorder(bus)
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.02))
    dev.connect(settings=Settings(**FAST))
    seqr = Sequencer(bus, dev, Storage(Profile(storage_root=str(tmp_path / "frames"))))
    for _ in range(2):
        seqr.start(Sequence(target="M42", steps=[Step(count=1, exposure_s=0.01, roi=ROI)]))
        assert seqr.wait(10)
    owners = [d["owner"] for d in rec.topics("camera.owner") if d["owner"] is not None]
    assert len(owners) == 2 and owners[0] != owners[1], owners
    assert all(o.startswith("sequence") for o in owners)
    dev.disconnect()


# --- 6. abort/skip between centring and capture; abort before Pointing.center begins -------------------------
@pytest.mark.parametrize("action", ["abort", "skip"])
def test_abort_or_skip_between_centring_and_capture(tmp_path, monkeypatch, action):
    rig = Rig(tmp_path)
    plan = make_plan(rows=1, cols=2, frames=5)
    orig = mosaicrun.panel_headers
    fired = []

    def headers(*a, **kw):                  # the mosaic thread, right between centring and capture
        if not fired:
            fired.append(1)
            getattr(rig.runner, action)()
        return orig(*a, **kw)
    monkeypatch.setattr(mosaicrun, "panel_headers", headers)
    rig.runner.start(plan, None)
    assert rig.runner.wait(30)
    p11 = rig.runner.progress.panels["P11"]
    if action == "abort":
        assert p11.state == "planned" and p11.frames == 0
        assert light_files(rig.profile.storage_root) == []
    else:
        assert p11.state == "skipped" and p11.frames == 0
        assert rig.runner.progress.panels["P12"].state == "done"
    rig.close()


def test_abort_just_before_the_centring_starts_reaches_pointing(tmp_path, monkeypatch):
    rig = RealRig(tmp_path)
    plan, tmpl = tiny_plan(rows=1, cols=2)
    orig = rig.runner._restore

    def restore(settings):                  # runs right before Pointing.center
        rig.runner.abort()
        return orig(settings)
    monkeypatch.setattr(rig.runner, "_restore", restore)
    rig.runner.start(plan, None, template=tmpl)
    assert rig.runner.wait(30)
    assert rig.mount.gotos == 0, "the centring ran although Abort was pressed before it began"
    assert {pp.state for pp in rig.runner.progress.panels.values()} == {"planned"}
    rig.close()


def test_center_with_a_set_cancel_event_does_nothing(tmp_path):
    rig = RealRig(tmp_path)
    ev = threading.Event()
    ev.set()
    res = Pointing.center(rig.pointing, 83.8, -5.4, cancel=ev)
    assert res.aborted and not res.success and rig.mount.gotos == 0
    rig.close()


@pytest.mark.parametrize("who", ["sequence", "pointing"])
def test_an_abort_just_before_the_snap_waits_is_not_lost(tmp_path, who):
    """The driver aborts only a snap that is already waiting; an abort that lands between the
    caller's own abort check and that wait used to be lost, and the whole exposure was taken."""
    bus = Bus()
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=1.0))
    dev.connect(settings=Settings(**FAST))
    seqr = Sequencer(bus, dev, Storage(Profile(storage_root=str(tmp_path / "frames"))))
    mount = StubMount()
    pt = Pointing(bus, dev, mount, TargetSolver(), Profile(focal_length_mm=400.0), settle_s=0)
    orig_snap = dev.cam.snap
    t_snap = []

    def snap(*a, **kw):                      # the abort arrives as the snap is about to start
        if not t_snap:
            (seqr.abort if who == "sequence" else pt.abort)()
        t0 = time.monotonic()
        try:
            return orig_snap(*a, **kw)
        finally:
            t_snap.append(time.monotonic() - t0)
    dev.cam.snap = snap
    if who == "sequence":
        seqr.start(Sequence(target="M42", steps=[Step(count=1, exposure_s=3.0, roi=ROI)]))
        assert seqr.wait(20)
        assert light_files(tmp_path / "frames") == [], "the aborted exposure was taken and saved"
    else:
        finished, res = bounded(lambda: pt.center(83.8, -5.4, exposure_s=3.0), timeout=20)
        assert finished and res.aborted, res
    assert t_snap and t_snap[0] < 2.0, f"the 3 s exposure ran for {t_snap} s after the abort"
    assert dev.owner is None
    dev.disconnect()


# --- 7. pause / resume re-centres -----------------------------------------------------------------------------
def test_pause_during_centring_recentres_on_resume(tmp_path):
    rig = Rig(tmp_path)
    rig.runner._resume = parked = WaitSignal()
    plan = make_plan(rows=1, cols=1, frames=3)
    orig = rig.pointing.center

    def center(ra, dec, **kw):
        if not rig.pointing.calls:
            rig.runner.pause()              # the user pauses while the panel is being centred
        return orig(ra, dec, **kw)
    rig.pointing.center = center
    rig.runner.start(plan, None)
    assert parked.blocked.wait(10), "the runner never paused"
    assert rig.rec.topics("sequence.saved") == []             # nothing shot while paused
    assert rig.camera.owner is None and not rig.pointing.busy
    rig.runner.resume()
    assert rig.runner.wait(20)
    pp = rig.runner.progress.panels["P11"]
    assert len(rig.pointing.calls) == 2, "Resume shot the panel without centring again"
    assert pp.state == "done" and pp.frames == 3
    rig.close()


def test_pause_during_capture_recentres_and_takes_only_missing_frames(tmp_path):
    rig = Rig(tmp_path)
    rig.sequencer._resume = parked = WaitSignal()
    plan = make_plan(rows=1, cols=1, frames=4)
    paused = threading.Event()

    def on_saved(topic, **_):
        if not paused.is_set():
            paused.set()
            rig.runner.pause()
    rig.bus.subscribe("sequence.saved", on_saved)
    rig.runner.start(plan, None)
    assert parked.blocked.wait(10), "the panel's sequence never paused"
    assert len(rig.rec.topics("sequence.saved")) == 1
    rig.runner.resume()
    assert rig.runner.wait(20)
    pp = rig.runner.progress.panels["P11"]
    assert len(rig.pointing.calls) == 2, "Resume went on shooting without centring again"
    assert pp.state == "done" and pp.frames == 4
    assert len(rig.rec.topics("sequence.saved")) == 4
    rig.close()


# --- 8. the mosaic's sequence is controlled by the mosaic only -------------------------------------------------
def test_sequence_controls_do_not_act_on_the_mosaic_sequence(tmp_path):
    rig = Rig(tmp_path)
    plan = make_plan(rows=1, cols=3, frames=3)
    refused = []

    def on_saved(topic, **_):
        if not refused:
            refused.append(None)

            def press():                   # Sequence panel "Abort" -> sequencer.abort()
                try:
                    rig.sequencer.abort()
                except Exception as e:     # noqa: BLE001
                    refused[0] = e
            t = threading.Thread(target=press)
            t.start()
            t.join(5)
    rig.bus.subscribe("sequence.saved", on_saved)
    rig.runner.start(plan, None)
    assert rig.runner.wait(30)
    states = {pid: (pp.state, pp.frames) for pid, pp in rig.runner.progress.panels.items()}
    assert states == {"P11": ("done", 3), "P12": ("done", 3), "P13": ("done", 3)}, states
    assert isinstance(refused[0], sq.SequenceBusy)
    rig.close()


def test_an_external_sequence_abort_is_a_mosaic_abort(tmp_path):
    rig = Rig(tmp_path)
    plan = make_plan(rows=1, cols=3, frames=3)
    hit = []

    def on_saved(topic, **_):
        if not hit:
            hit.append(1)
            kw = {"controller": rig.sequencer.controller} if "controller" in inspect.signature(
                rig.sequencer.abort).parameters else {}
            threading.Thread(target=rig.sequencer.abort, kwargs=kw).start()
    rig.bus.subscribe("sequence.saved", on_saved)
    rig.runner.start(plan, None)
    assert rig.runner.wait(30)
    p11 = rig.runner.progress.panels["P11"]
    fin = rig.rec.topics("mosaic.finished")[-1]
    assert p11.state == "planned" and p11.frames == 1
    assert fin["aborted"] and len(rig.pointing.calls) == 1
    rig.close()


# --- 9. solve-field's children die with it ----------------------------------------------------------------
def _fake_solve_field(tmp_path):
    script = tmp_path / "solve-field"
    script.write_text("#!/bin/sh\nsleep 300 &\necho $! > \"$CHILD_PID_FILE\"\nwait\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    index = tmp_path / "index"
    index.mkdir()
    (index / "index-0000.fits").write_bytes(b"")
    return script, index


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:                                     # a zombie is dead for our purposes
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return True


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
@pytest.mark.parametrize("how", ["cancel", "timeout"])
def test_cancelled_solve_kills_the_whole_process_tree(tmp_path, monkeypatch, how):
    script, index = _fake_solve_field(tmp_path)
    pid_file = tmp_path / "child.pid"
    monkeypatch.setenv("CHILD_PID_FILE", str(pid_file))
    s = AstrometryNet(index_dir=index, solve_field=str(script))
    cancel = threading.Event()
    if how == "cancel":
        threading.Timer(0.5, cancel.set).start()
        timeout = 60
    else:
        timeout = 0.5
    monkeypatch.setattr(solver_mod, "TIMEOUT_GRACE_S", 0.0, raising=False)
    with pytest.raises(SolveError):
        s.solve(np.zeros((32, 32), np.uint16), timeout_s=timeout, cancel=cancel)
    child = int(pid_file.read_text())
    deadline = time.monotonic() + 2
    while _alive(child) and time.monotonic() < deadline:
        time.sleep(0.02)
    alive = _alive(child)
    if alive:
        os.kill(child, 9)
    assert not alive, "solve-field's child survived the cancel"


def test_windows_kill_uses_a_process_group_and_taskkill_tree(monkeypatch):
    opts = solver_mod.popen_group_options(windows=True)
    assert opts.get("creationflags", 0) & getattr(solver_mod, "CREATE_NEW_PROCESS_GROUP", 0x200)
    assert "start_new_session" not in opts
    calls = []

    class Proc:
        pid = 4242

        def poll(self):
            return None if not calls else 1

        def wait(self, timeout=None):
            return 1

        def kill(self):
            calls.append(["kill"])
    monkeypatch.setattr(solver_mod.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    solver_mod.kill_process_tree(Proc(), windows=True)
    assert calls and calls[0][:1] == ["taskkill"] and "/T" in calls[0] and "/F" in calls[0] and "4242" in calls[0]


def test_solve_on_windows_starts_a_process_group_and_kills_the_tree(tmp_path, monkeypatch):
    """Windows emulated: `_windows()` says so, Popen and subprocess.run are fakes (nothing runs)."""
    index = tmp_path / "index"
    index.mkdir()
    (index / "index-0000.fits").write_bytes(b"")
    started, ran = [], []

    class FakeProc:
        pid = 31337

        def __init__(self, cmd, **kw):
            started.append(kw)
            self.alive = True

        def poll(self):
            return None if self.alive else 1

        def kill(self):
            ran.append(["kill"])
            self.alive = False

        def wait(self, timeout=None):
            return 1

    def run(cmd, **kw):
        ran.append(list(cmd))
        if "/T" in cmd:
            procs[-1].alive = False
    procs = []

    def popen(cmd, **kw):
        procs.append(FakeProc(cmd, **kw))
        return procs[-1]
    monkeypatch.setattr(solver_mod, "_windows", lambda: True, raising=False)
    monkeypatch.setattr(solver_mod.subprocess, "Popen", popen)
    monkeypatch.setattr(solver_mod.subprocess, "run", run)
    cancel = threading.Event()
    cancel.set()                                       # cancelled while solve-field runs
    s = AstrometryNet(index_dir=index, solve_field=str(tmp_path / "solve-field.exe"))
    with pytest.raises(SolveError):
        s.solve(np.zeros((32, 32), np.uint16), timeout_s=5, cancel=cancel)
    flags = started[0].get("creationflags", 0)
    assert flags & 0x00000200, f"solve-field was not started in its own process group: {started[0]}"
    assert "start_new_session" not in started[0]
    assert ran and ran[0][:1] == ["taskkill"] and "/T" in ran[0] and "/F" in ran[0] and "31337" in ran[0], ran


@pytest.mark.parametrize("missing", [False, True])
def test_windows_kill_falls_back_to_kill_without_taskkill(monkeypatch, missing):
    calls = []

    class Proc:
        pid = 4242
        alive = True

        def poll(self):
            return None if self.alive else 1

        def wait(self, timeout=None):
            return 1

        def kill(self):
            calls.append(["kill"])
            self.alive = False

    def run(cmd, **kw):
        calls.append(cmd)
        if missing:
            raise FileNotFoundError("taskkill")
    monkeypatch.setattr(solver_mod.subprocess, "run", run)
    solver_mod.kill_process_tree(Proc(), windows=True)
    assert calls[0][0] == "taskkill" and calls[-1] == ["kill"]


# --- 10. camera ownership is enforced --------------------------------------------------------------------
def test_camera_state_changes_respect_the_owner(tmp_path):
    bus = Bus()
    rec = Recorder(bus)
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.02))
    dev.connect(settings=Settings(**FAST))
    dev.acquire("pointing")
    with pytest.raises(CameraBusy):
        dev.set(roi=None, bin=2)                         # the Camera panel while Pointing owns it
    assert dev.settings.bin == 1
    dev.set(owner="pointing", exposure_us=20_000)        # the owner may
    with pytest.raises(CameraBusy):
        dev.disconnect()
    assert dev.connected
    assert dev.abort("someone else") is False
    dev.release("pointing")
    dev.set(bin=2)                                       # nobody owns it: fine
    owners = [(d["owner"], d["previous"]) for d in rec.topics("camera.owner")]
    assert owners == [("pointing", None), (None, "pointing")], owners
    dev.disconnect()


def test_nobody_can_take_the_camera_while_it_is_being_disconnected(tmp_path):
    bus = Bus()
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.02))
    dev.connect(settings=Settings(**FAST))
    seqr = Sequencer(bus, dev, Storage(Profile(storage_root=str(tmp_path / "frames"))))
    orig_stop_live = dev.stop_live
    outcome = []

    def stop_live():                         # inside disconnect: the Sequence panel's Run lands now
        try:
            seqr.start(Sequence(target="M42", steps=[Step(count=1, exposure_s=0.01, roi=ROI)]))
            outcome.append("started")
        except Exception as e:     # noqa: BLE001
            outcome.append(e)
        return orig_stop_live()
    dev.stop_live = stop_live
    dev.disconnect()
    seqr.wait(10)
    assert outcome and isinstance(outcome[0], CameraBusy), outcome
    assert not dev.connected and dev.owner is None


def test_only_the_owner_exposes_and_aborts(tmp_path):
    bus = Bus()
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.02))
    dev.connect(settings=Settings(**FAST))
    aborted = []
    orig = dev.cam.abort
    dev.cam.abort = lambda: (aborted.append(1), orig())
    dev.acquire("sequence:1")
    with pytest.raises(CameraBusy):
        dev.expose("pointing")
    dev.abort("pointing")
    assert aborted == [], "a non-owner interrupted the owner's exposure"
    assert dev.expose("sequence:1") is not None
    dev.release("sequence:1")
    dev.disconnect()


def test_live_view_settings_still_apply(tmp_path):
    bus = Bus()
    dev = CameraDevice(bus, transport_factory=lambda: SimTransport(time_scale=0.02))
    dev.connect(settings=Settings(**FAST))
    dev.start_live()
    try:
        dev.set(exposure_us=20_000)
        assert dev.settings.exposure_us == 20_000
    finally:
        dev.disconnect()


# --- 12. stacks keep the mosaic keywords and the reference WCS; assembly uses MOSPRA/MOSPDEC ----------------
def test_stack_keeps_mosaic_keywords_and_reference_wcs(tmp_path):
    from mosaic.core.mosaicrun import panel_headers
    from mosaic.core.stacking import _write_stack
    plan = MosaicPlan(name="m42", ra=83.82, dec=-5.39, rows=2, cols=2, panel_width_deg=1.05, panel_height_deg=0.70)
    p = plan.panels()[0]
    ref = {"OBJECT": "m42_P11", "GAIN": 30, "FOCALLEN": 400.0, "XPIXSZ": 2.4,
           **{k: v[0] for k, v in panel_headers(plan, p, 4.0).items()},
           "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRVAL1": 83.8, "CRVAL2": -5.4, "CRPIX1": 4.5,
           "CRPIX2": 4.5, "CD1_1": -3e-4, "CD1_2": 0.0, "CD2_1": 0.0, "CD2_2": 3e-4}
    rec = dict(nframes=3, method="average", total_exposure_s=30.0, normalization="additive+scale", weighting="noise",
               registration_model="similarity", interpolation="lanczos4", reference="/x/a.fits", rejected_fraction=0.0,
               kappa_low=None, frames_start=None, created=1.7e9, id="s1", frames=[])
    out = tmp_path / "stack.fits"
    _write_stack(out, np.zeros((8, 8), np.float32), np.ones((8, 8), np.float32), rec, ref)
    _, hdr = read_fits(out)
    mos = sorted(k for k in ref if k.startswith("MOS"))
    assert sorted(k for k in hdr if k.startswith("MOS")) == mos
    assert hdr["MOSPANEL"] == p.id and abs(hdr["MOSPRA"] - round(p.ra, 6)) < 1e-9
    assert hdr["CRVAL1"] == 83.8 and hdr["CTYPE2"] == "DEC--TAN" and hdr["CD2_2"] == 3e-4


def test_stacking_pipeline_keeps_mosaic_keywords(tmp_path):
    import datetime as dt
    from mosaic.core import stacking as stk
    from mosaic.core.mosaicrun import panel_headers
    from qhy178.io import write_fits
    from starfield import frame_matrix, render, stars_in_ref, to_frame
    plan = MosaicPlan(name="m42", ra=83.82, dec=-5.39, rows=2, cols=2, panel_width_deg=1.05, panel_height_deg=0.70)
    panel = plan.panels()[1]
    mos = {k: v[0] for k, v in panel_headers(plan, panel, 6.0).items()}
    rng = np.random.default_rng(11)
    shape = (160, 200)
    xy, flux = stars_in_ref(rng, 50, shape, flux=(3e3, 6e4))
    t0 = dt.datetime(2026, 12, 1, 20, 0, 0, tzinfo=dt.timezone.utc)
    paths = []
    for i in range(4):
        m = frame_matrix(dx=rng.uniform(-3, 3), dy=rng.uniform(-3, 3), rot_deg=0.3 * i, centre=(100, 80))
        img = render(shape, to_frame(m, xy), flux, bg=500.0, noise=5.0, rng=rng)
        hdr = {"EXPTIME": 10.0, "GAIN": 30, "OFFSET": 10, "BITDEPTH": 16, "XBINNING": 1, "YBINNING": 1,
               "XORGSUBF": 0, "YORGSUBF": 0, "FRAMETYP": "LIGHT", "OBJECT": f"m42_{panel.id}",
               "DATE-OBS": (t0 + dt.timedelta(seconds=15 * i)).strftime("%Y-%m-%dT%H:%M:%S.%f"), **mos}
        path = tmp_path / "lights" / f"m42_{panel.id}_{i:04d}.fits"
        path.parent.mkdir(exist_ok=True)
        write_fits(path, np.clip(np.round(img), 0, 65535).astype(np.uint16), hdr)
        paths.append(path)
    out = tmp_path / "stacks" / "panel.fits"
    rec, _img = stk.stack(paths, out, stk.StackOptions(workers=0))
    _, hdr = read_fits(out)
    assert {k for k in hdr if k.startswith("MOS")} == set(mos), sorted(k for k in hdr if k.startswith("MOS"))
    assert hdr["MOSPANEL"] == panel.id and hdr["MOSPRA"] == mos["MOSPRA"] and hdr["MOSPDEC"] == mos["MOSPDEC"]
    assert rec.get("binning") == 1


def test_assembly_solves_a_panel_near_its_planned_centre():
    from mosaic.core import assembly

    class Panel:
        name = "p.fits"
        header = {"FOCALLEN": 400.0, "XPIXSZ": 2.4, "XBINNING": 1, "MOSPRA": 84.1, "MOSPDEC": -5.0,
                  "NAXIS1": 3056, "NAXIS2": 2048}
        solution = None

        def set_wcs(self, h, source):
            self.wcs_source = source

    calls = []

    class Solver:
        def solve(self, image, **kw):
            calls.append(kw)
            s = Solution(84.1, -5.0, 1.24, 0.0, False, 1.05, 0.7, image.shape)
            s.header = {}
            return s
    assembly.solve_panel(Panel(), np.zeros((64, 96), np.float32), [], Solver(), 30.0, lambda: False)
    assert calls[0].get("ra") == 84.1 and calls[0].get("dec") == -5.0, calls[0]
    assert calls[0].get("scale_arcsec") and calls[0]["radius_deg"] <= 3.0
