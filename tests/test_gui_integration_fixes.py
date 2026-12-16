"""Offscreen GUI regressions of the cross-module review (REVIEW.md): controls gated on camera
ownership and on a running mosaic (findings 5, 7, 8, 10), "Retry failed" (2), closing the window
waits for a cancelled solve (9), the panel field frozen once a plan is saved (11), and the binning
of frame-less images in the viewer (13)."""
import os
import time

import numpy as np
import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtTest, QtWidgets  # noqa: E402

from mosaic.core.mosaicrun import Progress, progress_path  # noqa: E402
from mosaic.core.pointing import Solved  # noqa: E402
from mosaic.core.solver import Solution  # noqa: E402
from qhy178 import Settings  # noqa: E402
from qhy178.sim import SimTransport  # noqa: E402


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path))
    from mosaic.gui.mainwindow import Context, MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ctx = Context(app, transport_factory=lambda: SimTransport(time_scale=0.02))
    ctx.profile.storage_root = str(tmp_path / "frames")
    ctx.profile.focal_length_mm = 400.0
    win = MainWindow(ctx)
    win.show()
    win._toggle_stars(False)
    yield win
    win.close()


def wait_for(cond, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QtTest.QTest.qWait(20)
        if cond():
            return True
    return False


def settle():
    QtTest.QTest.qWait(80)


def test_camera_panel_follows_camera_ownership(window):
    ctx, cam = window.ctx, window.camera_panel
    ctx.device.connect(settings=Settings(exposure_us=10_000))
    assert wait_for(lambda: cam.settings_box.isEnabled())
    ctx.device.acquire("pointing")                 # a centring (or a mosaic) owns the camera
    settle()
    assert not cam.settings_box.isEnabled() and not cam.live_btn.isEnabled()
    assert not cam.connect_btn.isEnabled(), "Disconnect is offered while another owner holds the camera"
    ctx.device.release("pointing")
    assert wait_for(lambda: cam.settings_box.isEnabled() and cam.connect_btn.isEnabled())
    # a sequence holds the camera: no centring from the Mount panel either
    mp = window.mount_panel
    ctx.mount.connect(None, sim=True)
    assert wait_for(lambda: mp.center_btn.isEnabled() and mp.solve_sync_btn.isEnabled())
    ctx.device.acquire("sequence:7")
    settle()
    assert not mp.center_btn.isEnabled() and not mp.solve_sync_btn.isEnabled()
    assert not cam.settings_box.isEnabled() and not cam.connect_btn.isEnabled()
    ctx.device.release("sequence:7")
    assert wait_for(lambda: mp.center_btn.isEnabled() and cam.settings_box.isEnabled())
    ctx.mount.disconnect()
    ctx.device.disconnect()


def test_controls_are_gated_while_a_mosaic_runs(window):
    ctx = window.ctx
    ctx.device.connect(settings=Settings(exposure_us=10_000))
    ctx.mount.connect(None, sim=True)
    sp, mp, cam = window.sequence_panel, window.mount_panel, window.camera_panel
    assert wait_for(lambda: sp.run_btn.isEnabled() and mp.goto_btn.isEnabled() and mp.center_btn.isEnabled())
    # between two panels: the mosaic runs, but neither the camera nor Pointing is busy
    ctx.bus.emit("mosaic.state", state="running", plan=None, panel="P11")
    settle()
    assert not sp.run_btn.isEnabled(), "Sequence Start is enabled while a mosaic runs"
    for w in (mp.goto_btn, mp.sync_btn, mp.center_btn, mp.solve_sync_btn, mp.connect_btn):
        assert not w.isEnabled(), w.text()
    assert mp.stop_btn.isEnabled()                 # STOP always stays available
    assert not cam.settings_box.isEnabled() and not cam.connect_btn.isEnabled()
    assert not window.solve_action.isEnabled()
    # the mosaic's own sequence: the Sequence panel must not pause or abort it
    ctx.bus.emit("sequence.state", state="running", sequence=None)
    settle()
    assert not sp.abort_btn.isEnabled() and not sp.pause_btn.isEnabled()
    ctx.bus.emit("sequence.state", state="idle", sequence=None)
    ctx.bus.emit("mosaic.state", state="idle", plan=None, panel=None)
    assert wait_for(lambda: sp.run_btn.isEnabled() and mp.goto_btn.isEnabled() and mp.center_btn.isEnabled()
                    and cam.settings_box.isEnabled() and window.solve_action.isEnabled())
    ctx.mount.disconnect()
    ctx.device.disconnect()


def _solved(w, h):
    return Solved(Solution(83.82, -5.39, 1.237, 15.0, False, w, h, (2048, 3056)), 83.82, -5.39, 1, "camera")


def test_panel_field_from_a_solution_is_frozen_once_the_plan_is_saved(window, tmp_path):
    ctx, mp = window.ctx, window.mosaic_panel
    ctx.pointing.last = ctx.pointing.last_camera = _solved(1.0501, 0.7034)
    mp.ra_in.setText("83.82")
    mp.dec_in.setText("-5.39")
    mp.fov_source.setCurrentIndex(1)
    mp.changed()
    path = tmp_path / "m42.json"
    prog = Progress.fresh(mp.plan, progress_path(path))         # last night's progress of this plan
    prog.panels["P11"].state, prog.panels["P11"].frames = "done", 20
    prog.save()
    mp.save_plan(path)
    assert mp.progress is not None and mp.progress.panels["P11"].frames == 20
    fp0 = mp.plan.fingerprint()
    # a centring of the run (or tomorrow's first solve) publishes a slightly different field
    ctx.pointing.last = ctx.pointing.last_camera = _solved(1.0504, 0.7036)
    ctx.bus.emit("pointing.finished", operation="center", success=True, aborted=False, message="", iterations=1,
                 residual_arcsec=3.0, solved=ctx.pointing.last, rotation_deg=15.0)
    settle()
    mp.hide()
    mp.show()                                     # showEvent refreshes the plan too
    settle()
    assert mp.plan.fingerprint() == fp0
    Progress.load(progress_path(path), mp.plan)   # does not raise
    assert mp.progress is not None and mp.progress.panels["P11"].frames == 20


def test_solve_view_uses_the_binning_of_the_image_on_screen(window, tmp_path, monkeypatch):
    from qhy178.io import write_fits
    ctx = window.ctx
    path = tmp_path / "binned.fits"
    write_fits(path, np.full((100, 150), 1000, np.uint16), {"XBINNING": 2, "YBINNING": 2})
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    window.open_fits()
    assert wait_for(lambda: window.viewer.image is not None and window.viewer.image.shape == (100, 150))
    calls = []
    monkeypatch.setattr(ctx.pointing, "solve_image", lambda image, **kw: calls.append((image.shape, kw)))

    def solve_binning(shape):
        assert wait_for(lambda: window.viewer.image is not None and window.viewer.image.shape == shape)
        n = len(calls)
        window.solve_view()
        assert wait_for(lambda: len(calls) > n)
        return calls[-1][1]["binning"]
    assert solve_binning((100, 150)) == 2
    # a stack of 1x1 frames arrives (no Frame attached): not the opened file's 2x2
    stack = np.ones((120, 160), np.float32)
    ctx.bus.emit("stack.state", state="done", message="", record={"binning": 1}, image=stack)
    assert solve_binning((120, 160)) == 1
    # a live stack image whose binning is not known: no stale guess
    live = np.ones((130, 170), np.float32)
    ctx.bus.emit("stack.live", image=live, frames_used=2, frames_rejected=0, rejected=[], last={}, reference=None,
                 pending=0, total_exposure_s=2.0)
    ctx.live_stacker.enabled = True
    ctx.bus.emit("stack.live", image=live, frames_used=2, frames_rejected=0, rejected=[], last={}, reference=None,
                 pending=0, total_exposure_s=2.0)
    assert solve_binning((130, 170)) is None
    ctx.live_stacker.enabled = False


def test_retry_failed_button_requeues_failed_panels_with_their_frames(window, tmp_path):
    ctx, mp = window.ctx, window.mosaic_panel
    mp.ra_in.setText("83.82")
    mp.dec_in.setText("-5.39")
    mp.changed()
    path = tmp_path / "m42.json"
    prog = Progress.fresh(mp.plan, progress_path(path))
    pids = list(prog.panels)
    prog.panels[pids[0]].state, prog.panels[pids[0]].frames = "failed", 7       # camera lost mid-panel
    prog.panels[pids[0]].files = [f"f{i}.fits" for i in range(7)]
    prog.panels[pids[1]].state, prog.panels[pids[1]].frames = "done", 20
    prog.save()
    mp.save_plan(path)
    mp.retry_btn.click()
    settle()
    stored = Progress.load(progress_path(path), mp.plan)
    assert stored.panels[pids[0]].state == "planned" and stored.panels[pids[0]].frames == 7
    assert len(stored.panels[pids[0]].files) == 7
    assert stored.panels[pids[1]].state == "done"


def test_refused_disconnect_leaves_the_button_usable(window):
    ctx, cam = window.ctx, window.camera_panel
    ctx.device.connect(settings=Settings(exposure_us=10_000))
    assert wait_for(lambda: cam.connect_btn.isEnabled() and cam.connect_btn.text() == "Disconnect")
    errors = []
    ctx.error = errors.append
    ctx.device.acquire("pointing")
    ctx.device.release("pointing")                  # the panel saw both changes
    real = ctx.device.disconnect

    def refused(*a, **kw):                          # a centring took the camera just before the click
        from mosaic.core.camera import CameraBusy
        raise CameraBusy("cannot disconnect: the camera is in use by pointing")
    ctx.device.disconnect = refused
    try:
        cam.connect_btn.click()
        assert wait_for(lambda: errors)
        assert wait_for(lambda: cam.connect_btn.isEnabled()), "Disconnect stays greyed out after a refusal"
        assert ctx.device.connected
    finally:
        ctx.device.disconnect = real
        ctx.device.disconnect()


def test_closing_the_window_waits_for_a_cancelled_solve(window):
    """solve-field's tree is killed when a solve is cancelled; closing the window must wait for
    that instead of leaving the solve (and its children) running behind it."""
    import threading
    ctx = window.ctx
    started, cancelled = threading.Event(), []

    class SlowCancelSolver:                 # like solve-field: ending the process tree takes a while
        def solve(self, image, cancel=None, **kw):
            started.set()
            cancel.wait(30)
            cancelled.append(cancel.is_set())
            threading.Event().wait(0.5)     # killpg TERM -> grace -> KILL
            from mosaic.core.solver import SolveError
            raise SolveError("cancelled")
    ctx.pointing.solver = SlowCancelSolver()
    t = threading.Thread(target=lambda: _ignore(ctx.pointing.solve_image, np.zeros((64, 64), np.uint16)),
                         daemon=True)
    t.start()
    assert started.wait(10)
    window.close()
    assert cancelled == [True]
    assert not ctx.pointing.busy, "the window closed while the cancelled solve was still running"
    t.join(5)


def _ignore(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except Exception:     # noqa: BLE001
        pass
