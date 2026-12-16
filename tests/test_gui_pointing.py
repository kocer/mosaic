"""Offscreen GUI: sky-simulator camera + simulated mount, centre on M42 from the Mount panel,
the solution overlay, the Solve action and the Equipment dialog's solved focal length."""
import os
import time

import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtGui, QtTest, QtWidgets  # noqa: E402

from mosaic.core import astro  # noqa: E402
from mosaic.core.skysim import StarCatalogue  # noqa: E402
from mosaic.core.solver import AstrometryNet  # noqa: E402

_cat, _solver = StarCatalogue(), AstrometryNet()
pytestmark = pytest.mark.skipif(not _cat.available() or not _solver.available(),
                                reason=_cat.why_unavailable() or _solver.why_unavailable())
_cat.close()

M42 = (83.8221, -5.3911)


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path))
    from mosaic.gui.mainwindow import Context, MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ctx = Context(app)
    ctx.profile.storage_root = str(tmp_path / "frames")
    ctx.profile.focal_length_mm = 400.0                 # the sky simulator's default optics
    ctx.sky_sim_options = {"time_scale": 0.05}
    ctx.sim_mount().slew_deg_s = 300.0
    ctx.pointing.settle_s = 0.0
    win = MainWindow(ctx)
    win.show()
    yield win
    win.close()


def wait_for(cond, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QtTest.QTest.qWait(20)
        if cond():
            return True
    return False


def test_center_on_m42_from_the_mount_panel(window):
    ctx = window.ctx
    events = []
    ctx.bus.subscribe("pointing.*", lambda t, **d: events.append((t, d)))
    cam, mp = window.camera_panel, window.mount_panel
    cam.sim.setChecked(True)
    assert cam.sim_source.isEnabled() and cam.sim_source.model().item(1).isEnabled()
    cam.sim_source.setCurrentIndex(1)
    cam.connect_btn.click()
    assert wait_for(lambda: ctx.device.connected), "camera did not connect"
    assert type(ctx.device.cam.t).__name__ == "SkySimTransport" and ctx.device.sim
    assert not mp.center_btn.isEnabled()                 # needs the mount too
    mp.port.setCurrentText("Simulated mount")
    mp.connect_btn.click()
    assert wait_for(lambda: ctx.mount.connected and mp.center_btn.isEnabled())

    mp.find.setText("M42")
    mp.find_object()
    mp.solve_exposure.setValue(0.2)
    mp.center_btn.click()
    assert wait_for(lambda: not mp.center_btn.isEnabled())          # busy
    assert mp.abort_btn.isEnabled()
    assert wait_for(lambda: any(t == "pointing.finished" for t, _ in events), 60), mp.solve_info.text()
    fin = [d for t, d in events if t == "pointing.finished"][-1]
    assert fin["success"] and fin["iterations"] <= 3, fin["message"]
    assert wait_for(lambda: mp.center_btn.isEnabled())
    assert "centred within" in mp.solve_info.text() and "field rotation" in mp.solve_info.text()
    assert mp.solve_progress.format() == "done"
    sim = ctx.device.cam.t
    assert astro.separation_deg(*sim.true_pointing(), *M42) * 3600 <= 30        # really on target

    # the solved frame is on screen with its overlay
    v = window.viewer
    assert wait_for(lambda: v.image is not None and v.overlay_visible)
    assert v.wcs_label.textItem.toPlainText().startswith("05h35m")
    assert "rot 15.0" in v.wcs_label.textItem.toPlainText()
    window.overlay_action.setChecked(False)
    assert not v.overlay_visible
    window.overlay_action.setChecked(True)
    assert v.overlay_visible
    window.night_action.setChecked(True)                 # night mode: the overlay is red only
    col = v.wcs_lines.opts["pen"].color()
    from mosaic.gui import theme
    assert col == QtGui.QColor(theme.NIGHT["accent"])
    assert max(col.green(), col.blue()) <= col.red() * 0.25
    window.night_action.setChecked(False)

    # Solve the image in the viewer from the toolbar
    n = len([t for t, _ in events if t == "pointing.solved"])
    window.solve_action.trigger()
    assert wait_for(lambda: len([t for t, _ in events if t == "pointing.solved"]) > n, 60)
    assert wait_for(lambda: "solved" in window.statusBar().currentMessage())
    assert [d for t, d in events if t == "pointing.solved"][-1]["source"] == "image"

    # Equipment dialog: take the solved scale as focal length
    from mosaic.gui.mainwindow import ProfileDialog
    ctx.profile.focal_length_mm = 0.0
    dlg = ProfileDialog(ctx.profile, window, solved=ctx.pointing.last)
    assert dlg.use_solved_btn is not None and "400 mm" in dlg.use_solved_btn.text()
    dlg.use_solved_btn.click()
    assert dlg.focal.value() == pytest.approx(400, abs=1)
    dlg.reject()

    # a slew clears the overlay (it no longer describes the view)
    ctx.mount.goto(M42[0] + 1, M42[1])
    assert wait_for(lambda: not v.overlay_visible, 5)
    mp.connect_btn.click()
    cam.connect_btn.click()
    assert wait_for(lambda: not ctx.mount.connected and not ctx.device.connected)


def test_abort_from_the_panel(window):
    ctx = window.ctx
    ctx.sim_mount().slew_deg_s = 2.0                     # pole -> M42 takes ~45 s
    cam, mp = window.camera_panel, window.mount_panel
    cam.sim.setChecked(True)
    cam.sim_source.setCurrentIndex(1)
    cam.connect_btn.click()
    mp.port.setCurrentText("Simulated mount")
    mp.connect_btn.click()
    assert wait_for(lambda: ctx.device.connected and ctx.mount.connected and mp.center_btn.isEnabled())
    mp.ra_in.setText("05 35 17")
    mp.dec_in.setText("-05 23 28")
    mp.center_btn.click()
    assert wait_for(lambda: "slewing" in mp.solve_info.text(), 10), mp.solve_info.text()
    mp.abort_btn.click()
    assert wait_for(lambda: "aborted" in mp.solve_info.text(), 10), mp.solve_info.text()
    assert mp.solve_progress.format() == "aborted"
    assert wait_for(lambda: mp.center_btn.isEnabled() and not mp.abort_btn.isEnabled())
    assert ctx.device.owner is None
    assert wait_for(lambda: not ctx.mount.lx.slewing(), 3)
