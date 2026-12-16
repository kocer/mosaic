"""GUI smoke test, offscreen, on the simulated camera."""
import os
import time

import numpy as np
import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtTest, QtWidgets  # noqa: E402


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))   # profile + QSettings
    monkeypatch.setenv("HOME", str(tmp_path))
    from mosaic.gui.mainwindow import Context, MainWindow
    from qhy178.sim import SimTransport
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ctx = Context(app, transport_factory=lambda: SimTransport(time_scale=0.2))
    ctx.profile.storage_root = str(tmp_path / "frames")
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


def test_connect_live_sequence(window, tmp_path):
    ctx = window.ctx
    cam = window.camera_panel
    cam.connect_btn.click()
    assert wait_for(lambda: ctx.device.connected), "did not connect"
    assert wait_for(lambda: cam.settings_box.isEnabled())

    cam.roi.setCurrentIndex(2)                      # 640x480
    cam.exposure.setValue(0.01)
    assert wait_for(lambda: ctx.device.settings.roi is not None and ctx.device.settings.exposure_us == 10000)
    cam.live_btn.click()
    assert wait_for(lambda: window.viewer.image is not None and window.viewer.image.shape == (480, 640))
    assert wait_for(lambda: "stars" in window.star_label.text()), window.star_label.text()
    assert "fps" in window.fps_label.text()

    sp = window.sequence_panel
    sp.target.setText("M42")
    sp.table.setRowCount(0)
    from mosaic.core.sequence import Step
    sp.add_step(Step("LIGHT", count=3, exposure_s=0.02, gain=20, roi=(1208, 784, 640, 480)))
    sp.run_btn.click()
    assert wait_for(lambda: ctx.sequencer.state == "idle" and sp.progress.value() == 3, 30), sp.info.text()
    assert not ctx.device.live                       # the sequence stopped live view
    files = sorted((tmp_path / "frames").rglob("*.fits"))
    assert len(files) == 3 and all(f.parent.name == "LIGHT" for f in files)

    from mosaic.core.fitsio import read_fits
    img, hdr = read_fits(files[0])
    assert img.dtype == np.uint16 and img.shape == (480, 640) and hdr["OBJECT"] == "M42"
    window.open_fits.__self__                        # menu path exists
    window.viewer.show_frame(img)
    assert wait_for(lambda: window.viewer.image is img)

    window.night_action.setChecked(True)             # night mode does not break drawing
    QtTest.QTest.qWait(100)
    cam.connect_btn.click()
    assert wait_for(lambda: not ctx.device.connected)


def test_mount_panel_goto_on_sim(window):
    from mosaic.gui.panels.mount import parse_sexagesimal
    assert parse_sexagesimal("05 35 17.3") == pytest.approx(5 + 35 / 60 + 17.3 / 3600)
    assert parse_sexagesimal("-5:23:28") == pytest.approx(-(5 + 23 / 60 + 28 / 3600))
    mp = window.mount_panel
    mp.port.setCurrentText("Simulated mount")
    mp.connect_btn.click()
    assert wait_for(lambda: window.ctx.mount.connected)
    window.ctx.mount.port.slew_deg_s = 500
    mp.ra_in.setText("05 35 17.3")
    mp.dec_in.setText("-05 23 28")
    mp.goto_btn.click()
    assert wait_for(lambda: mp.pos_ra.text().startswith("05h35m"), 10), mp.pos_ra.text()
    assert mp.pos_dec.text().startswith("-05°23'")
    mp.connect_btn.click()
    assert wait_for(lambda: not window.ctx.mount.connected)
