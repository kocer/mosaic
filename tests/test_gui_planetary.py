"""Planetary panel, offscreen, on the planet simulator: find the planet, record a SER, stack it,
sharpen with the live preview, save, and derotate two stacks; night mode on and off."""
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets  # noqa: E402

import planetsim  # noqa: E402
from test_gui_offscreen import wait_for  # noqa: E402


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path))
    from mosaic.gui.mainwindow import Context, MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ctx = Context(app, transport_factory=lambda: planetsim.PlanetSimTransport(centre=(1500.0, 1000.0), radius=70.0))
    ctx.profile.storage_root = str(tmp_path / "frames")
    win = MainWindow(ctx)
    win.show()
    yield win
    win.close()


def _write_stack(path, cm, t_unix):
    from qhy178.io import write_fits
    import datetime as dt
    img = planetsim.render((200, 200), (99.5, 99.5), 80.0, cm, -1.5, 340.0)
    iso = dt.datetime.fromtimestamp(t_unix, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")
    write_fits(path, img, {"OBJECT": "Jupiter", "DATE-AVG": iso})


def test_planetary_panel(window, tmp_path):
    ctx, panel = window.ctx, window.planetary_panel
    assert "Planetary" in window.docks
    window.show_planetary_panel()
    assert window.docks["Planetary"].isVisible()
    rec_tab, proc, derot = panel.record_tab, panel.process_tab, panel.derot_tab
    assert not rec_tab.record_btn.isEnabled()                  # no camera yet
    assert "Jupiter" in rec_tab.eph.text() and "D_E" in rec_tab.eph.text()
    ctx.device.connect()
    assert wait_for(lambda: rec_tab.record_btn.isEnabled())

    # find the planet: one full-sensor frame, ROI around it
    rec_tab.find_planet()
    assert wait_for(lambda: rec_tab.roi is not None, 20), rec_tab.status.text()
    x, y, w, h = rec_tab.roi
    assert x < 1500 - 70 and x + w > 1500 + 70 and y < 1000 - 70 and y + h > 1000 + 70

    # record 30 frames
    rec_tab.exposure.setValue(3.0)
    rec_tab.frames.setValue(30)
    assert rec_tab.record()
    assert wait_for(lambda: not ctx.planet_recorder.busy and rec_tab.process_btn.isEnabled(), 30), rec_tab.status.text()
    assert "recorded 30 frames" in rec_tab.status.text()
    ser = Path(rec_tab.last_path)
    assert ser.exists() and ser.parent.name == "SER" and ser.parent.parent.name == "Jupiter"

    # stack it, inline
    rec_tab.process_btn.click()
    assert panel.tabs.currentWidget() is proc and proc.ser.text() == str(ser)
    assert "30 frames" in proc.ser_info.text()
    proc.workers = 0
    proc.keep.setValue(50.0)
    assert proc.run()
    assert wait_for(lambda: proc.result is not None and not ctx.planetary.busy, 60), proc.info.text()
    rec, stack = proc.result
    assert rec["kept"] == 15 and Path(rec["output"]).exists()
    assert wait_for(lambda: window.viewer.image is not None and window.viewer.image.shape == stack.shape, 10)

    # live preview of the sharpening
    window.night_action.setChecked(True)
    proc.gains[0].setValue(300)
    assert wait_for(lambda: proc.sharpened is not None and not proc._busy_preview, 10)
    assert proc.gain_labels[0].text() == "3.00"
    assert wait_for(lambda: window.viewer.image is not None and not np.array_equal(window.viewer.image, stack), 10)
    a, b = proc.save(tmp_path / "sharp.fits", ".tif")
    assert a.exists() and b.exists() and b.suffix == ".tif"
    proc.reset_sharpening()
    assert proc.sharpen_settings().identity

    # derotation of two stacks 10 minutes apart
    period = 360.0 / 870.27 * 86400
    t0 = 1.8e9
    _write_stack(tmp_path / "a.fits", 60.0, t0)
    _write_stack(tmp_path / "b.fits", 60.0 + 360.0 * 600 / period, t0 + 600)
    derot.add_paths([str(tmp_path / "a.fits"), str(tmp_path / "b.fits"), str(tmp_path / "a.fits")])
    assert derot.table.rowCount() == 2 and derot.planet.currentText() == "Jupiter"
    assert derot.table.item(0, 3).text() == "+3.02 deg" and derot.table.item(1, 3).text() == "-3.02 deg"
    assert derot.combine()
    assert wait_for(lambda: derot.result is not None, 20), derot.info.text()
    assert derot.result.image.shape == (200, 200) and np.isfinite(derot.result.image).all()
    assert derot.save_btn.isEnabled()
    f, png = derot.save(tmp_path / "derot.fits")
    assert f.exists() and png.exists()
    window.night_action.setChecked(False)
