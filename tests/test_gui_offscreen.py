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
    mp.find.setText("orion nebula")
    mp.find_object()
    assert "M42" in mp.find_info.text(), mp.find_info.text()
    assert mp.ra_in.text().startswith("05 35") and mp.dec_in.text().startswith("-05 23")
    mp.goto_btn.click()
    assert wait_for(lambda: mp.pos_ra.text().startswith("05h35m"), 10), mp.pos_ra.text()
    assert mp.pos_dec.text().startswith("-05°23'")
    mp.connect_btn.click()
    assert wait_for(lambda: not window.ctx.mount.connected)


def test_calibration_panel_builds_masters_from_sequence(window, tmp_path):
    from mosaic.core.sequence import Step
    from mosaic.gui.panels.calibration import STATUS_COL
    from mosaic.gui.panels.camera import ROI_PRESETS
    ctx = window.ctx
    panel = window.calibration_panel
    assert "Calibration" in window.docks
    window.camera_panel.connect_btn.click()
    assert wait_for(lambda: ctx.device.connected), "did not connect"

    roi = ROI_PRESETS[3][1]                                    # 320x240 centre
    sp = window.sequence_panel
    sp.target.setText("flats")
    sp.table.setRowCount(0)
    for kind, exp in (("BIAS", 0.001), ("DARK", 0.02), ("FLAT", 0.02)):
        sp.add_step(Step(kind, count=3, exposure_s=exp, gain=20, offset=5, roi=roi))
    sp.run_btn.click()
    assert wait_for(lambda: ctx.sequencer.state == "idle" and sp.progress.value() == 9, 30), sp.info.text()
    assert wait_for(lambda: not panel.step_box.isHidden() and "+2 more" in panel.step_label.text())
    assert panel.step_label.text().startswith("BIAS step finished: 3 frames")

    for kind in ("BIAS", "DARK", "FLAT"):                      # "Build master now", oldest step first
        assert panel.step_label.text().startswith(kind)
        panel.step_btn.click()
        assert wait_for(lambda: "master" in panel.build_info.text() and "building" not in panel.build_info.text(), 60)
        assert "built from 3 frames" in panel.build_info.text(), panel.build_info.text()
    assert panel.step_box.isHidden()

    lib = ctx.calib_library
    assert str(lib.root).startswith(str(tmp_path / "frames"))
    entries = lib.entries()
    assert sorted(e["type"] for e in entries) == ["BIAS", "DARK", "FLAT"]
    flat = next(e for e in entries if e["type"] == "FLAT")
    assert flat["subtracted"]["type"] == "BIAS"                # the flat used the bias built just before
    assert panel.table.rowCount() == 3
    types = [panel.table.item(r, 0).text() for r in range(3)]
    assert types == ["BIAS", "DARK", "FLAT"]
    assert panel.table.item(0, 7).text() == "3" and panel.table.item(0, 6).text().startswith("320x240")

    # camera at the sequence's settings: the dark (which contains the bias) and the flat match
    cam = window.camera_panel
    cam.roi.setCurrentIndex(3)
    cam.gain.setValue(20)
    cam.offset.setValue(5)
    cam.exposure.setValue(0.02)
    assert wait_for(lambda: ctx.device.settings.exposure_us == 20000 and ctx.device.settings.gain == 20)
    # the sensor's actual exposure (header EXPTIME) is 0.01995 s for 0.02 requested: within the 1% tolerance
    assert wait_for(lambda: "(dark 0.0199" in panel.match_label.text() and "/ flat" in panel.match_label.text()), \
        panel.match_label.text()
    status = {panel.table.item(r, 0).text(): panel.table.item(r, STATUS_COL).text() for r in range(3)}
    assert status["DARK"].startswith("used") and status["FLAT"].startswith("used"), status
    assert status["BIAS"] == "matches; not needed: the dark used contains the bias", status

    cam.gain.setValue(21)                                      # now nothing matches, and the panel says why
    assert wait_for(lambda: "gain 20 != 21" in panel.table.item(1, STATUS_COL).text()), panel.table.item(1, STATUS_COL).text()
    cam.gain.setValue(20)
    assert wait_for(lambda: ctx.device.settings.gain == 20)

    n_raw = len(list((tmp_path / "frames").rglob("*.fits")))
    panel.apply_live.setChecked(True)
    cam.live_btn.click()
    assert wait_for(lambda: window.viewer.image is not None and window.viewer.image.dtype == np.float32
                    and window.viewer.image.shape == (240, 320), 20)
    panel.apply_live.setChecked(False)
    assert wait_for(lambda: window.viewer.image.dtype == np.uint16, 20)
    cam.live_btn.click()
    assert wait_for(lambda: not ctx.device.live)
    assert len(list((tmp_path / "frames").rglob("*.fits"))) == n_raw   # display only: nothing saved

    panel.table.selectRow(0)
    panel.delete_selected(confirm=False)
    assert wait_for(lambda: panel.table.rowCount() == 2)
    assert len(ctx.calib_library.entries()) == 2


@pytest.mark.parametrize("pa,flipped", [(0.0, False), (90.0, False), (0.0, True)])
def test_solution_overlay_arrows(window, pa, flipped):
    """N and E arrows point where the WCS says: PA(+y) = 0 means north is +y (down on screen,
    rows increase downwards) and, not mirrored, east is -x."""
    from mosaic.core.skysim import tan_header
    from mosaic.core.solver import solution_from_header
    v = window.viewer
    img = np.zeros((400, 600), np.uint16)
    v.show_frame(img)
    assert wait_for(lambda: v.image is img)
    sol = solution_from_header(tan_header(83.8, -5.4, 2.0, pa, 600, 400, flipped), (400, 600))
    v.set_solution(sol)
    assert v.overlay_visible
    c = np.array([299.5, 199.5])
    n = np.array([v.wcs_n.pos().x(), v.wcs_n.pos().y()]) - c
    e = np.array([v.wcs_e.pos().x(), v.wcs_e.pos().y()]) - c
    n, e = n / np.hypot(*n), e / np.hypot(*e)
    want_n = {0.0: (0, 1), 90.0: (1, 0)}[pa]         # +y at PA 0; at PA 90 north is +x
    assert n == pytest.approx(want_n, abs=1e-3)
    # east is 90 deg from north: counter-clockwise on the sky seen from the ground
    want_e = (-want_n[1], want_n[0]) if pa == 90.0 else (-1, 0)
    if flipped:
        want_e = (-want_e[0], -want_e[1])
    assert e == pytest.approx(want_e, abs=1e-3)
    v.show_frame(np.zeros((100, 100), np.uint16))    # another size: the overlay goes
    assert wait_for(lambda: not v.overlay_visible)


def test_goto_below_horizon_asks_first(window, monkeypatch):
    import datetime as _dt
    from mosaic.core import astro
    ctx = window.ctx
    ctx.profile.site_lat_deg, ctx.profile.site_lon_deg = 41.03, 28.95
    # a target that is below the horizon right now: the anti-zenith direction
    now = _dt.datetime.now(_dt.timezone.utc)
    lst = astro.lst_hours(astro.julian_date(now), 28.95) * 15
    ra, dec = astro.jnow_to_j2000((lst + 180) % 360, -41.03, now)
    mp = window.mount_panel
    mp.port.setCurrentText("Simulated mount")
    mp.connect_btn.click()
    assert wait_for(lambda: ctx.mount.connected)
    gotos = []
    monkeypatch.setattr(ctx.mount, "goto", lambda *a: gotos.append(a))
    mp.ra_in.setText(f"{ra:.4f}")
    mp.dec_in.setText(f"{dec:.4f}")
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: asked.append(a[2]) or QtWidgets.QMessageBox.StandardButton.No)
    mp.goto_btn.click()
    QtTest.QTest.qWait(200)
    assert asked and "below the horizon" in asked[0] and gotos == []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Yes)
    mp.goto_btn.click()
    assert wait_for(lambda: len(gotos) == 1)
    mp.connect_btn.click()
    assert wait_for(lambda: not ctx.mount.connected)
