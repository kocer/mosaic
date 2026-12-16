"""Offscreen GUI: the Mosaic panel plans M42 on its sky map, fits the object, estimates, checks
visibility, saves/loads, follows night mode, and runs a 2x2 mosaic (simulated camera, simulated
mount, centring replaced by an instant stand-in) with the per-panel table and map states."""
import os
import time

import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtGui, QtTest, QtWidgets  # noqa: E402

from mosaic.core.fitsio import read_fits  # noqa: E402
from mosaic.core.mosaicplan import MosaicPlan  # noqa: E402
from mosaic.core.pointing import CenterResult, Solved  # noqa: E402
from mosaic.core.sequence import Step  # noqa: E402
from mosaic.core.solver import Solution  # noqa: E402
from qhy178.sim import SimTransport  # noqa: E402

from mosaic.gui.panels.camera import ROI_PRESETS  # noqa: E402

ROI = ROI_PRESETS[3][1]            # 320x240 centre: the Sequence panel only offers presets


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path))
    from mosaic.gui.mainwindow import Context, MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ctx = Context(app, transport_factory=lambda: SimTransport(time_scale=0.02))
    ctx.profile.storage_root = str(tmp_path / "frames")
    ctx.profile.focal_length_mm = 400.0
    ctx.profile.site_lat_deg, ctx.profile.site_lon_deg = 41.03, 28.95
    ctx.sim_mount().slew_deg_s = 300.0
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


def polygons(panel):
    return [it for it in panel.map._panel_items if isinstance(it, QtWidgets.QGraphicsPolygonItem)]


def test_mosaic_panel(window, tmp_path):
    ctx, mp = window.ctx, window.mosaic_panel
    assert "Mosaic" in window.docks
    # no star analysis of the frames shown: a pending analysis can land after the window closed
    window._toggle_stars(False)
    seq = window.sequence_panel
    seq.target.setText("unused")
    seq.table.setRowCount(0)
    seq.add_step(Step(count=2, exposure_s=0.01, roi=ROI))

    # plan M42 2x2 on the map
    mp.find.setText("M42")
    mp.find_object()
    assert mp.object is not None and mp.object.messier == "M42" and mp.name.text() == "M42"
    mp.rows.setValue(2)
    mp.cols.setValue(2)
    plan = mp.plan
    assert (plan.rows, plan.cols) == (2, 2) and abs(plan.ra - 83.82) < 0.01
    assert plan.panel_width_deg == pytest.approx(320 * 1.2376 / 3600, rel=1e-3)      # the ROI's field
    assert len(polygons(mp)) == 4 and mp.table.rowCount() == 4
    assert mp.map.objects.xData is not None and len(mp.map.objects.xData) > 0     # catalogue ellipses
    assert any(t.toPlainText() == "M42" for t in mp.map._labels)
    assert "4 panels, 8 frames" in mp.estimate_info.text()

    # panel field from the full frame instead: fit to the object's ellipse
    seq.table.selectRow(0)
    seq.remove_selected()
    seq.add_step(Step(count=2, exposure_s=0.01))
    mp.changed()
    assert mp.plan.panel_width_deg == pytest.approx(3056 * 1.2376 / 3600, rel=1e-3)
    mp.margin.setValue(0)
    mp.fit_to_object()
    w, h = mp.plan.extent_deg
    assert w >= mp.object.min / 60 * 0.9 and (mp.plan.rows, mp.plan.cols) != (0, 0)
    mp.rows.setValue(2)
    mp.cols.setValue(2)

    # visibility (Istanbul site) and the warnings label
    mp.visibility_btn.click()
    assert wait_for(lambda: "altitude now" in mp.visibility_info.text() or "visibility:" in mp.visibility_info.text())
    assert "altitude now" in mp.visibility_info.text()

    # save / load keeps the geometry
    path = tmp_path / "plans" / "m42.json"
    mp.save_plan(path)
    saved = MosaicPlan.load(path)
    assert saved.fingerprint() == mp.plan.fingerprint() and saved.template["steps"][0]["count"] == 2
    mp.rows.setValue(3)
    assert mp.plan.rows == 3
    mp.load_plan(path)
    assert mp.plan.fingerprint() == saved.fingerprint() and mp.rows.value() == 2

    # night mode: the map is red only
    window.night_action.setChecked(True)
    for it in polygons(mp):
        c = it.pen().color()
        assert c.red() > 2 * max(c.green(), c.blue()), c.name()
    bg = mp.map.backgroundBrush().color()
    assert bg.green() <= bg.red() and bg.blue() <= bg.red()
    window.night_action.setChecked(False)

    # run it: simulated camera and mount; centring stands in (instant success)
    calls = []

    def fake_center(ra, dec, **kw):
        calls.append((ra, dec))
        sol = Solution(ra, dec, 1.2376, 0.0, False, 1.05, 0.70, (2048, 3056))
        return CenterResult(True, 1, 3.0, "centred", Solved(sol, ra, dec, 1, "camera"))
    ctx.pointing.center = fake_center
    ctx.device.connect()
    ctx.mount.connect(sim=True)
    finished = []
    ctx.bus.subscribe("mosaic.finished", lambda t, **d: finished.append(d))
    mp.run_btn.click()
    assert wait_for(lambda: not mp.run_btn.isEnabled() or finished, 5)
    assert wait_for(lambda: finished, 30), mp.run_info.text()
    assert finished[0]["completed"] and len(finished[0]["done"]) == 4, finished[0]["message"]
    assert wait_for(lambda: mp.run_btn.isEnabled())
    assert len(calls) == 4
    states = [mp.table.item(r, 2).text() for r in range(4)]
    assert states == ["done"] * 4
    assert all(mp.table.item(r, 3).text() == "2/2" for r in range(4))
    ok = QtGui.QColor(ctx.colors["ok"])
    assert all(it.pen().color() == ok for it in polygons(mp))
    assert "4/4 panels" in mp.progress_bar.text()
    files = sorted((tmp_path / "frames").rglob("M42_P*/LIGHT/*.fits"))
    assert len(files) == 8
    _, hdr = read_fits(files[0])
    assert hdr["MOSPLAN"] == "M42" and hdr["MOSPANEL"].startswith("P")
    assert (tmp_path / "plans" / "m42.progress.json").exists()

    # redo one panel from the table
    mp.table.selectRow(0)
    pid = mp.selected_panel()
    mp.redo()
    assert mp.table.item(0, 2).text() == "planned" and mp.progress.panels[pid].frames == 0
    assert "1 panel, 2 frames" in mp.estimate_info.text()
