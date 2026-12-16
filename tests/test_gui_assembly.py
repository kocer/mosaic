"""Mosaic assembly panel, offscreen: panels from a folder (its weight map left out), footprints on
the map, a run with progress in worker processes, the result and its WCS overlay in the viewer,
the files written, a preview export and night mode."""
import os

import numpy as np
import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtGui, QtWidgets  # noqa: E402

from skypanels import SPECS, write_panels  # noqa: E402
from test_gui_offscreen import wait_for  # noqa: E402


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path))
    from mosaic.gui.mainwindow import Context, MainWindow
    from qhy178.sim import SimTransport
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ctx = Context(app, transport_factory=lambda: SimTransport(time_scale=0.05, n_stars=200, seed=3))
    ctx.profile.storage_root = str(tmp_path / "frames")
    win = MainWindow(ctx)
    win.show()
    yield win
    win.close()


def test_assembly_panel(window, tmp_path):
    from qhy178.io import write_fits
    ctx, panel = window.ctx, window.assembly_panel
    tools = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Tools")
    assert window.assemble_action in tools.actions()
    window.assemble_action.trigger()
    assert window.docks["Mosaic assembly"].isVisible()

    folder = tmp_path / "panels"
    folder.mkdir()
    paths, _radec, _flux = write_panels(folder, specs=SPECS, shape=(240, 320), n_stars=300)
    write_fits(folder / "panel_1_weights.fits", np.ones((240, 320), np.float32), {"IMAGETYP": "Weight Map"})
    panel.add_paths(sorted(folder.glob("*.fits")))
    panel.add_paths(paths[:1])                               # no duplicates
    assert panel.paths() == [str(p) for p in paths]
    assert wait_for(lambda: panel.map_outlines() == 4, 10)
    assert "(WCS)" in panel.files.item(0).text() and panel.count_label.text() == "4 panels"

    # an unreadable centre is refused before anything runs
    panel.auto_centre.setChecked(False)
    panel.ra.setText("not a coordinate")
    assert not panel.run() and not ctx.assembler.busy
    panel.auto_centre.setChecked(True)

    panel.workers = 2
    panel.north_up.setChecked(True)
    assert not panel.rotation.isEnabled()
    panel.blend.setCurrentText("average")
    assert not panel.feather.isEnabled()
    panel.blend.setCurrentText("feather")
    panel.feather.setValue(40)
    out = tmp_path / "out" / "mosaic.fits"
    panel.output.setText(str(out))
    fractions = []
    ctx.bus.subscribe("assembly.progress", lambda t, fraction, **_: fractions.append(fraction))
    assert panel.run()
    assert not panel.run_btn.isEnabled() and panel.cancel_btn.isEnabled()
    assert wait_for(lambda: not ctx.assembler.busy and panel.result is not None, 90), panel.info.text()
    rec, img = panel.result
    assert rec["options"]["north_up"] and rec["options"]["feather_px"] == 40.0
    assert out.exists() and out.with_name("mosaic_weights.fits").exists() and out.with_suffix(".json").exists()
    assert fractions and fractions[-1] == 1.0 and fractions == sorted(fractions)
    assert "assembled 4 panels" in panel.info.text()
    assert wait_for(lambda: window.viewer.image is not None and window.viewer.image.shape == img.shape, 10)
    assert window.viewer.overlay_visible
    assert panel.map_outlines() == 4                         # the run's frame and outlines

    # 16-bit preview
    png = tmp_path / "out" / "preview.png"
    assert panel.export(str(png))
    assert wait_for(lambda: png.exists() and "preview written" in panel.info.text(), 20)
    import cv2
    assert cv2.imread(str(png), cv2.IMREAD_UNCHANGED).dtype == np.uint16

    # night mode: the map is drawn in the night palette (red only)
    window.night_action.setChecked(True)
    assert ctx.colors["accent"] == "#c02525"
    checked = 0
    for item in panel._map_items:
        pen = getattr(item, "opts", {}).get("pen")
        if pen is not None:
            col = QtGui.QColor(pen.color())
            assert col.green() <= 0.25 * col.red() and col.blue() <= 0.25 * col.red()
            checked += 1
    assert checked == 5                                      # 4 panels + the output frame
    assert panel.map.backgroundBrush().color().name() == ctx.colors["base"]
