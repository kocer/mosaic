"""Sessions panel, offscreen: frames captured by the Sequencer on the simulator show up in the
panel, get measured, open in the viewer, and accept / reject works from the keyboard."""
import os
import time

import numpy as np
import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtTest, QtWidgets  # noqa: E402


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))   # profile + QSettings
    monkeypatch.setenv("HOME", str(tmp_path))
    from mosaic.gui.mainwindow import Context, MainWindow
    from qhy178.sim import SimTransport
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ctx = Context(app, transport_factory=lambda: SimTransport(time_scale=0.2))
    ctx.profile.storage_root = str(tmp_path / "frames")
    ctx.library.workers = 1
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


def test_sessions_panel(window, tmp_path):
    ctx = window.ctx
    sp = window.sessions_panel
    window.workspaces.show_dock("Sessions")
    assert wait_for(lambda: ctx.library.root is not None)
    window.camera_panel.connect_btn.click()
    assert wait_for(lambda: ctx.device.connected), "did not connect"

    seq = window.sequence_panel
    seq.target.setText("M42")
    seq.table.setRowCount(0)
    from mosaic.core.sequence import Step
    seq.add_step(Step("LIGHT", count=3, exposure_s=1.0, gain=20))
    seq.run_btn.click()
    assert wait_for(lambda: ctx.sequencer.state == "idle" and seq.progress.value() == 3, 60), seq.info.text()
    files = sorted((tmp_path / "frames").rglob("*.fits"))
    assert len(files) == 3

    # the frames arrive through sequence.saved; metrics come from the worker process
    assert wait_for(lambda: sp.model.rowCount() == 3, 30), sp.info.text()
    assert wait_for(lambda: all(f.metrics for f in sp.model.frames), 60), sp.info.text()
    assert wait_for(lambda: not sp.progress.isVisible())
    key = sp._key
    assert key[1] == "M42" and key[2] == "LIGHT"
    hfr_col = [c for c in range(sp.proxy.columnCount())
               if sp.proxy.headerData(c, QtCore.Qt.Orientation.Horizontal) == "HFR"][0]
    assert all(float(sp.proxy.index(r, hfr_col).data()) > 0.5 for r in range(3))
    # HFR plotted over time: the library fills in metrics on the FrameInfo objects the model shows
    # (so the wait above can end first); the plot follows on the panel's refresh timer
    assert wait_for(lambda: len(sp._scatter[0][2].points()) == 3)
    tree_labels = []
    it = QtWidgets.QTreeWidgetItemIterator(sp.tree)
    while it.value():
        tree_labels.append(it.value().text(0))
        it += 1
    assert "M42" in tree_labels and "LIGHT" in tree_labels

    # clicking a frame shows it in the viewer and its header in the header view
    from mosaic.core.fitsio import read_fits
    sp.table.selectRow(1)
    path = sp.current_frame().path
    img, _ = read_fits(path)
    assert wait_for(lambda: window.viewer.image is not None and window.viewer.image.shape == img.shape
                    and np.array_equal(window.viewer.image, img))
    assert wait_for(lambda: "OBJECT   = 'M42'" in sp.header_view.toPlainText())
    assert "GAIN     = 20  / 0..51" in sp.header_view.toPlainText()
    assert sp.folder() == files[0].parent

    # keyboard: R rejects and moves on, P goes back, A accepts
    sp.table.setFocus()
    QtTest.QTest.keyClick(sp.table, QtCore.Qt.Key.Key_R)
    f = ctx.library.frame(path)
    assert f.decision == "reject" and f.rejected
    assert sp.current_frame().path != path
    QtTest.QTest.keyClick(sp.table, QtCore.Qt.Key.Key_P)
    assert sp.current_frame().path == path
    assert wait_for(lambda: "1 rejected" in sp.info.text())
    QtTest.QTest.keyClick(sp.table, QtCore.Qt.Key.Key_A)
    assert ctx.library.frame(path).decision == "accept"

    # sorting by a column keeps working with the live model
    sp.table.sortByColumn(hfr_col, QtCore.Qt.SortOrder.DescendingOrder)
    vals = [float(sp.proxy.index(r, hfr_col).data()) for r in range(3)]
    assert vals == sorted(vals, reverse=True)

    window.night_action.setChecked(True)                         # night mode re-themes the panel
    QtTest.QTest.qWait(50)
    assert sp.plots.backgroundBrush().color().name() == ctx.colors["base"]
    window.camera_panel.connect_btn.click()
    assert wait_for(lambda: not ctx.device.connected)
    assert sorted((tmp_path / "frames").rglob("*.fits")) == files    # nothing moved or deleted
