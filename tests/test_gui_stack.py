"""Stack panel, offscreen, on the simulated camera: live stacking during a sequence, then stacking
the saved frames with progress, result in the viewer and the files written."""
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets  # noqa: E402

from test_gui_offscreen import wait_for  # noqa: E402

ROI = (1208, 784, 640, 480)


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path))
    from mosaic.gui.mainwindow import Context, MainWindow
    from qhy178.sim import SimTransport
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ctx = Context(app, transport_factory=lambda: SimTransport(time_scale=0.05, n_stars=1500, seed=3))
    ctx.profile.storage_root = str(tmp_path / "frames")
    win = MainWindow(ctx)
    win.show()
    yield win
    win.close()


def test_stack_panel_live_and_batch(window, tmp_path):
    ctx, panel = window.ctx, window.stack_panel
    assert "Stack" in window.docks
    window.show_stack_panel()
    assert window.docks["Stack"].isVisible()
    ctx.library.auto_measure = False                     # no automatic grading flags: only the user's decision
    ctx.device.connect()
    assert wait_for(lambda: ctx.device.connected)

    saved = []
    ctx.bus.subscribe("sequence.saved", lambda t, path, **_: saved.append(path))
    panel.live_toggle.setChecked(True)
    assert ctx.live_stacker.enabled
    from mosaic.core.sequence import Sequence, Step
    ctx.sequencer.start(Sequence(target="M42", steps=[Step("LIGHT", count=4, exposure_s=0.5, gain=30, roi=ROI)]))
    assert wait_for(lambda: ctx.sequencer.state == "idle" and len(saved) == 4, 60)
    assert ctx.live_stacker.wait_idle(30)
    assert wait_for(lambda: panel.live_label.text().startswith("4 frames"), 10), panel.live_label.text()
    assert wait_for(lambda: window.viewer.image is not None and window.viewer.image.dtype == np.float32
                    and window.viewer.image.shape == (480, 640), 10)
    panel.live_toggle.setChecked(False)
    assert not ctx.live_stacker.enabled

    window.night_action.setChecked(True)                 # theme switch with the panel in place
    sp = window.sessions_panel                           # the Sessions panel shows the new group
    assert wait_for(lambda: sp.model.rowCount() == 4, 30), sp.info.text()
    assert ctx.library.set_decision([saved[1]], "reject") == 1
    sp.table.clearSelection()
    panel.add_from_sessions()                            # no row selected: the whole group
    panel.add_paths(saved[:1])                           # no duplicates
    assert sorted(panel.paths()) == sorted(saved)
    assert "1 rejected in Sessions" in panel.count_label.text()
    assert panel.reference.count() == 4                  # automatic + the 3 frames that will be stacked
    panel.workers = 0
    panel.method.setCurrentText("winsorized")
    assert panel.kappa_low.isEnabled()
    panel.method.setCurrentText("median")
    assert not panel.kappa_low.isEnabled()
    panel.method.setCurrentText("kappa-sigma")
    window.viewer.show_frame(np.zeros((10, 10), np.uint16))
    assert panel.run()
    assert wait_for(lambda: not ctx.stacker.busy and panel.result is not None, 60), panel.info.text()
    rec, img = panel.result
    assert rec["nframes"] == 3 and img.shape == (480, 640)
    assert rec["skipped"] == [{"path": saved[1], "reason": "rejected in Sessions"}]
    assert "stacked 3 of 4 frames" in panel.info.text() and "1 left out" in panel.info.text()
    assert wait_for(lambda: window.viewer.image is not None and window.viewer.image.shape == (480, 640), 10)
    out = Path(ctx.profile.storage_root) / "stacks"
    assert len(list(out.glob("M42_kappa-sigma_3x_*.fits"))) == 2         # stack + weights
    assert panel.run_btn.isEnabled() and not panel.cancel_btn.isEnabled()
    window.night_action.setChecked(False)
