"""The Mount panel's solver choice: switches the app's solver, is saved, warns when unusable."""
import json
import os

import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets  # noqa: E402


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MOSAIC_QUADINDEX_DIR", str(tmp_path / "no-quadindex"))
    from mosaic.gui.mainwindow import Context, MainWindow
    from qhy178.sim import SimTransport
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ctx = Context(app, transport_factory=lambda: SimTransport(time_scale=0.2))
    ctx.profile.storage_root = str(tmp_path / "frames")
    win = MainWindow(ctx)
    win.show()
    yield win
    win.close()


def test_solver_choice_switches_saves_and_warns(window, tmp_path):
    from mosaic.core import solver as solver_mod
    from mosaic.core.pointing import Pointing
    ctx, mp = window.ctx, window.mount_panel
    assert ctx.pointing.solver is ctx.solver and ctx.assembler.solver is ctx.solver
    assert mp.solver_choice.currentText() == solver_mod.DEFAULT_BACKEND
    mp.solver_choice.setCurrentText("builtin")
    assert ctx.solver.backend == "builtin" and ctx.solver.name == "builtin"
    saved = json.loads((tmp_path / "config" / "mosaic" / "solver.json").read_text())
    assert saved["backend"] == "builtin"
    # no index built in this home: the panel says so, in the theme's warning style
    assert mp.solver_state.isVisibleTo(mp) and "build" in mp.solver_state.text()
    assert mp.solver_state.objectName() == "warn"
    assert isinstance(ctx.pointing, Pointing)
    mp.solver_choice.setCurrentText("builtin then astrometry.net")
    assert ctx.solver.name == "builtin then astrometry.net"
    # a new session starts with the saved choice
    assert solver_mod.load_backend() == "builtin then astrometry.net"


def test_solver_warning_follows_night_mode(window):
    """The warning uses the stylesheet's QLabel#warn colour: red at night, amber by day."""
    from mosaic.gui import theme
    mp = window.mount_panel
    mp.solver_choice.setCurrentText("builtin")
    for night, colors in ((True, theme.NIGHT), (False, theme.DARK)):
        window.night_action.setChecked(night)
        QtWidgets.QApplication.processEvents()
        assert f"QLabel#warn {{ color: {colors['warn']}; }}" in QtWidgets.QApplication.instance().styleSheet()
        assert mp.solver_state.palette().color(mp.solver_state.foregroundRole()).name() == colors["warn"]
