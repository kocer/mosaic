"""Workspaces: the image keeps its room, panels scroll instead of forcing the window open."""
import pytest
from PyQt6 import QtCore, QtGui, QtTest, QtWidgets

from mosaic.gui.workspaces import CAPTURE, PLAN, PROCESS, WORKSPACES, Workspaces
from test_gui_offscreen import wait_for, window  # noqa: F401  (fixture)


def settle():
    QtTest.QTest.qWait(80)


def resize(win, w, h):
    win.resize(w, h)
    settle()
    win.workspaces.resize_side()
    settle()
    assert (win.width(), win.height()) == (w, h), "a panel forces the window larger"


@pytest.mark.parametrize("size", [(1366, 768), (1600, 1000)])
def test_image_gets_at_least_half_the_window_in_capture(window, size):  # noqa: F811
    resize(window, *size)
    for title in window.workspaces.members(CAPTURE):
        window.workspaces.show_dock(title)
        settle()
        v = window.viewer
        assert v.isVisible() and v.width() * v.height() >= 0.5 * size[0] * size[1], (title, v.size())


def test_each_workspace_keeps_the_centre_and_its_own_docks(window):  # noqa: F811
    resize(window, 1366, 768)
    for name in WORKSPACES:
        window.workspaces.switch(name)
        settle()
        for title in window.workspaces.members(name):
            window.workspaces.show_dock(title)
            settle()
            assert window.workspaces.current == name
            assert window.centre.width() >= 0.45 * window.width(), (name, title, window.centre.width())
            assert (window.width(), window.height()) == (1366, 768), (name, title)
        shown = {t for t, d in window.docks.items() if not d.isHidden()}
        assert shown == set(window.workspaces.members(name))
        assert window.viewer.isVisible() == (name != PLAN)
        assert window.mosaic_panel.map.isVisible() == (name == PLAN)


@pytest.mark.parametrize("name", [CAPTURE, PLAN])
def test_side_panels_fit_their_column(window, name):  # noqa: F811
    """No sideways scrolling: a button like Abort must never sit outside the column."""
    window.workspaces.switch(name)
    resize(window, 1366, 768)
    for title in window.workspaces.members(name):
        window.workspaces.show_dock(title)
        settle()
        assert window.docks[title].widget().horizontalScrollBar().maximum() == 0, title
        assert window.docks[title].width() <= 0.35 * window.width(), title


def test_side_column_grows_with_the_font(window):  # noqa: F811
    window.setStyleSheet("* { font-size: 13pt; }")
    resize(window, 1366, 768)
    for title in window.workspaces.members(CAPTURE):
        window.workspaces.show_dock(title)
        settle()
        assert window.docks[title].widget().horizontalScrollBar().maximum() == 0, title


def test_flow_row_wraps_and_skips_hidden_widgets(window):  # noqa: F811
    from mosaic.gui.flow import FlowRow
    host = QtWidgets.QWidget()
    b = [QtWidgets.QPushButton("a button") for _ in range(4)]
    row = FlowRow(*b)
    host.setLayout(row)
    host.show()
    one = b[0].sizeHint()
    assert row.heightForWidth(1000) == one.height()
    assert row.heightForWidth(one.width() * 2 + row.spacing()) == 2 * one.height() + row.spacing()
    b[1].hide()
    b[2].hide()
    assert row.heightForWidth(one.width() * 2 + row.spacing()) == one.height()


def test_layouts_are_remembered_per_workspace_and_across_sessions(window):  # noqa: F811
    resize(window, 1500, 900)
    window.resizeDocks([window.docks["Camera"]], [300], QtCore.Qt.Orientation.Horizontal)
    settle()
    width = window.docks["Camera"].width()
    window.docks["Log"].show()
    window.show_stack_panel()
    settle()
    assert window.workspaces.current == PROCESS and window.docks["Log"].isHidden()
    window.workspaces.switch(CAPTURE)
    settle()
    assert window.docks["Camera"].width() == width and window.docks["Log"].isVisible()
    window.workspaces.save()
    assert window.settings.value("workspace/current") == CAPTURE
    # a build with another set of docks must not restore this layout
    other = Workspaces(window, {**window.docks, "New": QtWidgets.QDockWidget()}, window.settings)
    assert not window.restoreState(window.settings.value(f"workspace/{CAPTURE}"), other._version)


def test_error_opens_the_log(window):  # noqa: F811
    assert window.docks["Log"].isHidden()
    window.ctx.bus.log("just so you know")
    settle()
    assert window.docks["Log"].isHidden()
    window.ctx.error("camera on fire")
    assert wait_for(lambda: window.docks["Log"].isVisible())


def _wheel(widget):
    pos = QtCore.QPointF(widget.rect().center())
    ev = QtGui.QWheelEvent(pos, QtCore.QPointF(widget.mapToGlobal(pos.toPoint())), QtCore.QPoint(),
                           QtCore.QPoint(0, 120), QtCore.Qt.MouseButton.NoButton,
                           QtCore.Qt.KeyboardModifier.NoModifier, QtCore.Qt.ScrollPhase.NoScrollPhase, False)
    QtWidgets.QApplication.sendEvent(widget, ev)


def test_wheel_over_an_unfocused_field_does_not_change_it(window):  # noqa: F811
    window.sequence_panel.add_step(window.sequence_panel.step_at(0))
    fields = [window.camera_panel.gain, window.sequence_panel.table.cellWidget(1, 2)]
    for f in fields:
        f.setEnabled(True)
        f.clearFocus()
        before = f.value()
        _wheel(f)
        assert f.value() == before


def test_image_refits_on_resize_until_the_user_zooms(window):  # noqa: F811
    import numpy as np
    v = window.viewer
    v.show_frame(np.random.default_rng(0).integers(100, 200, (480, 640), np.uint16))
    assert wait_for(lambda: v.image is not None)
    resize(window, 1366, 768)
    r = v.vb.viewRect()
    assert r.width() >= 639 and r.height() >= 479 and min(r.width() / 640, r.height() / 480) < 1.1
    v.zoom_1to1()
    assert not v._auto_fit
