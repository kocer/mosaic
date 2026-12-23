"""Workspaces: Capture / Plan / Process tabs, each with its own set of docks and its own layout.

The docks belong to the main window and stay ordinary docks (move, tab, float, close). Switching
saves the layout of the workspace being left and restores the other one's, so a wide table opened
for processing never squeezes the live image. A dock may be a member of several workspaces.
"""
from __future__ import annotations

import zlib

from PyQt6 import QtCore, QtWidgets

_AREA = QtCore.Qt.DockWidgetArea
CAPTURE, PLAN, PROCESS = "Capture", "Plan", "Process"
# name -> (side, default width: px if > 1 (more if the font makes a panel wider), else a fraction of
# the window, docks as tabs in this order)
WORKSPACES = {
    CAPTURE: (_AREA.LeftDockWidgetArea, 380, ("Camera", "Mount", "Sequence", "Guiding", "Planetary")),
    PLAN: (_AREA.RightDockWidgetArea, 430, ("Mosaic", "Mount")),
    PROCESS: (_AREA.RightDockWidgetArea, 0.48, ("Sessions", "Calibration", "Stack", "Mosaic assembly", "Planetary")),
}
MAX_SIDE = 0.5          # the side column never starts wider than half the window


class WheelGuard(QtCore.QObject):
    """Panels scroll, so the wheel must not change a value under the cursor by accident: spin and
    combo boxes react to it only when focused (clicked); otherwise the panel scrolls."""

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Type.Wheel and not obj.hasFocus():
            ev.ignore()          # propagates to the scroll area
            return True
        return False



_wheel_guard = WheelGuard()


def guard_wheel(root):
    """Protect root and every spin/combo box inside it (call again for widgets added later)."""
    kinds = (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox)
    for w in [root, *root.findChildren(QtWidgets.QWidget)]:
        if isinstance(w, kinds):
            w.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
            w.installEventFilter(_wheel_guard)


class PanelScroll(QtWidgets.QScrollArea):
    """Holds a panel in a dock: the panel's size hint no longer dictates the window's minimum size."""

    def __init__(self, panel, parent=None):
        super().__init__(parent)
        self.setWidget(panel)
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)

    def minimumSizeHint(self):
        return QtCore.QSize(240, 120)

    def sizeHint(self):
        return self.widget().sizeHint().expandedTo(self.minimumSizeHint())


class Workspaces(QtCore.QObject):
    changed = QtCore.pyqtSignal(str)

    def __init__(self, window, docks, settings):
        super().__init__(window)
        self.window, self.docks, self.settings = window, docks, settings
        self.current = None
        self._states = {}
        # a changed set of docks invalidates saved layouts (a new dock would appear everywhere)
        self._version = zlib.crc32("|".join(sorted(docks)).encode()) & 0x7FFFFFFF
        self.bar = QtWidgets.QTabBar()
        self.bar.setObjectName("workspaces")
        self.bar.setExpanding(False)
        self.bar.setDrawBase(False)
        for i, name in enumerate(WORKSPACES):
            self.bar.addTab(name)
            self.bar.setTabToolTip(i, f"Ctrl+{i + 1}")
        self.bar.currentChanged.connect(lambda i: self.switch(self.bar.tabText(i)))

    def members(self, name):
        return [t for t in WORKSPACES[name][2] if t in self.docks]

    def switch(self, name):
        if name == self.current:
            return
        self._remember()
        self.current = name
        self.bar.setCurrentIndex(list(WORKSPACES).index(name))
        state = self._states.get(name) or self.settings.value(f"workspace/{name}")
        if state is None or not self.window.restoreState(state, self._version):
            self.reset()
        self.changed.emit(name)

    def _remember(self):
        if self.current is not None:
            self._states[self.current] = self.window.saveState(self._version)

    def save(self):
        self._remember()
        for name, state in self._states.items():
            self.settings.setValue(f"workspace/{name}", state)
        self.settings.setValue("workspace/current", self.current)

    def reset(self):
        """The default layout of the current workspace: its docks as tabs in one side column."""
        side, _, _ = WORKSPACES[self.current]
        w = self.window
        # move and tab the docks while hidden: visible and stacked, they would push the window taller
        for d in self.docks.values():
            d.hide()
        for title, d in self.docks.items():
            d.setFloating(False)
            w.addDockWidget(_AREA.BottomDockWidgetArea if title == "Log" else side, d)
            d.hide()
        docks = [self.docks[t] for t in self.members(self.current)]
        for d in docks[1:]:
            w.tabifyDockWidget(docks[0], d)
        for d in docks:
            d.show()
        docks[0].raise_()
        self.resize_side()

    def resize_side(self):
        """Give the side column its default width (needs a laid-out window to take effect)."""
        width = WORKSPACES[self.current][1]
        total = self.window.width()
        if width > 1:
            bar = self.window.style().pixelMetric(QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent)
            px = max([width] + [self.docks[t].widget().widget().minimumSizeHint().width() + bar + 4
                                for t in self.members(self.current) if isinstance(self.docks[t].widget(), PanelScroll)])
        else:
            px = width * total
        self.window.resizeDocks([self.docks[self.members(self.current)[0]]], [int(min(px, MAX_SIDE * total))],
                                QtCore.Qt.Orientation.Horizontal)

    def show_dock(self, title):
        """Bring a panel to the front, switching to a workspace that has it if necessary."""
        if title != "Log" and title not in self.members(self.current):
            self.switch(next(n for n in WORKSPACES if title in self.members(n)))
        self.docks[title].show()
        self.docks[title].raise_()
