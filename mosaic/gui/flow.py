"""FlowRow: a row of widgets that wraps to further lines when the panel is narrow."""
from PyQt6 import QtCore, QtWidgets


class FlowRow(QtWidgets.QLayout):
    def __init__(self, *widgets, spacing=6):
        super().__init__()
        self._items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)
        for w in widgets:
            self.addWidget(w)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return QtCore.Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._arrange(QtCore.QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, move=True)

    def sizeHint(self):
        """One line."""
        shown = [it.sizeHint() for it in self._items if not it.isEmpty()]
        width = sum(s.width() for s in shown) + self.spacing() * max(0, len(shown) - 1)
        return QtCore.QSize(width, max((s.height() for s in shown), default=0))

    def minimumSize(self):
        size = QtCore.QSize()
        for it in self._items:
            if not it.isEmpty():
                size = size.expandedTo(it.minimumSize())
        return size

    def _arrange(self, rect, move):
        x, y, line = rect.x(), rect.y(), 0
        for it in self._items:
            if it.isEmpty():            # hidden widget
                continue
            s = it.sizeHint()
            if line and x + s.width() > rect.right() + 1:
                x, y, line = rect.x(), y + line + self.spacing(), 0
            if move:
                w = min(s.width(), rect.width())
                it.setGeometry(QtCore.QRect(x, y, w, s.height()))
            x += s.width() + self.spacing()
            line = max(line, s.height())
        return y + line - rect.y()
