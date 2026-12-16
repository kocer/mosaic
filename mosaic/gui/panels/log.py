"""Log panel: everything the core reports via the `log` topic."""
import datetime as _dt
import html

from PyQt6 import QtWidgets


class LogPanel(QtWidgets.QWidget):
    MAX_LINES = 2000

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.text = QtWidgets.QTextEdit()
        self.text.setReadOnly(True)
        self.text.document().setMaximumBlockCount(self.MAX_LINES)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(self.text)
        ctx.bridge.event.connect(self.on_event)

    def add(self, message, level="info"):
        c = self.ctx.colors
        color = {"warning": c["warn"], "error": c["error"]}.get(level, c["text"])
        t = _dt.datetime.now().strftime("%H:%M:%S")
        self.text.append(f'<span style="color:{c["dim"]}">{t}</span> '
                         f'<span style="color:{color}">{html.escape(message)}</span>')

    def on_event(self, topic, data):
        if topic == "log":
            self.add(data["message"], data["level"])
        elif topic == "camera.error":
            self.add(data["message"], "error")
