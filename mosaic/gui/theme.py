"""Dark theme and a red night-vision mode (keeps dark adaptation at the telescope)."""
from PyQt6 import QtGui, QtWidgets

DARK = {
    "window": "#1b1d21", "base": "#121417", "alt": "#20232a", "text": "#d7dae0", "dim": "#8b919c",
    "button": "#262a31", "highlight": "#3d6fb6", "hl_text": "#ffffff", "border": "#33373f",
    "accent": "#5b9be6", "warn": "#e0a040", "error": "#e06060", "ok": "#5fbf7f",
}
# night mode: only red light, low intensity
NIGHT = {
    "window": "#0a0000", "base": "#050000", "alt": "#120000", "text": "#b02020", "dim": "#701515",
    "button": "#160202", "highlight": "#4a0808", "hl_text": "#e03030", "border": "#300505",
    "accent": "#c02525", "warn": "#c03020", "error": "#ff3030", "ok": "#a02020",
}


def palette(c):
    p = QtGui.QPalette()
    R = QtGui.QPalette.ColorRole
    for role, key in ((R.Window, "window"), (R.Base, "base"), (R.AlternateBase, "alt"), (R.Text, "text"),
                      (R.WindowText, "text"), (R.Button, "button"), (R.ButtonText, "text"),
                      (R.Highlight, "highlight"), (R.HighlightedText, "hl_text"), (R.ToolTipBase, "alt"),
                      (R.ToolTipText, "text"), (R.PlaceholderText, "dim"), (R.Link, "accent")):
        p.setColor(role, QtGui.QColor(c[key]))
    for role in (R.Text, R.WindowText, R.ButtonText):
        p.setColor(QtGui.QPalette.ColorGroup.Disabled, role, QtGui.QColor(c["dim"]))
    return p


def stylesheet(c):
    return f"""
    QWidget {{ font-size: 10pt; }}
    QDockWidget::title {{ background: {c['alt']}; padding: 4px 6px; color: {c['text']}; }}
    QGroupBox {{ border: 1px solid {c['border']}; border-radius: 4px; margin-top: 10px; padding-top: 6px; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {c['dim']}; }}
    QPushButton {{ background: {c['button']}; border: 1px solid {c['border']}; border-radius: 4px; padding: 4px 10px; }}
    QPushButton:hover {{ border-color: {c['accent']}; }}
    QPushButton:checked {{ background: {c['highlight']}; color: {c['hl_text']}; }}
    QPushButton:disabled {{ color: {c['dim']}; }}
    QPushButton#primary {{ background: {c['highlight']}; color: {c['hl_text']}; font-weight: bold; }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTableWidget, QTreeView, QListView {{
        background: {c['base']}; border: 1px solid {c['border']}; border-radius: 3px; padding: 2px; }}
    QHeaderView::section {{ background: {c['alt']}; border: none; padding: 3px; color: {c['dim']}; }}
    QTabWidget::pane {{ border: 1px solid {c['border']}; background: {c['window']}; }}
    QTabBar#workspaces::tab {{ padding: 6px 18px; color: {c['dim']}; border: none; border-bottom: 2px solid transparent; }}
    QTabBar#workspaces::tab:selected {{ color: {c['text']}; font-weight: bold; border-bottom-color: {c['accent']}; }}
    QProgressBar {{ border: 1px solid {c['border']}; border-radius: 3px; text-align: center; background: {c['base']}; }}
    QProgressBar::chunk {{ background: {c['highlight']}; }}
    QStatusBar {{ color: {c['dim']}; }}
    QToolTip {{ border: 1px solid {c['border']}; }}
    QLabel#value {{ color: {c['accent']}; font-weight: bold; }}
    QLabel#warn {{ color: {c['warn']}; }}
    """


def apply(app: QtWidgets.QApplication, night=False):
    c = NIGHT if night else DARK
    app.setStyle("Fusion")
    app.setPalette(palette(c))
    app.setStyleSheet(stylesheet(c))
    return c
