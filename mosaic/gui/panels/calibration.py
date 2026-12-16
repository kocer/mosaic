"""Calibration panel: the master library, building masters (worker process), and display-only
calibration of the live view."""
from __future__ import annotations

import time
from pathlib import Path

from PyQt6 import QtCore, QtGui, QtWidgets

from ...core.calibration import (DEFAULT_SUBTRACT, MASTER_TYPES, METHODS, BuildOptions, CalibrationError,
                                 FitsRows, mode_from_settings)

COLS = ["Type", "Exposure", "Gain", "Offs", "Bits", "Bin", "Region", "Frames", "Age", "Status", "Method"]
STATUS_COL = COLS.index("Status")
BUILD_ORDER = ("BIAS", "DARKFLAT", "DARK", "FLAT")
FITS_GLOBS = ("*.fits", "*.fit", "*.fts")


def fmt_age(hours):
    if hours is None:
        return "?"
    if hours < 1:
        return f"{hours * 60:.0f} min"
    return f"{hours:.1f} h" if hours < 48 else f"{hours / 24:.0f} d"


def frame_type_of(path):
    """FRAMETYP of a FITS file (header only), or None."""
    try:
        v = FitsRows(path).header.get("FRAMETYP")
    except (OSError, ValueError):
        return None
    return v if v in MASTER_TYPES else None


class BuildDialog(QtWidgets.QDialog):
    """Pick frames (files or a folder) and options for one master."""

    def __init__(self, start_dir="", paths=(), kind=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Build calibration master")
        self.start_dir = start_dir
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(MASTER_TYPES)
        self.files = QtWidgets.QListWidget()
        self.files.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        add_files = QtWidgets.QPushButton("Add files...")
        add_files.clicked.connect(self._add_files)
        add_dir = QtWidgets.QPushButton("Add folder...")
        add_dir.clicked.connect(self._add_folder)
        rm = QtWidgets.QPushButton("Remove")
        rm.clicked.connect(lambda: [self.files.takeItem(self.files.row(i)) for i in self.files.selectedItems()])
        self.method = QtWidgets.QComboBox()
        self.method.addItems(METHODS)
        self.kappa = QtWidgets.QDoubleSpinBox()
        self.kappa.setRange(0.5, 10)
        self.kappa.setSingleStep(0.1)
        self.kappa.setValue(3.0)
        self.iterations = QtWidgets.QSpinBox()
        self.iterations.setRange(1, 20)
        self.iterations.setValue(5)
        self.method.currentTextChanged.connect(lambda m: (self.kappa.setEnabled(m == "sigma-clip"),
                                                          self.iterations.setEnabled(m == "sigma-clip")))
        self.subtract = QtWidgets.QCheckBox()
        self.kind.currentTextChanged.connect(self._kind_changed)

        f = QtWidgets.QFormLayout(self)
        f.addRow("Master type", self.kind)
        f.addRow(self.files)
        row = QtWidgets.QHBoxLayout()
        for b in (add_files, add_dir, rm):
            row.addWidget(b)
        row.addStretch()
        f.addRow(row)
        f.addRow("Combine", self.method)
        f.addRow("Kappa (sigma)", self.kappa)
        f.addRow("Iterations", self.iterations)
        f.addRow(self.subtract)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok |
                                        QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setText("Build")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.resize(560, 480)
        self._kind_changed(self.kind.currentText())
        self.add_paths(paths)
        if kind:
            self.kind.setCurrentText(kind)

    def _kind_changed(self, kind):
        self.subtract.setText({"DARK": "Subtract the matching master bias (needed to scale darks later)",
                               "DARKFLAT": "Subtract the matching master bias",
                               "FLAT": "Subtract the matching dark-flat (else master bias)"}.get(kind, ""))
        self.subtract.setVisible(kind != "BIAS")
        self.subtract.setChecked(DEFAULT_SUBTRACT[kind])

    def add_paths(self, paths):
        have = set(self.paths())
        new = [str(p) for p in paths if str(p) not in have]
        for p in new:
            self.files.addItem(p)
        if new and self.files.count() == len(new):          # first files: guess the type
            kind = frame_type_of(new[0])
            if kind:
                self.kind.setCurrentText(kind)

    def _add_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Calibration frames", self.start_dir,
                                                          "FITS (*.fits *.fit *.fts)")
        self.add_paths(sorted(paths))

    def _add_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with calibration frames", self.start_dir)
        if d:
            self.add_paths(sorted(p for g in FITS_GLOBS for p in Path(d).glob(g)))

    def paths(self):
        return [self.files.item(i).text() for i in range(self.files.count())]

    def options(self):
        return BuildOptions(method=self.method.currentText(), kappa=self.kappa.value(),
                            iterations=self.iterations.value())


class CalibrationPanel(QtWidgets.QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.lib = ctx.calib_library
        self.builder = ctx.calib_builder
        self._settings = None           # qhy178.Settings the match is shown for
        self._pending_steps = []        # finished calibration steps not built yet, oldest first

        self.table = QtWidgets.QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hh.setStretchLastSection(True)
        self.table.verticalHeader().setDefaultSectionSize(24)

        self.build_btn = QtWidgets.QPushButton("Build master...")
        self.build_btn.clicked.connect(self.build_dialog)
        self.delete_btn = QtWidgets.QPushButton("Delete")
        self.delete_btn.clicked.connect(self.delete_selected)
        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.reload)

        self.step_box = QtWidgets.QWidget()
        sl = QtWidgets.QHBoxLayout(self.step_box)
        sl.setContentsMargins(0, 0, 0, 0)
        self.step_label = QtWidgets.QLabel()
        self.step_label.setObjectName("warn")
        self.step_btn = QtWidgets.QPushButton("Build master now")
        self.step_btn.setObjectName("primary")
        self.step_btn.clicked.connect(self.build_from_step)
        sl.addWidget(self.step_label, 1)
        sl.addWidget(self.step_btn)
        self.step_box.hide()

        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.builder.cancel)
        self.build_info = QtWidgets.QLabel("")
        self.build_info.setWordWrap(True)

        self.apply_live = QtWidgets.QCheckBox("Apply calibration to live view")
        self.apply_live.setToolTip("Display only: subtracts the matching dark (or bias) and divides by the flat. "
                                   "Saved frames stay raw.")
        self.apply_live.toggled.connect(self.ctx.live_calibration.set_enabled)
        self.hot_pixels = QtWidgets.QCheckBox("Hot-pixel correction")
        self.hot_pixels.setToolTip("Live view: pixels more than 5 sigma above the master dark's median are replaced "
                                   "by the median of their neighbours (needs a matching dark)")
        self.hot_pixels.toggled.connect(lambda on: setattr(self.ctx.live_calibration, "cosmetic_k", 5.0 if on else None))
        self.match_label = QtWidgets.QLabel("")
        self.match_label.setWordWrap(True)
        self.match_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.build_btn)
        buttons.addWidget(self.delete_btn)
        buttons.addStretch()
        buttons.addWidget(self.refresh_btn)
        prog = QtWidgets.QHBoxLayout()
        prog.addWidget(self.progress, 1)
        prog.addWidget(self.cancel_btn)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.table, 1)
        lay.addLayout(buttons)
        lay.addWidget(self.step_box)
        lay.addLayout(prog)
        lay.addWidget(self.build_info)
        live = QtWidgets.QHBoxLayout()
        live.addWidget(self.apply_live)
        live.addWidget(self.hot_pixels)
        live.addStretch()
        lay.addLayout(live)
        lay.addWidget(self.match_label)
        self.setMinimumWidth(520)

        self._timer = QtCore.QTimer(self)          # ages change while the night goes on
        self._timer.timeout.connect(self.refresh)
        self._timer.start(60_000)
        ctx.bridge.event.connect(self.on_event)
        self._set_building(False)
        self.refresh()

    # --- library view ---------------------------------------------------------------------------
    def current_settings(self):
        if self.ctx.device.connected:
            return self.ctx.device.settings
        if self.ctx.camera_panel is not None:
            from qhy178 import Settings
            try:
                return Settings(**self.ctx.camera_panel.current_settings())
            except (TypeError, ValueError):
                return None
        return None

    def reload(self):
        self.lib.reload()
        self.refresh()

    def refresh(self):
        """Redraw the table and the match for the current camera settings (index in memory)."""
        c = self.ctx.colors
        s = self._settings or self.current_settings()
        plan, status = None, {}
        if s is not None:
            try:
                plan = self.lib.plan(mode_from_settings(s), s.exposure_us / 1e6)
            except ValueError:
                plan = None
        if plan is not None:
            used = {i for i in plan.ids() if i}
            for kind, m in plan.matches.items():
                for cand in m.candidates:
                    rid = cand.record["id"]
                    if rid in used:
                        status[rid] = ("used" + (f"; {'; '.join(cand.warnings)}" if cand.warnings else ""),
                                       c["warn"] if cand.warnings else c["ok"])
                    elif cand.ok:
                        why = ("not needed: the dark used contains the bias" if kind == "BIAS" and plan.dark
                               and plan.bias is None else "a more recent match is used")
                        status[rid] = (f"matches; {why}" + (f"; {'; '.join(cand.warnings)}" if cand.warnings else ""),
                                       c["text"])
                    else:
                        status[rid] = ("no match: " + "; ".join(cand.reasons), c["dim"])
        entries = sorted(self.lib.entries(), key=lambda e: (MASTER_TYPES.index(e["type"]) if e["type"] in MASTER_TYPES
                                                            else 9, -(e.get("frames_end") or e.get("created") or 0)))
        selected = self.selected_id()
        self.table.setRowCount(len(entries))
        now = time.time()
        for r, e in enumerate(entries):
            region = f"{e['width']}x{e['height']} @{e['x0']},{e['y0']}"
            exp = e.get("exposure_s") or 0
            text, color = status.get(e["id"], ("", c["dim"]))
            if e["type"] == "DARKFLAT" and not text:
                text = "used when building flats"
            cells = [e["type"], f"{exp:.4g} s" if e["type"] != "BIAS" else "-", e["gain"], e["offset"], e["bits"],
                     f"{e['bin']}x{e['bin']}", region, e["nframes"], fmt_age(self.lib.age_hours(e, now)), text,
                     e["method"]]
            tip = f"{e['file']}\n{text}" if text else e["file"]
            for col, v in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(str(v))
                it.setData(QtCore.Qt.ItemDataRole.UserRole, e["id"])
                it.setToolTip(tip)
                if col == STATUS_COL:
                    it.setForeground(QtGui.QColor(color))
                self.table.setItem(r, col, it)
            if e["id"] == selected:
                self.table.selectRow(r)
        if s is None:
            self.match_label.setText("Connect the camera to see which masters match its settings.")
        elif plan is not None:
            exp = s.exposure_us / 1e6
            text = f"Current settings ({mode_from_settings(s).describe()}, {exp:.4g} s): {plan.describe()}"
            if plan.notes:
                text += "\n" + "; ".join(plan.notes)
            self.match_label.setText(text)
        self.delete_btn.setEnabled(bool(entries) and not self.builder.busy)

    def selected_id(self):
        items = self.table.selectedItems()
        return items[0].data(QtCore.Qt.ItemDataRole.UserRole) if items else None

    def delete_selected(self, confirm=True):
        mid = self.selected_id()
        if mid is None:
            return
        rec = next((e for e in self.lib.entries() if e["id"] == mid), None)
        if rec is None:
            return
        if confirm and QtWidgets.QMessageBox.question(
                self, "Delete master", f"Delete {rec['file']} from the library and from disk?") != \
                QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self.builder.delete(mid)

    # --- building -------------------------------------------------------------------------------
    def build_dialog(self, paths=(), kind=None):
        d = BuildDialog(self.ctx.profile.storage_root, paths, kind, self)
        if d.exec():
            self.build(d.kind.currentText(), d.paths(), d.options(), d.subtract.isChecked())

    def build(self, kind, paths, options=None, subtract=None):
        """Start a build (worker process); returns False with the reason logged if it cannot start."""
        try:
            self.builder.start(kind, paths, options, subtract=subtract)
        except (CalibrationError, RuntimeError, OSError) as e:
            self.ctx.error(f"cannot build master {kind.lower()}: {e}")
            return False
        return True

    def build_from_step(self):
        """Build the master of the next finished calibration step. Pending steps are ordered bias,
        dark-flat, dark, flat (then by sequence order), so flats find the bias or dark-flat built
        from the same sequence whatever order the steps ran in."""
        if self._pending_steps and self.build(self._pending_steps[0]["kind"], self._pending_steps[0]["paths"]):
            self._pending_steps.pop(0)
            self._show_steps()

    def _show_steps(self):
        if not self._pending_steps:
            self.step_box.hide()
            return
        step = self._pending_steps[0]
        done = "" if step["complete"] else " (step not completed)"
        more = f"  (+{len(self._pending_steps) - 1} more)" if len(self._pending_steps) > 1 else ""
        self.step_label.setText(f"{step['kind']} step finished{done}: {len(step['paths'])} frames{more}")
        self.step_box.show()

    def _set_building(self, on):
        self.cancel_btn.setEnabled(on)
        self.build_btn.setEnabled(not on)
        self.step_btn.setEnabled(not on)
        self.delete_btn.setEnabled(not on and self.table.rowCount() > 0)
        if not on:
            self.progress.setValue(0)

    def on_event(self, topic, data):
        if topic == "calibration.build":
            self._set_building(data["state"] == "running")
            self.build_info.setText(data["message"])
            if data["state"] == "done":
                rec = data["record"]
                if rec and rec.get("peak_rss_mb"):
                    self.build_info.setText(f"{data['message']}; worker peak memory {rec['peak_rss_mb']:.0f} MB")
        elif topic == "calibration.progress":
            self.progress.setValue(int(data["fraction"] * 1000))
        elif topic == "calibration.library":
            self.refresh()
        elif topic == "calibration.step_ready":
            self._pending_steps.append(data)
            self._pending_steps.sort(key=lambda st: BUILD_ORDER.index(st["kind"]))   # stable: keeps sequence order
            self._show_steps()
        elif topic == "camera.settings":
            self._settings = data["settings"]
            self.refresh()
        elif topic == "camera.disconnected":
            self._settings = None
            self.refresh()
        elif topic == "calibration.live":
            self.apply_live.blockSignals(True)
            self.apply_live.setChecked(data["enabled"])
            self.apply_live.blockSignals(False)
