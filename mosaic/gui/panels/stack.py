"""Stack panel: register and combine light frames (worker processes), and live stacking of the
frames a running sequence saves."""
from __future__ import annotations

from pathlib import Path

from PyQt6 import QtCore, QtWidgets

from ...core.calibration import FitsRows
from ...core.registration import INTERPOLATIONS
from ...core.stacking import (METHODS, NORMALIZATIONS, WEIGHTINGS, StackError, StackOptions, default_output,
                              select_frames)
from .calibration import FITS_GLOBS

AUTO_REFERENCE = "best HFR (automatic)"
CLIPPING = ("kappa-sigma", "winsorized")


class StackPanel(QtWidgets.QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.runner = ctx.stacker
        self.live = ctx.live_stacker
        self.workers = None                 # StackOptions.workers (None: default)
        self.result = None                  # (record, image) of the last stack

        # frames
        self.files = QtWidgets.QListWidget()
        self.files.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.files.setMinimumHeight(110)
        self.add_dir_btn = QtWidgets.QPushButton("Folder...")
        self.add_dir_btn.setToolTip("add the FITS files of a folder")
        self.add_dir_btn.clicked.connect(self._add_folder)
        self.add_files_btn = QtWidgets.QPushButton("Files...")
        self.add_files_btn.clicked.connect(self._add_files)
        self.sessions_btn = QtWidgets.QPushButton("From Sessions")
        self.sessions_btn.setToolTip("the LIGHT frames selected in the Sessions panel (all frames of the selected "
                                     "group when no row is selected)")
        self.sessions_btn.clicked.connect(self.add_from_sessions)
        self.remove_btn = QtWidgets.QPushButton("Remove")
        self.remove_btn.clicked.connect(self._remove_selected)
        self.clear_btn = QtWidgets.QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear)
        self.include_rejected = QtWidgets.QCheckBox("Include frames rejected in Sessions")
        self.include_rejected.toggled.connect(self._update_count)
        self.count_label = QtWidgets.QLabel("")

        # options
        self.method = QtWidgets.QComboBox()
        self.method.addItems(METHODS)
        self.method.setCurrentText("kappa-sigma")
        self.kappa_low = self._dspin(0.5, 10, 3.0)
        self.kappa_high = self._dspin(0.5, 10, 3.0)
        self.iterations = QtWidgets.QSpinBox()
        self.iterations.setRange(1, 20)
        self.iterations.setValue(5)
        self.method.currentTextChanged.connect(self._method_changed)
        self.weighting = QtWidgets.QComboBox()
        self.weighting.addItems(WEIGHTINGS)
        self.weighting.setToolTip("noise: 1 / noise^2 (after normalisation); hfr: 1 / HFR^2; none: equal")
        self.normalization = QtWidgets.QComboBox()
        self.normalization.addItems(NORMALIZATIONS)
        self.normalization.setToolTip("additive: match the background; +scale: also the star fluxes (transparency)")
        self.interpolation = QtWidgets.QComboBox()
        self.interpolation.addItems(list(INTERPOLATIONS))
        self.reference = QtWidgets.QComboBox()
        self.reference.addItem(AUTO_REFERENCE)
        self.calibrate = QtWidgets.QCheckBox("Calibrate with the matching masters")
        self.calibrate.setChecked(True)
        self.mirror = QtWidgets.QCheckBox("Frames are mirrored relative to the reference")
        self.output = QtWidgets.QLineEdit()
        self.output.setPlaceholderText("automatic: <storage root>/stacks/...")
        out_btn = QtWidgets.QPushButton("...")
        out_btn.clicked.connect(self._choose_output)

        self.run_btn = QtWidgets.QPushButton("Stack")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.run)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.runner.cancel)
        self.show_btn = QtWidgets.QPushButton("Show result")
        self.show_btn.clicked.connect(self.show_result)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)

        # live stacking
        self.live_toggle = QtWidgets.QCheckBox("Live stack")
        self.live_toggle.setToolTip("register and add every LIGHT frame the sequence saves; the viewer shows the "
                                    "stack instead of the single frames (saved files stay untouched)")
        self.live_toggle.toggled.connect(self.live.set_enabled)
        self.live_reset = QtWidgets.QPushButton("Reset")
        self.live_reset.setToolTip("start a new live stack with the next frame as the reference")
        self.live_reset.clicked.connect(self.live.reset)
        self.live_label = QtWidgets.QLabel("off")
        self.live_label.setObjectName("value")
        self.live_last = QtWidgets.QLabel("")
        self.live_last.setObjectName("warn")
        self.live_last.setWordWrap(True)

        # layout
        lay = QtWidgets.QVBoxLayout(self)
        fbox = QtWidgets.QGroupBox("Frames")
        fl = QtWidgets.QVBoxLayout(fbox)
        fl.addWidget(self.files, 1)
        row = QtWidgets.QHBoxLayout()
        for b in (self.add_dir_btn, self.add_files_btn, self.sessions_btn, self.remove_btn, self.clear_btn):
            row.addWidget(b)
        row.addStretch()
        fl.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.include_rejected)
        row.addStretch()
        row.addWidget(self.count_label)
        fl.addLayout(row)
        lay.addWidget(fbox, 1)

        obox = QtWidgets.QGroupBox("Combine")
        form = QtWidgets.QFormLayout(obox)
        form.addRow("Method", self.method)
        krow = QtWidgets.QHBoxLayout()
        krow.addWidget(QtWidgets.QLabel("low"))
        krow.addWidget(self.kappa_low)
        krow.addWidget(QtWidgets.QLabel("high"))
        krow.addWidget(self.kappa_high)
        krow.addWidget(QtWidgets.QLabel("iterations"))
        krow.addWidget(self.iterations)
        krow.addStretch()
        form.addRow("Kappa (sigma)", krow)
        form.addRow("Weights", self.weighting)
        form.addRow("Normalisation", self.normalization)
        form.addRow("Interpolation", self.interpolation)
        form.addRow("Reference", self.reference)
        form.addRow(self.calibrate)
        form.addRow(self.mirror)
        orow = QtWidgets.QHBoxLayout()
        orow.addWidget(self.output, 1)
        orow.addWidget(out_btn)
        form.addRow("Save as", orow)
        lay.addWidget(obox)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.run_btn)
        row.addWidget(self.progress, 1)
        row.addWidget(self.cancel_btn)
        row.addWidget(self.show_btn)
        lay.addLayout(row)
        lay.addWidget(self.info)

        lbox = QtWidgets.QGroupBox("Live stacking")
        ll = QtWidgets.QVBoxLayout(lbox)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.live_toggle)
        row.addWidget(self.live_label, 1)
        row.addWidget(self.live_reset)
        ll.addLayout(row)
        ll.addWidget(self.live_last)
        lay.addWidget(lbox)
        self.setMinimumWidth(460)

        ctx.bridge.event.connect(self.on_event)
        self._method_changed(self.method.currentText())
        self._set_running(False)
        self.show_btn.setEnabled(False)
        self._update_count()

    @staticmethod
    def _dspin(lo, hi, val):
        w = QtWidgets.QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(0.1)
        w.setDecimals(2)
        w.setValue(val)
        return w

    # --- frames ------------------------------------------------------------------------------------
    def paths(self):
        return [self.files.item(i).data(QtCore.Qt.ItemDataRole.UserRole) for i in range(self.files.count())]

    def add_paths(self, paths):
        have = set(self.paths())
        for p in (str(p) for p in paths):
            if p in have:
                continue
            have.add(p)
            it = QtWidgets.QListWidgetItem(Path(p).name)
            it.setData(QtCore.Qt.ItemDataRole.UserRole, p)
            it.setToolTip(p)
            self.files.addItem(it)
        self._update_count()

    def clear(self):
        self.files.clear()
        self._update_count()

    def _remove_selected(self):
        for it in self.files.selectedItems():
            self.files.takeItem(self.files.row(it))
        self._update_count()

    def _start_dir(self):
        return self.ctx.profile.storage_root

    def _add_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with light frames", self._start_dir())
        if d:
            self.add_paths(sorted(str(p) for g in FITS_GLOBS for p in Path(d).glob(g)))

    def _add_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Light frames", self._start_dir(),
                                                          "FITS (*.fits *.fit *.fts)")
        self.add_paths(sorted(paths))

    def sessions_frames(self):
        """LIGHT frames selected in the Sessions panel (or all of its group), [] if there is none."""
        win = self.ctx.window
        sp = getattr(win, "sessions_panel", None) if win is not None else None
        if sp is None or self.ctx.library.root is None:
            return []
        frames = sp.selected_frames() or list(sp.model.frames)
        return [f.path for f in frames if f.frame_type == "LIGHT" and f.error is None]

    def add_from_sessions(self):
        paths = self.sessions_frames()
        if not paths:
            self.ctx.error("select LIGHT frames (or a LIGHT group) in the Sessions panel first")
            return
        self.add_paths(paths)

    def _update_count(self, *_):
        paths = self.paths()
        kept, skipped = select_frames(paths, self.ctx.library if self.ctx.library.root else None,
                                      self.include_rejected.isChecked())
        text = f"{len(paths)} frames"
        if skipped:
            text += f", {len(skipped)} rejected in Sessions (left out)"
        self.count_label.setText(text)
        cur = self.reference.currentData()
        self.reference.blockSignals(True)
        self.reference.clear()
        self.reference.addItem(AUTO_REFERENCE, None)
        for p in kept:
            self.reference.addItem(Path(p).name, p)
        i = self.reference.findData(cur) if cur else 0
        self.reference.setCurrentIndex(max(i, 0))
        self.reference.blockSignals(False)
        self.run_btn.setEnabled(bool(kept) and not self.runner.busy)

    def _choose_output(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the stack as", self.output.text() or
                                                     str(Path(self.ctx.profile.storage_root) / "stacks"),
                                                     "FITS (*.fits)")
        if p:
            self.output.setText(p if p.lower().endswith((".fits", ".fit", ".fts")) else p + ".fits")

    # --- running -----------------------------------------------------------------------------------
    def _method_changed(self, method):
        for w in (self.kappa_low, self.kappa_high, self.iterations):
            w.setEnabled(method in CLIPPING)

    def options(self):
        opt = StackOptions(method=self.method.currentText(), kappa_low=self.kappa_low.value(),
                           kappa_high=self.kappa_high.value(), iterations=self.iterations.value(),
                           weighting=self.weighting.currentText(), normalization=self.normalization.currentText(),
                           interpolation=self.interpolation.currentText(), reference=self.reference.currentData(),
                           calibrate=self.calibrate.isChecked(), include_rejected=self.include_rejected.isChecked(),
                           workers=self.workers)
        opt.registration.mirror = self.mirror.isChecked()
        return opt

    def output_path(self, paths, method):
        if self.output.text().strip():
            return Path(self.output.text().strip()).expanduser()
        try:
            target = FitsRows(paths[0]).header.get("OBJECT") or ""
        except (OSError, ValueError):
            target = ""
        return default_output(self.ctx.profile.storage_root, str(target), method, len(paths))

    def run(self):
        paths = self.paths()
        if not paths:
            return False
        opt = self.options()
        kept, _ = select_frames(paths, self.ctx.library if self.ctx.library.root else None, opt.include_rejected)
        try:
            out = self.runner.start(paths, self.output_path(kept or paths, opt.method), opt)
        except (StackError, RuntimeError, OSError) as e:
            self.ctx.error(f"cannot stack: {e}")
            return False
        self.info.setText(f"stacking into {out}")
        return True

    def _set_running(self, on):
        for w in (self.run_btn, self.files, self.add_dir_btn, self.add_files_btn, self.sessions_btn, self.remove_btn,
                  self.clear_btn):
            w.setEnabled(not on)
        self.cancel_btn.setEnabled(on)
        if not on:
            self.progress.setValue(0)
            self._update_count()

    def show_result(self):
        if self.result is not None and self.ctx.window is not None:
            self.ctx.window.viewer.show_frame(self.result[1], binning=(self.result[0] or {}).get("binning"))

    # --- events ------------------------------------------------------------------------------------
    def on_event(self, topic, data):
        if topic == "stack.state":
            self._set_running(data["state"] == "running")
            self.info.setText(data["message"])
            if data["state"] == "done":
                self.result = (data["record"], data["image"])
                self.show_btn.setEnabled(True)
                rec = data["record"]
                self.info.setText(f"{data['message']}\nreference {Path(rec['reference']).name}, "
                                  f"{rec['rejected_fraction'] * 100:.2f}% of values rejected; "
                                  f"weights in {rec['weights_file']}")
        elif topic == "stack.progress":
            self.progress.setValue(int(data["fraction"] * 1000))
            self.info.setText(data["message"])
        elif topic == "stack.live":
            last = data["last"] or {}
            self.live_label.setText(f"{data['frames_used']} frames, {data['frames_rejected']} left out, "
                                    f"{data['total_exposure_s']:.0f} s" +
                                    (f", {data['pending']} waiting" if data["pending"] else ""))
            if last and not last.get("accepted"):
                self.live_last.setText(f"{Path(last['path']).name}: {last['reason']}")
            elif last:
                self.live_last.setText("")
        elif topic == "stack.live_state":
            if self.live_toggle.isChecked() != data["enabled"]:
                self.live_toggle.blockSignals(True)
                self.live_toggle.setChecked(data["enabled"])
                self.live_toggle.blockSignals(False)
            if not data["frames_used"]:
                self.live_label.setText("waiting for frames" if data["enabled"] else "off")
                self.live_last.setText("")
