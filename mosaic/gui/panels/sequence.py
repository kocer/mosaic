"""Sequence panel: steps table, run/pause/abort, progress. While a mosaic runs, its sequences
belong to the Mosaic panel: Start, Pause and Abort here are disabled (and the Sequencer would
refuse them)."""
from __future__ import annotations

from PyQt6 import QtCore, QtWidgets

from ...core.sequence import Sequence, Step
from ...core.storage import FRAME_TYPES
from .camera import ROI_PRESETS

COLS = ["", "Type", "Count", "Exposure s", "Gain", "Offs", "Bits", "Bin", "Region"]


def fmt_eta(s):
    s = int(round(s))
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"


class SequencePanel(QtWidgets.QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.target = QtWidgets.QLineEdit()
        self.target.setPlaceholderText("target name, e.g. M42")
        self.table = QtWidgets.QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(len(COLS) - 1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.setMinimumWidth(560)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)

        add = QtWidgets.QPushButton("Add step")
        add.clicked.connect(lambda: self.add_step(self._step_from_camera()))
        rm = QtWidgets.QPushButton("Remove")
        rm.clicked.connect(self.remove_selected)
        up = QtWidgets.QPushButton("Up")
        up.clicked.connect(lambda: self.move_selected(-1))
        down = QtWidgets.QPushButton("Down")
        down.clicked.connect(lambda: self.move_selected(1))
        load = QtWidgets.QPushButton("Load...")
        load.clicked.connect(self.load)
        save = QtWidgets.QPushButton("Save...")
        save.clicked.connect(self.save)

        self.run_btn = QtWidgets.QPushButton("Start")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.start)
        self.pause_btn = QtWidgets.QPushButton("Pause")
        self.pause_btn.clicked.connect(self.pause_resume)
        self.abort_btn = QtWidgets.QPushButton("Abort")
        self.abort_btn.clicked.connect(self.abort)
        self.progress = QtWidgets.QProgressBar()
        self.info = QtWidgets.QLabel("idle")
        self.last = QtWidgets.QLabel("")
        self.last.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.last.setWordWrap(True)

        top = QtWidgets.QFormLayout()
        top.addRow("Target", self.target)
        edit = QtWidgets.QHBoxLayout()
        for b in (add, rm, up, down):
            edit.addWidget(b)
        edit.addStretch()
        edit.addWidget(load)
        edit.addWidget(save)
        run = QtWidgets.QHBoxLayout()
        run.addWidget(self.run_btn)
        run.addWidget(self.pause_btn)
        run.addWidget(self.abort_btn)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.table, 1)
        lay.addLayout(edit)
        lay.addLayout(run)
        lay.addWidget(self.progress)
        lay.addWidget(self.info)
        lay.addWidget(self.last)
        self._mosaic = False                    # a mosaic runs (mosaic.state)
        self._owner = ctx.device.owner          # camera owner (camera.owner)
        ctx.bridge.event.connect(self.on_event)
        self._set_running(False)
        self.add_step(Step("LIGHT", count=20, exposure_s=10, gain=30))

    # --- table <-> steps ---------------------------------------------------------------------
    def _step_from_camera(self):
        s = self.ctx.camera_panel.current_settings() if self.ctx.camera_panel else None
        if not s:
            return Step()
        return Step("LIGHT", count=10, exposure_s=s["exposure_us"] / 1e6, gain=s["gain"], offset=s["offset"],
                    bits=s["bits"], bin=s["bin"], roi=s["roi"])

    def add_step(self, step: Step, row=None):
        row = self.table.rowCount() if row is None else row
        self.table.insertRow(row)
        on = QtWidgets.QCheckBox()
        on.setChecked(step.enabled)
        ftype = QtWidgets.QComboBox()
        ftype.addItems(FRAME_TYPES)
        ftype.setCurrentText(step.frame_type)
        count = QtWidgets.QSpinBox()
        count.setRange(1, 100000)
        count.setValue(step.count)
        exp = QtWidgets.QDoubleSpinBox()
        exp.setDecimals(4)
        exp.setRange(0.0001, 3600)
        exp.setStepType(QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        exp.setValue(step.exposure_s)
        gain = QtWidgets.QSpinBox()
        gain.setRange(0, 51)
        gain.setValue(step.gain)
        offset = QtWidgets.QSpinBox()
        offset.setRange(0, 1023)
        offset.setValue(step.offset)
        bits = QtWidgets.QComboBox()
        bits.addItems(["16", "8"])
        bits.setCurrentText(str(step.bits))
        binning = QtWidgets.QSpinBox()
        binning.setRange(1, 4)
        binning.setValue(step.bin)
        region = QtWidgets.QComboBox()
        for name, _ in ROI_PRESETS:
            region.addItem(name.replace(" centre", "").replace("Full ", ""))
        region.setCurrentIndex(next((i for i, (_, r) in enumerate(ROI_PRESETS) if r == step.roi), 0))
        for w in (count, exp, gain, offset, binning):
            w.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
            w.setFrame(False)
        exp.setDecimals(3)
        for col, w in enumerate((on, ftype, count, exp, gain, offset, bits, binning, region)):
            self.table.setCellWidget(row, col, w)

    def step_at(self, row) -> Step:
        w = [self.table.cellWidget(row, c) for c in range(len(COLS))]
        return Step(frame_type=w[1].currentText(), count=w[2].value(), exposure_s=w[3].value(), gain=w[4].value(),
                    offset=w[5].value(), bits=int(w[6].currentText()), bin=w[7].value(),
                    roi=ROI_PRESETS[w[8].currentIndex()][1], enabled=w[0].isChecked())

    def sequence(self) -> Sequence:
        return Sequence(name=self.target.text() or "sequence", target=self.target.text().strip(),
                        steps=[self.step_at(r) for r in range(self.table.rowCount())])

    def set_sequence(self, seq: Sequence):
        self.table.setRowCount(0)
        self.target.setText(seq.target)
        for s in seq.steps:
            self.add_step(s)

    def remove_selected(self):
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)

    def move_selected(self, d):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if len(rows) != 1:
            return
        r = rows[0]
        if not 0 <= r + d < self.table.rowCount():
            return
        step = self.step_at(r)
        self.table.removeRow(r)
        self.add_step(step, r + d)
        self.table.selectRow(r + d)

    def load(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load sequence", "", "Sequence (*.json)")
        if path:
            try:
                self.set_sequence(Sequence.load(path))
            except (OSError, ValueError, TypeError) as e:
                self.ctx.error(f"cannot load {path}: {e}")

    def save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save sequence", f"{self.target.text() or 'sequence'}.json",
                                                        "Sequence (*.json)")
        if path:
            self.sequence().save(path)

    # --- running -------------------------------------------------------------------------------
    def start(self):
        try:
            seq = self.sequence().validate()
            self.ctx.sequencer.start(seq)
        except Exception as e:
            self.ctx.error(str(e))

    def pause_resume(self):
        sq = self.ctx.sequencer
        try:
            sq.resume() if sq.state == "paused" else sq.pause()
        except Exception as e:     # noqa: BLE001 - SequenceBusy: the mosaic's sequence
            self.ctx.error(str(e))

    def abort(self):
        try:
            self.ctx.sequencer.abort()
        except Exception as e:     # noqa: BLE001 - SequenceBusy: the mosaic's sequence
            self.ctx.error(str(e))

    def _set_running(self, running, state="idle"):
        sq = self.ctx.sequencer
        mine = not self._mosaic and sq.controller is None        # not the mosaic's sequence
        free = self._owner in (None, self.ctx.device.LIVE)       # Pointing may hold the camera
        self.run_btn.setEnabled(not running and self.ctx.device.connected and free and not self._mosaic)
        self.pause_btn.setEnabled(running and state in ("running", "paused") and mine)
        self.pause_btn.setText("Resume" if state == "paused" else "Pause")
        self.abort_btn.setEnabled(running and mine)
        self.table.setEnabled(not running)
        self.target.setEnabled(not running)

    def on_event(self, topic, data):
        if topic == "sequence.state":
            self._set_running(data["state"] != "idle", data["state"])
            if data["state"] != "idle":
                self.info.setText(data["state"])
        elif topic in ("camera.connected", "camera.disconnected", "camera.owner", "mosaic.state"):
            if topic == "camera.owner":
                self._owner = data["owner"]
            elif topic == "camera.disconnected":
                self._owner = None
            elif topic == "mosaic.state":
                self._mosaic = data["state"] != "idle"
            self._set_running(self.ctx.sequencer.state != "idle", self.ctx.sequencer.state)
        elif topic == "sequence.progress":
            self.progress.setMaximum(data["frames_total"])
            self.progress.setValue(data["frames_done"])
            self.info.setText(f"step {data['step_index'] + 1}/{data['step_count']}, frame {data['frame_index'] + 1}"
                              f"  |  {data['frames_done']}/{data['frames_total']}  |  ETA {fmt_eta(data['eta_s'])}")
        elif topic == "sequence.saved":
            st = data["stats"]
            self.last.setText(f"{data['path']}\nmedian {st['median']:.0f}  max {st['max']}")
        elif topic == "sequence.finished":
            self.info.setText(data["message"])
