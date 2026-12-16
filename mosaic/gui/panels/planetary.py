"""Planetary panel: record SER videos around the planet, stack them by lucky imaging, sharpen
with a live preview in the viewer, and derotate several stacks into one image."""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
from PyQt6 import QtCore, QtWidgets

from qhy178.protocol import GAIN_MAX

from ...core import derotation, ephemeris, sharpen
from ...core.fitsio import read_fits
from ...core.planetary import PlanetaryOptions, default_output
from ...core.planetcapture import PLANETS, RecordSettings
from ...core.ser import SerError, SerReader
from ..bridge import run_async

AP_CHOICES = [("automatic", None), ("global only", 0), ("24 px", 24), ("32 px", 32), ("48 px", 48), ("64 px", 64),
              ("96 px", 96), ("128 px", 128)]
GAIN_SCALE = 100          # wavelet slider units per gain 1.0


def _dspin(lo, hi, val, dec=1, step=None, suffix=""):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setValue(val)
    if step:
        w.setSingleStep(step)
    if suffix:
        w.setSuffix(suffix)
    return w


def _ispin(lo, hi, val, suffix=""):
    w = QtWidgets.QSpinBox()
    w.setRange(lo, hi)
    w.setValue(val)
    if suffix:
        w.setSuffix(suffix)
    return w


def _utc(t):
    return _dt.datetime.fromtimestamp(t, _dt.timezone.utc)


class RecordTab(QtWidgets.QWidget):
    def __init__(self, panel):
        super().__init__()
        self.panel, self.ctx = panel, panel.ctx
        self.rec = self.ctx.planet_recorder
        self.roi = None
        self.target = QtWidgets.QComboBox()
        self.target.setEditable(True)
        self.target.addItems(PLANETS)
        self.target.setToolTip("a planet (ephemeris shown below) or any name for the file")
        self.target.currentTextChanged.connect(self.update_ephemeris)
        self.eph = QtWidgets.QLabel("")
        self.eph.setWordWrap(True)
        self.eph.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.exposure = _dspin(0.01, 1000.0, 5.0, 2, 0.5, " ms")
        self.gain = _ispin(0, GAIN_MAX, 30)
        self.bits = QtWidgets.QComboBox()
        self.bits.addItems(["8-bit", "16-bit"])
        self.margin = _dspin(1.1, 4.0, 1.6, 1, 0.1, " x diameter")
        self.find_btn = QtWidgets.QPushButton("Find planet")
        self.find_btn.setToolTip("take one full-sensor frame (or use the live frame) and put the ROI around the planet")
        self.find_btn.clicked.connect(self.find_planet)
        self.full_btn = QtWidgets.QPushButton("Full sensor")
        self.full_btn.clicked.connect(lambda: self.set_roi(None))
        self.roi_label = QtWidgets.QLabel("ROI: full sensor")
        self.roi_label.setObjectName("value")
        self.duration = _dspin(0.5, 3600.0, 60.0, 1, 10.0, " s")
        self.frames = _ispin(0, 10_000_000, 0, " frames")
        self.frames.setSpecialValueText("no frame limit")
        self.record_btn = QtWidgets.QPushButton("Record")
        self.record_btn.setObjectName("primary")
        self.record_btn.clicked.connect(self.record)
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.clicked.connect(self.rec.stop)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        self.process_btn = QtWidgets.QPushButton("Stack this video")
        self.process_btn.setEnabled(False)
        self.process_btn.clicked.connect(self._process_last)
        self.last_path = None

        form = QtWidgets.QFormLayout()
        form.addRow("Target", self.target)
        form.addRow("", self.eph)
        form.addRow("Exposure", self.exposure)
        form.addRow("Gain", self.gain)
        form.addRow("Depth", self.bits)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.find_btn)
        row.addWidget(self.full_btn)
        row.addWidget(self.margin)
        form.addRow("ROI", row)
        form.addRow("", self.roi_label)
        form.addRow("Duration", self.duration)
        form.addRow("or", self.frames)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(form)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.record_btn)
        row.addWidget(self.progress, 1)
        row.addWidget(self.stop_btn)
        lay.addLayout(row)
        lay.addWidget(self.status)
        lay.addWidget(self.process_btn)
        lay.addStretch()
        self._camera_owner = self.ctx.device.owner
        self._mosaic = False                  # a running mosaic owns the camera between its sequences
        self._finding = False
        self.update_ephemeris()
        self.update_state()

    def update_ephemeris(self, *_):
        try:
            e = ephemeris.ephemeris(self.target.currentText(), _dt.datetime.now(_dt.timezone.utc))
        except ValueError:
            self.eph.setText("not a planet: no ephemeris")
            return
        fl = self.ctx.profile.focal_length_mm
        px = f", {ephemeris.disc_diameter_px(e, fl, self.ctx.profile.pixel_um):.0f} px across" if fl > 0 else ""
        self.eph.setText(f"{e.describe()}{px}; rotation {ephemeris.planet(e.planet).period_note}")

    def settings(self):
        frames = self.frames.value() or None
        return RecordSettings(target=self.target.currentText().strip() or "planet", exposure_ms=self.exposure.value(),
                              gain=self.gain.value(), bits=8 if self.bits.currentIndex() == 0 else 16, roi=self.roi,
                              duration_s=self.duration.value() if not frames else None, frames=frames)

    def set_roi(self, roi):
        self.roi = tuple(roi) if roi else None
        if self.roi:
            x, y, w, h = self.roi
            self.roi_label.setText(f"ROI: {w}x{h} at ({x}, {y})")
        else:
            self.roi_label.setText("ROI: full sensor")

    def find_planet(self):
        """From the newest live frame if live view runs, else one full-sensor exposure."""
        from ...core.planetcapture import roi_for_planet
        viewer = self.panel.viewer()
        if self.ctx.device.live and viewer is not None and viewer.frame is not None:
            found = roi_for_planet(viewer.image, viewer.frame, self.margin.value())
            self._found(found[0] if found else None)
            return
        self._finding = True
        self.update_state()
        self.status.setText("looking for the planet...")

        def done(result):
            self._finding = False
            self._found(result[0])

        def failed(e):
            self._finding = False
            self.update_state()
            self.ctx.error(f"cannot find the planet: {e}")
        run_async(self.rec.snap_roi, self.exposure.value(), self.gain.value(), 8, self.margin.value(),
                  on_done=done, on_error=failed)

    def _found(self, roi):
        if roi is None:
            self.status.setText("no planet found in the frame")
        else:
            self.set_roi(roi)
            self.status.setText("ROI set around the planet")
        self.update_state()

    def record(self):
        try:
            path = self.rec.start(self.settings())
        except Exception as e:   # noqa: BLE001 - shown to the user
            self.ctx.error(f"cannot record: {e}")
            return False
        self.status.setText(f"recording {path}")
        return True

    def _process_last(self):
        if self.last_path:
            self.panel.tabs.setCurrentWidget(self.panel.process_tab)
            self.panel.process_tab.set_ser(self.last_path)

    def update_state(self):
        dev = self.ctx.device
        free = (dev.connected and self._camera_owner in (None, dev.LIVE) and not self.rec.busy and not self._finding
                and not self._mosaic)
        self.record_btn.setEnabled(free)
        self.find_btn.setEnabled(free)
        self.stop_btn.setEnabled(self.rec.busy)

    def on_event(self, topic, data):
        if topic == "camera.owner":
            self._camera_owner = data["owner"]
            self.update_state()
        elif topic == "mosaic.state":
            self._mosaic = data["state"] != "idle"
            self.update_state()
        elif topic in ("camera.connected", "camera.disconnected"):
            if topic == "camera.disconnected":
                self._camera_owner = None
            self.update_state()
        elif topic == "planetary.record":
            self.status.setText(data["message"])
            if data["state"] != "running":
                self.progress.setValue(0)
                if data["stats"] and data["stats"]["frames"]:
                    self.last_path = data["path"]
                    self.process_btn.setEnabled(True)
                    st = data["stats"]
                    self.status.setText(f"{data['message']}\nexpected {st['expected_frames']} frames from the frame "
                                        f"period, {st['missing']} missing, {st['resyncs']} USB resyncs")
            self.update_state()
        elif topic == "planetary.record_progress":
            if data["duration_s"]:
                self.progress.setValue(int(1000 * min(1.0, data["elapsed_s"] / data["duration_s"])))
            elif data["total_frames"]:
                self.progress.setValue(int(1000 * min(1.0, data["frames"] / data["total_frames"])))
            self.status.setText(f"{data['frames']} frames, {data['elapsed_s']:.1f} s, {data['fps']:.1f} fps, "
                                f"{data['dropped']} dropped")


class ProcessTab(QtWidgets.QWidget):
    def __init__(self, panel):
        super().__init__()
        self.panel, self.ctx = panel, panel.ctx
        self.runner = self.ctx.planetary
        self.workers = None                    # PlanetaryOptions.workers (tests: 0)
        self.result = None                     # (record, stack image)
        self.sharpened = None
        self._gen = 0                          # preview generation: the newest request wins
        self._busy_preview = False
        self._pending_preview = False

        self.ser = QtWidgets.QLineEdit()
        self.ser.setPlaceholderText("SER video")
        self.ser.editingFinished.connect(lambda: self.set_ser(self.ser.text()))
        open_btn = QtWidgets.QPushButton("Open...")
        open_btn.clicked.connect(self._open)
        self.ser_info = QtWidgets.QLabel("")
        self.keep = _dspin(0.1, 100.0, 25.0, 1, 5.0, " %")
        self.ap = QtWidgets.QComboBox()
        for text, value in AP_CHOICES:
            self.ap.addItem(text, value)
        self.ap.setToolTip("alignment-point box size: automatic = a third of the planet radius")
        self.clip = QtWidgets.QCheckBox("Sigma clipping")
        self.kappa = _dspin(1.0, 5.0, 2.5, 1, 0.1)
        self.run_btn = QtWidgets.QPushButton("Stack")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.run)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.runner.cancel)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)

        # sharpening
        self.gains, self.denoise, self.gain_labels = [], [], []
        sgrid = QtWidgets.QGridLayout()
        sgrid.addWidget(QtWidgets.QLabel("layer"), 0, 0)
        sgrid.addWidget(QtWidgets.QLabel("gain"), 0, 1)
        sgrid.addWidget(QtWidgets.QLabel("denoise"), 0, 3)
        for j in range(sharpen.LAYERS):
            sl = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            sl.setRange(0, 20 * GAIN_SCALE)
            sl.setValue(GAIN_SCALE)
            sl.setToolTip(f"layer {j + 1}: detail of ~{2 ** j}-{2 ** (j + 1)} px; 1 = unchanged")
            lab = QtWidgets.QLabel("1.00")
            dn = _dspin(0.0, 5.0, 0.0, 1, 0.5)
            dn.setToolTip("soft threshold, in units of the layer's noise")
            sl.valueChanged.connect(self._sharpen_changed)
            dn.valueChanged.connect(self._sharpen_changed)
            sgrid.addWidget(QtWidgets.QLabel(str(j + 1)), j + 1, 0)
            sgrid.addWidget(sl, j + 1, 1)
            sgrid.addWidget(lab, j + 1, 2)
            sgrid.addWidget(dn, j + 1, 3)
            self.gains.append(sl)
            self.gain_labels.append(lab)
            self.denoise.append(dn)
        self.rl_iter = _ispin(0, 200, 0, " iterations")
        self.rl_iter.setSpecialValueText("off")
        self.rl_sigma = _dspin(0.3, 10.0, 1.5, 2, 0.1, " px")
        self.rl_iter.valueChanged.connect(self._sharpen_changed)
        self.rl_sigma.valueChanged.connect(self._sharpen_changed)
        self.reset_btn = QtWidgets.QPushButton("Reset")
        self.reset_btn.clicked.connect(self.reset_sharpening)
        self.fmt = QtWidgets.QComboBox()
        self.fmt.addItems([".png", ".tif"])
        self.save_btn = QtWidgets.QPushButton("Save...")
        self.save_btn.setToolTip("float32 FITS of the sharpened stack and a 16-bit PNG/TIFF next to it")
        self.save_btn.clicked.connect(self.save_dialog)
        self.to_derot_btn = QtWidgets.QPushButton("Add to derotation")
        self.to_derot_btn.clicked.connect(self._to_derotation)

        lay = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.ser, 1)
        row.addWidget(open_btn)
        lay.addLayout(row)
        lay.addWidget(self.ser_info)
        form = QtWidgets.QFormLayout()
        form.addRow("Keep best", self.keep)
        form.addRow("Alignment points", self.ap)
        crow = QtWidgets.QHBoxLayout()
        crow.addWidget(self.clip)
        crow.addWidget(QtWidgets.QLabel("kappa"))
        crow.addWidget(self.kappa)
        crow.addStretch()
        form.addRow("", crow)
        lay.addLayout(form)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.run_btn)
        row.addWidget(self.progress, 1)
        row.addWidget(self.cancel_btn)
        lay.addLayout(row)
        lay.addWidget(self.info)
        box = QtWidgets.QGroupBox("Sharpening (live preview)")
        bl = QtWidgets.QVBoxLayout(box)
        bl.addLayout(sgrid)
        rrow = QtWidgets.QHBoxLayout()
        rrow.addWidget(QtWidgets.QLabel("Richardson-Lucy"))
        rrow.addWidget(self.rl_iter)
        rrow.addWidget(self.rl_sigma)
        rrow.addStretch()
        rrow.addWidget(self.reset_btn)
        bl.addLayout(rrow)
        srow = QtWidgets.QHBoxLayout()
        srow.addWidget(self.save_btn)
        srow.addWidget(self.fmt)
        srow.addStretch()
        srow.addWidget(self.to_derot_btn)
        bl.addLayout(srow)
        lay.addWidget(box)
        lay.addStretch()
        self._set_running(False)

    # --- input -------------------------------------------------------------------------------------
    def _open(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "SER video", self.ctx.profile.storage_root, "SER (*.ser)")
        if p:
            self.set_ser(p)

    def set_ser(self, path):
        self.ser.setText(str(path))
        try:
            rd = SerReader(path)
        except (OSError, SerError) as e:
            self.ser_info.setText(f"cannot read: {e}")
            self.run_btn.setEnabled(False)
            return False
        ts = "timestamps" if rd.timestamps is not None else "no timestamps"
        span = f", {rd.timestamps[-1] - rd.timestamps[0]:.1f} s" if rd.timestamps is not None and len(rd) > 1 else ""
        self.ser_info.setText(f"{len(rd)} frames {rd.width}x{rd.height} {rd.bits}-bit, {ts}{span}"
                              + (" (recovered: the file was not closed)" if rd.recovered else ""))
        self.run_btn.setEnabled(not self.runner.busy and len(rd) > 0)
        return True

    def options(self):
        return PlanetaryOptions(keep_percent=self.keep.value(), ap_size=self.ap.currentData(),
                                sigma_clip=self.clip.isChecked(), kappa=self.kappa.value(), workers=self.workers)

    def run(self):
        path = self.ser.text().strip()
        if not path or not self.set_ser(path):
            return False
        from ...core.planetary import recorded_target
        target = recorded_target(path) or Path(path).stem.split("_")[0]
        out = default_output(self.ctx.profile.storage_root, target)
        opt = self.options()
        opt.target = target
        try:
            self.runner.start(path, out, opt)
        except Exception as e:   # noqa: BLE001 - shown to the user
            self.ctx.error(f"cannot stack: {e}")
            return False
        self.out_path = out
        return True

    def _set_running(self, on):
        self.run_btn.setEnabled(not on and bool(self.ser.text().strip()))
        self.cancel_btn.setEnabled(on)
        for w in [self.save_btn, self.to_derot_btn, self.reset_btn]:
            w.setEnabled(not on and self.result is not None)
        if not on:
            self.progress.setValue(0)

    # --- sharpening ---------------------------------------------------------------------------------
    def sharpen_settings(self):
        return sharpen.SharpenSettings(gains=[s.value() / GAIN_SCALE for s in self.gains],
                                       denoise=[d.value() for d in self.denoise],
                                       rl_iterations=self.rl_iter.value(), rl_sigma=self.rl_sigma.value())

    def reset_sharpening(self):
        for s in self.gains:
            s.blockSignals(True)
            s.setValue(GAIN_SCALE)
            s.blockSignals(False)
        for d in self.denoise:
            d.blockSignals(True)
            d.setValue(0.0)
            d.blockSignals(False)
        self.rl_iter.setValue(0)
        self._sharpen_changed()

    def _sharpen_changed(self, *_):
        for s, lab in zip(self.gains, self.gain_labels):
            lab.setText(f"{s.value() / GAIN_SCALE:.2f}")
        if self.result is None:
            return
        if self._busy_preview:
            self._pending_preview = True       # one request in flight at a time; the newest wins
            return
        self._preview()

    def _preview(self):
        self._busy_preview, self._pending_preview = True, False
        self._gen += 1
        gen, st = self._gen, self.sharpen_settings()

        def done(img):
            self._busy_preview = False
            if gen == self._gen:
                self.sharpened = img
                self.panel.show(img)
            if self._pending_preview:
                self._preview()

        def failed(e):
            self._busy_preview = False
            self.ctx.error(f"sharpening failed: {e}")
        run_async(sharpen.sharpen, self.result[1], st, on_done=done, on_error=failed)

    def current_image(self):
        if self.result is None:
            return None
        st = self.sharpen_settings()
        return self.result[1] if st.identity else sharpen.sharpen(self.result[1], st)

    def save(self, fits_path, fmt=".png"):
        """Write the sharpened stack (FITS, plus the 16-bit image next to it). Returns the paths."""
        img = self.current_image()
        rec = self.result[0]
        st = self.sharpen_settings()
        hdr = {"IMAGETYP": "Light Frame", "SWCREATE": "mosaic planetary", "SHARPEN": st.describe()[:68],
               "NCOMBINE": int(rec["kept"])}
        if rec.get("target"):
            hdr["OBJECT"] = rec["target"]
        if rec.get("time_mid_iso"):
            hdr["DATE-AVG"] = (rec["time_mid_iso"], "UTC mean time of the frames stacked")
        fits_path = Path(fits_path)
        a = sharpen.save(img, fits_path, hdr)
        b = sharpen.save(img, fits_path.with_suffix(fmt))
        self.ctx.bus.log(f"saved {a} and {b.name}")
        return a, b

    def save_dialog(self):
        if self.result is None:
            return
        base = Path(self.result[0].get("output") or Path(self.ctx.profile.storage_root) / "planetary" / "stack.fits")
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the sharpened stack",
                                                     str(base.with_name(base.stem + "_sharp.fits")), "FITS (*.fits)")
        if p:
            try:
                self.save(p if p.lower().endswith(".fits") else p + ".fits", self.fmt.currentText())
            except Exception as e:   # noqa: BLE001 - shown to the user
                self.ctx.error(f"cannot save: {e}")

    def _to_derotation(self):
        rec = self.result[0] if self.result else None
        if rec is None or not rec.get("output"):
            return
        self.panel.derot_tab.add_paths([rec["output"]])
        self.panel.tabs.setCurrentWidget(self.panel.derot_tab)

    def on_event(self, topic, data):
        if topic == "planetary.state":
            self.info.setText(data["message"])
            if data["state"] == "done":
                self.result = (data["record"], data["image"])
                self.sharpened = None
                rec = data["record"]
                q = rec["quality"]
                self.info.setText(f"{data['message']}\nquality (Laplacian energy) best {q['best']:.3g}, median "
                                  f"{q['median']:.3g}, worst kept {q['worst_kept']:.3g}; {len(rec['rejected'])} "
                                  f"frames rejected" + (f"; saved {rec['output']}" if rec.get("output") else ""))
                st = self.sharpen_settings()
                if st.identity:
                    self.panel.show(data["image"])
                else:
                    self._preview()
            self._set_running(data["state"] == "running")
        elif topic == "planetary.progress":
            self.progress.setValue(int(data["fraction"] * 1000))
            self.info.setText(data["message"])


class DerotateTab(QtWidgets.QWidget):
    COLS = ("file", "time (UTC)", "weight", "rotation")

    def __init__(self, panel):
        super().__init__()
        self.panel, self.ctx = panel, panel.ctx
        self.items = []                        # [{"path", "image", "time", "header"}]
        self.result = None
        self.planet = QtWidgets.QComboBox()
        self.planet.addItems(PLANETS)
        self.planet.currentTextChanged.connect(self._update_table)
        self.period = QtWidgets.QLabel("")
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setMinimumHeight(110)
        self.table.itemChanged.connect(self._weight_edited)
        add = QtWidgets.QPushButton("Add stacks...")
        add.clicked.connect(self._add_dialog)
        rem = QtWidgets.QPushButton("Remove")
        rem.clicked.connect(self._remove)
        self.north = _dspin(0.0, 359.9, 0.0, 1, 1.0, " deg")
        self.north.setToolTip("where celestial north points in the stacks, clockwise from up on screen")
        self.mirrored = QtWidgets.QCheckBox("Mirrored (east right of north)")
        self.solution_btn = QtWidgets.QPushButton("From the last plate solution")
        self.solution_btn.setToolTip("use the camera orientation of the last solved frame (same camera rotation)")
        self.solution_btn.clicked.connect(self.use_solution)
        self.mean_time = QtWidgets.QCheckBox("Weighted mean time")
        self.mean_time.setChecked(True)
        self.ref_time = QtWidgets.QDateTimeEdit()
        self.ref_time.setTimeSpec(QtCore.Qt.TimeSpec.UTC)
        self.ref_time.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        self.ref_time.setEnabled(False)
        self.mean_time.toggled.connect(lambda on: self.ref_time.setEnabled(not on))
        self.ref_time.dateTimeChanged.connect(self._update_table)
        self.combine_btn = QtWidgets.QPushButton("Derotate and combine")
        self.combine_btn.setObjectName("primary")
        self.combine_btn.clicked.connect(self.combine)
        self.save_btn = QtWidgets.QPushButton("Save...")
        self.save_btn.clicked.connect(self.save_dialog)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)

        lay = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        form.addRow("Planet", self.planet)
        form.addRow("", self.period)
        lay.addLayout(form)
        lay.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(add)
        row.addWidget(rem)
        row.addStretch()
        lay.addLayout(row)
        form = QtWidgets.QFormLayout()
        orow = QtWidgets.QHBoxLayout()
        orow.addWidget(self.north)
        orow.addWidget(self.mirrored)
        form.addRow("North on screen", orow)
        form.addRow("", self.solution_btn)
        trow = QtWidgets.QHBoxLayout()
        trow.addWidget(self.mean_time)
        trow.addWidget(self.ref_time, 1)
        form.addRow("Reference time", trow)
        lay.addLayout(form)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.combine_btn)
        row.addWidget(self.save_btn)
        row.addStretch()
        lay.addLayout(row)
        lay.addWidget(self.info)
        self._update_table()

    # --- inputs ------------------------------------------------------------------------------------
    def _add_dialog(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Planet stacks", str(Path(self.ctx.profile.storage_root)
                                                                                       / "planetary"),
                                                          "FITS (*.fits *.fit *.fts)")
        self.add_paths(paths)

    def add_paths(self, paths):
        for p in paths:
            if any(it["path"] == str(p) for it in self.items):
                continue
            try:
                img, hdr = read_fits(p)
                t = derotation.header_time(hdr)
            except Exception as e:   # noqa: BLE001 - shown to the user
                self.ctx.error(f"cannot use {Path(p).name}: {e}")
                continue
            self.items.append({"path": str(p), "image": np.asarray(img, np.float32), "time": t, "header": hdr,
                               "weight": 1.0})
            obj = str(hdr.get("OBJECT", "")).strip().capitalize()
            if obj in PLANETS and len(self.items) == 1:
                self.planet.setCurrentText(obj)
        self._update_table()

    def _remove(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            del self.items[r]
        self._update_table()

    def use_solution(self):
        solved = self.ctx.pointing.last
        if solved is None or not self.items:
            self.ctx.error("no plate solution yet (or no stack to orient)")
            return
        sol = solved.solution
        e = ephemeris.ephemeris(self.planet.currentText(), _utc(self.items[0]["time"]))
        # the screen angle of north from the solution: north = pole angle for P = 0
        angle, mirrored = derotation.from_sky(0.0, sol.rotation_deg, sol.flipped)
        self.north.setValue(angle)
        self.mirrored.setChecked(mirrored)
        self.info.setText(f"orientation from the plate solution: rotation {sol.rotation_deg:.1f} deg"
                          f"{', mirrored' if sol.flipped else ''}; pole P = {e.pole_pa_deg:.1f} deg")

    def t_ref(self):
        if not self.items:
            return None
        if self.mean_time.isChecked():
            w = [max(it["weight"], 0.0) for it in self.items]
            return sum(it["time"] * k for it, k in zip(self.items, w)) / max(sum(w), 1e-12)
        return self.ref_time.dateTime().toSecsSinceEpoch()

    def _update_table(self, *_):
        pl = ephemeris.planet(self.planet.currentText())
        rate = pl.rate_deg_per_day()
        self.period.setText(f"rotation {pl.period_note}")
        t_ref = self.t_ref()
        if t_ref is not None and self.mean_time.isChecked():
            self.ref_time.blockSignals(True)
            self.ref_time.setDateTime(QtCore.QDateTime.fromSecsSinceEpoch(int(round(t_ref)), QtCore.QTimeZone(b"UTC")))
            self.ref_time.blockSignals(False)
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.items))
        for r, it in enumerate(self.items):
            vals = (Path(it["path"]).name, _utc(it["time"]).strftime("%Y-%m-%d %H:%M:%S"), f"{it['weight']:g}",
                    f"{rate * (t_ref - it['time']) / 86400:+.2f} deg")
            for c, v in enumerate(vals):
                cell = QtWidgets.QTableWidgetItem(v)
                if c != 2:
                    cell.setFlags(cell.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(r, c, cell)
        self.table.blockSignals(False)
        self.combine_btn.setEnabled(len(self.items) >= 1)
        self.save_btn.setEnabled(self.result is not None)

    def _weight_edited(self, item):
        if item.column() != 2:
            return
        try:
            self.items[item.row()]["weight"] = max(0.0, float(item.text()))
        except ValueError:
            pass
        self._update_table()

    # --- combining --------------------------------------------------------------------------------
    def inputs(self):
        """DerotInput per stack, with the disc measured on the image and D_E and P from the ephemeris."""
        name = self.planet.currentText()
        pl = ephemeris.planet(name)
        out = []
        for it in self.items:
            e = ephemeris.ephemeris(name, _utc(it["time"]))
            pa = derotation.pole_angle_on_screen(e.pole_pa_deg, self.north.value(), self.mirrored.isChecked())
            g = derotation.measure_geometry(it["image"], pa, self.mirrored.isChecked(), e.sub_earth_lat_deg,
                                            pl.flattening)
            out.append(derotation.DerotInput(it["image"], it["time"], g, it["weight"], Path(it["path"]).name))
        return out

    def combine(self):
        if not self.items:
            return False
        try:
            inputs = self.inputs()
        except ValueError as e:
            self.ctx.error(f"cannot derotate: {e}")
            return False
        t_ref, planet = self.t_ref(), self.planet.currentText()
        self.combine_btn.setEnabled(False)
        self.info.setText("derotating...")

        def done(res):
            self.result = res
            self.combine_btn.setEnabled(True)
            self.save_btn.setEnabled(True)
            self.info.setText(f"combined {len(inputs)} stacks at {_utc(res.t_ref):%Y-%m-%d %H:%M:%S} UTC; rotations "
                              + ", ".join(f"{a:+.1f}" for a in res.angles_deg) + " deg")
            self.panel.show(res.image)

        def failed(e):
            self.combine_btn.setEnabled(True)
            self.ctx.error(f"derotation failed: {e}")
        run_async(derotation.combine, inputs, t_ref, None, planet, on_done=done, on_error=failed)
        return True

    def save(self, fits_path, fmt=".png"):
        res = self.result
        hdr = {"IMAGETYP": "Light Frame", "SWCREATE": "mosaic derotation", "OBJECT": self.planet.currentText(),
               "DATE-AVG": (_utc(res.t_ref).strftime("%Y-%m-%dT%H:%M:%S"), "UTC derotation reference time"),
               "NCOMBINE": (len(res.angles_deg), "stacks derotated and combined")}
        for i, it in enumerate(self.items[:99], 1):
            hdr[f"DEROT{i:03d}"] = Path(it["path"]).name[:68]
        a = sharpen.save(res.image, fits_path, hdr)
        b = sharpen.save(res.image, Path(fits_path).with_suffix(fmt))
        self.ctx.bus.log(f"saved {a} and {b.name}")
        return a, b

    def save_dialog(self):
        if self.result is None:
            return
        base = Path(self.ctx.profile.storage_root) / "planetary" / f"{self.planet.currentText()}_derotated.fits"
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the derotated image", str(base), "FITS (*.fits)")
        if p:
            try:
                self.save(p if p.lower().endswith(".fits") else p + ".fits")
            except Exception as e:   # noqa: BLE001 - shown to the user
                self.ctx.error(f"cannot save: {e}")


class PlanetaryPanel(QtWidgets.QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.tabs = QtWidgets.QTabWidget()
        self.record_tab = RecordTab(self)
        self.process_tab = ProcessTab(self)
        self.derot_tab = DerotateTab(self)
        self.tabs.addTab(self.record_tab, "Record")
        self.tabs.addTab(self.process_tab, "Stack")
        self.tabs.addTab(self.derot_tab, "Derotate")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.tabs)
        self.setMinimumWidth(420)
        ctx.bridge.event.connect(self.on_event)

    def viewer(self):
        w = self.ctx.window
        return getattr(w, "viewer", None) if w is not None else None

    def show(self, image):
        v = self.viewer()
        if v is not None and image is not None:
            v.clear_solution()
            v.show_frame(image)

    def apply_theme(self):
        """Colours come from the application palette and style sheet (theme.py): nothing to redo."""
        self.update()

    def on_event(self, topic, data):
        if topic.startswith("planetary.record") or topic in ("camera.owner", "camera.connected",
                                                             "camera.disconnected", "mosaic.state"):
            self.record_tab.on_event(topic, data)
        elif topic in ("planetary.state", "planetary.progress"):
            self.process_tab.on_event(topic, data)
