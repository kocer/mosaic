"""Mosaic assembly panel: panel files, their footprints on a small sky map, output frame and
blending options; runs `core.assembly` (worker processes) with progress and cancel, shows the
result in the viewer and exports a stretched 16-bit preview."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

from ...core.assembly import (BACKGROUND_MODES, BLENDS, INTERPOLATIONS, AssemblyOptions,
                              binned_wcs_header, default_output, export_preview, footprints, is_weight_map)
from ..bridge import run_async
from .calibration import FITS_GLOBS
from .mount import parse_sexagesimal


class AssemblyPanel(QtWidgets.QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.runner = ctx.assembler
        self.workers = None                 # AssemblyOptions.workers (None: default)
        self.result = None                  # (record, display image) of the last mosaic
        self._wcs_state = {}                # path -> True (WCS in the header), False, or an error text
        self._preview_gen = 0
        self._frame_info = None             # assembly.panels data of the running / last mosaic
        self._map_data = None               # what the map shows: footprints() result or frame info

        # panels
        self.files = QtWidgets.QListWidget()
        self.files.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.files.setMinimumHeight(90)
        self.add_dir_btn = QtWidgets.QPushButton("Folder...")
        self.add_dir_btn.setToolTip("add the FITS files of a folder (stacking weight maps are left out)")
        self.add_dir_btn.clicked.connect(self._add_folder)
        self.add_files_btn = QtWidgets.QPushButton("Files...")
        self.add_files_btn.clicked.connect(self._add_files)
        self.remove_btn = QtWidgets.QPushButton("Remove")
        self.remove_btn.clicked.connect(self._remove_selected)
        self.clear_btn = QtWidgets.QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear)
        self.count_label = QtWidgets.QLabel("")

        # footprint map: standard coordinates about the mosaic centre, east to the left
        self.map = pg.PlotWidget()
        self.map.setMinimumHeight(180)
        self.map.setAspectLocked(True)
        self.map.invertX(True)
        self.map.setMenuEnabled(False)
        self.map.setLabel("bottom", "east (deg)")
        self.map.setLabel("left", "north (deg)")
        self._map_items = []

        # options
        self.auto_centre = QtWidgets.QCheckBox("centre of the panels")
        self.auto_centre.setChecked(True)
        self.ra = QtWidgets.QLineEdit()
        self.ra.setPlaceholderText("RA (h): 5 35 17")
        self.dec = QtWidgets.QLineEdit()
        self.dec.setPlaceholderText("Dec (°): -5 23 28")
        self.auto_centre.toggled.connect(self._centre_toggled)
        self.scale = QtWidgets.QDoubleSpinBox()
        self.scale.setRange(0.0, 60.0)
        self.scale.setDecimals(3)
        self.scale.setSingleStep(0.1)
        self.scale.setSuffix(' "/px')
        self.scale.setSpecialValueText("median of the panels")
        self.rotation = QtWidgets.QDoubleSpinBox()
        self.rotation.setRange(-1.0, 360.0)
        self.rotation.setDecimals(2)
        self.rotation.setSuffix("°")
        self.rotation.setValue(-1.0)
        self.rotation.setSpecialValueText("mean of the panels")
        self.rotation.setToolTip("position angle of the image +y axis, east of north (as plate solutions report it)")
        self.north_up = QtWidgets.QCheckBox("North up")
        self.north_up.setToolTip("rotation 0: north towards +y, east towards -x (north up, east left in FITS viewers)")
        self.north_up.toggled.connect(lambda on: self.rotation.setEnabled(not on))
        self.background = QtWidgets.QComboBox()
        self.background.addItems(BACKGROUND_MODES)
        self.background.setToolTip("additive: match the backgrounds in the overlaps; +scale: also the star fluxes")
        self.blend = QtWidgets.QComboBox()
        self.blend.addItems(BLENDS)
        self.blend.setToolTip("feather: weights ramp up from each panel's data edge; average: flat weights; "
                              "none: no blending (the panel farthest from its edge wins; seams show)")
        self.feather = QtWidgets.QSpinBox()
        self.feather.setRange(1, 5000)
        self.feather.setValue(int(AssemblyOptions.feather_px))
        self.feather.setSuffix(" px")
        self.blend.currentTextChanged.connect(lambda b: self.feather.setEnabled(b != "average"))
        self.interpolation = QtWidgets.QComboBox()
        self.interpolation.addItems(list(INTERPOLATIONS))
        self.output = QtWidgets.QLineEdit()
        self.output.setPlaceholderText("automatic: <storage root>/mosaics/...")
        out_btn = QtWidgets.QPushButton("...")
        out_btn.clicked.connect(self._choose_output)

        self.run_btn = QtWidgets.QPushButton("Assemble")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.run)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.runner.cancel)
        self.show_btn = QtWidgets.QPushButton("Show result")
        self.show_btn.clicked.connect(self.show_result)
        self.export_btn = QtWidgets.QPushButton("Export preview...")
        self.export_btn.setToolTip("16-bit stretched PNG or TIFF of the saved mosaic")
        self.export_btn.clicked.connect(self._export_dialog)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)

        # layout
        lay = QtWidgets.QVBoxLayout(self)
        fbox = QtWidgets.QGroupBox("Panels")
        fl = QtWidgets.QVBoxLayout(fbox)
        fl.addWidget(self.files, 1)
        row = QtWidgets.QHBoxLayout()
        for b in (self.add_dir_btn, self.add_files_btn, self.remove_btn, self.clear_btn):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(self.count_label)
        fl.addLayout(row)
        fl.addWidget(self.map, 2)
        lay.addWidget(fbox, 1)

        obox = QtWidgets.QGroupBox("Output")
        form = QtWidgets.QFormLayout(obox)
        crow = QtWidgets.QHBoxLayout()
        crow.addWidget(self.auto_centre)
        crow.addWidget(self.ra, 1)
        crow.addWidget(self.dec, 1)
        form.addRow("Centre", crow)
        form.addRow("Scale", self.scale)
        rrow = QtWidgets.QHBoxLayout()
        rrow.addWidget(self.rotation, 1)
        rrow.addWidget(self.north_up)
        form.addRow("Rotation", rrow)
        form.addRow("Background", self.background)
        brow = QtWidgets.QHBoxLayout()
        brow.addWidget(self.blend, 1)
        brow.addWidget(QtWidgets.QLabel("feather"))
        brow.addWidget(self.feather)
        form.addRow("Blending", brow)
        form.addRow("Interpolation", self.interpolation)
        orow = QtWidgets.QHBoxLayout()
        orow.addWidget(self.output, 1)
        orow.addWidget(out_btn)
        form.addRow("Save as", orow)
        lay.addWidget(obox)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.run_btn)
        row.addWidget(self.progress, 1)
        row.addWidget(self.cancel_btn)
        lay.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addStretch()
        row.addWidget(self.show_btn)
        row.addWidget(self.export_btn)
        lay.addLayout(row)
        lay.addWidget(self.info)
        self.setMinimumWidth(460)

        ctx.bridge.event.connect(self.on_event)
        self._centre_toggled(True)
        self._set_running(False)
        self.show_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self.apply_theme()
        self._update()

    # --- panels ------------------------------------------------------------------------------------
    def paths(self):
        return [self.files.item(i).data(QtCore.Qt.ItemDataRole.UserRole) for i in range(self.files.count())]

    def add_paths(self, paths):
        have = set(self.paths())
        for p in (str(p) for p in paths):
            if p in have or is_weight_map(p):
                continue
            have.add(p)
            it = QtWidgets.QListWidgetItem(Path(p).name)
            it.setData(QtCore.Qt.ItemDataRole.UserRole, p)
            it.setToolTip(p)
            self.files.addItem(it)
        self._update()

    def clear(self):
        self.files.clear()
        self._update()

    def _remove_selected(self):
        for it in self.files.selectedItems():
            self.files.takeItem(self.files.row(it))
        self._update()

    def _start_dir(self):
        return self.ctx.profile.storage_root

    def _add_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with panel images", self._start_dir())
        if d:
            self.add_paths(sorted(str(p) for g in FITS_GLOBS for p in Path(d).glob(g)))

    def _add_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Panel images", self._start_dir(),
                                                          "FITS (*.fits *.fit *.fts)")
        self.add_paths(sorted(paths))

    def _update(self):
        """Re-read the panels' headers (worker thread) and redraw their footprints."""
        paths = self.paths()
        self._preview_gen += 1
        gen = self._preview_gen
        self._frame_info = None
        self.run_btn.setEnabled(bool(paths) and not self.runner.busy)
        if not paths:
            self.count_label.setText("")
            self._show_map(None)
            return
        self.count_label.setText(f"{len(paths)} panels")
        run_async(footprints, paths, on_done=lambda r: self._footprints_done(gen, r),
                  on_error=lambda e: self._footprints_done(gen, None, e))

    def _footprints_done(self, gen, result, error=None):
        if gen != self._preview_gen:
            return                          # the list changed meanwhile
        if result is None:
            self.count_label.setText(f"cannot read the headers: {error}")
            return
        self._wcs_state = {}
        for item in result["panels"]:
            self._wcs_state[item["path"]] = item["error"] or item["has_wcs"]
        for i in range(self.files.count()):
            it = self.files.item(i)
            p = it.data(QtCore.Qt.ItemDataRole.UserRole)
            st = self._wcs_state.get(p)
            status = "WCS" if st is True else "no WCS: will be plate-solved" if st is False else st
            it.setText(f"{i + 1}  {Path(p).name}  ({status})")
        n = len(result["panels"])
        missing = sum(1 for it in result["panels"] if not it["has_wcs"])
        self.count_label.setText(f"{n} panels" + (f", {missing} to plate-solve" if missing else ""))
        self._show_map(result)

    # --- footprint map ------------------------------------------------------------------------------
    def apply_theme(self):
        c = self.ctx.colors
        self.map.setBackground(c["base"])
        for ax in ("bottom", "left"):
            axis = self.map.getAxis(ax)
            axis.setPen(pg.mkPen(c["dim"]))
            axis.setTextPen(pg.mkPen(c["dim"]))
        self._show_map(self._map_data)

    def _show_map(self, data):
        """Draw panel outlines (footprints() result or assembly.panels data) and the output frame."""
        self._map_data = data
        for it in self._map_items:
            self.map.removeItem(it)
        self._map_items = []
        if not data:
            return
        c = self.ctx.colors
        index = {p: i for i, p in enumerate(self.paths())}
        if data.get("outline"):
            o = data["outline"]
            line = pg.PlotDataItem(o["xi"] + o["xi"][:1], o["eta"] + o["eta"][:1],
                                   pen=pg.mkPen(c["dim"], width=1, style=QtCore.Qt.PenStyle.DashLine))
            self._map_items.append(line)
        for item in data["panels"]:
            if item.get("xi") is None:
                continue
            xi, eta = item["xi"], item["eta"]
            solved = item.get("wcs_source") == "solved"
            pen = pg.mkPen(c["warn"] if solved else c["accent"], width=1.5)
            self._map_items.append(pg.PlotDataItem(xi + xi[:1], eta + eta[:1], pen=pen))
            label = pg.TextItem(str(index.get(item["path"], -1) + 1), color=c["text"], anchor=(0.5, 0.5))
            label.setPos(float(np.mean(xi)), float(np.mean(eta)))
            self._map_items.append(label)
        for it in self._map_items:
            self.map.addItem(it)
        self.map.autoRange()

    def map_outlines(self):
        """Panel outlines on the map (for tests): number of drawn panel polygons."""
        return sum(1 for it in self._map_items if isinstance(it, pg.PlotDataItem)) - \
            (1 if self._map_data and self._map_data.get("outline") else 0)

    # --- options and running --------------------------------------------------------------------------
    def _centre_toggled(self, auto):
        self.ra.setEnabled(not auto)
        self.dec.setEnabled(not auto)

    def _choose_output(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the mosaic as", self.output.text() or
                                                     str(Path(self.ctx.profile.storage_root) / "mosaics"),
                                                     "FITS (*.fits)")
        if p:
            self.output.setText(p if p.lower().endswith((".fits", ".fit", ".fts")) else p + ".fits")

    def options(self):
        """AssemblyOptions from the widgets (ValueError for an unreadable centre)."""
        centre = None
        if not self.auto_centre.isChecked():
            centre = (parse_sexagesimal(self.ra.text()) * 15.0, parse_sexagesimal(self.dec.text()))
        return AssemblyOptions(centre=centre, scale_arcsec=self.scale.value() or None,
                               rotation_deg=None if self.rotation.value() < 0 else self.rotation.value(),
                               north_up=self.north_up.isChecked(), background=self.background.currentText(),
                               blend=self.blend.currentText(), feather_px=float(self.feather.value()),
                               interpolation=self.interpolation.currentText(), workers=self.workers)

    def output_path(self, paths):
        if self.output.text().strip():
            return Path(self.output.text().strip()).expanduser()
        from ...core.fitsio import read_fits_header
        try:
            target = read_fits_header(paths[0])[0].get("OBJECT") or ""
        except (OSError, ValueError):
            target = ""
        return default_output(self.ctx.profile.storage_root, str(target), len(paths))

    def run(self):
        paths = self.paths()
        if not paths:
            return False
        try:
            opt = self.options()
            out = self.runner.start(paths, self.output_path(paths), opt)
        except ValueError as e:              # AssemblyError included
            self.ctx.error(f"cannot assemble: {e}")
            return False
        except (RuntimeError, OSError) as e:
            self.ctx.error(f"cannot assemble: {e}")
            return False
        self.info.setText(f"assembling into {out}")
        return True

    def _set_running(self, on):
        for w in (self.run_btn, self.files, self.add_dir_btn, self.add_files_btn, self.remove_btn, self.clear_btn):
            w.setEnabled(not on)
        self.cancel_btn.setEnabled(on)
        if not on:
            self.progress.setValue(0)
            self.run_btn.setEnabled(bool(self.paths()))

    def show_result(self):
        if self.result is None or self.ctx.window is None:
            return
        rec, image = self.result
        viewer = self.ctx.window.viewer
        viewer.show_frame(image)
        from ...core.solver import solution_from_header
        hdr = binned_wcs_header(rec["output"]["wcs"], rec["output"]["display_binning"])
        try:
            viewer.set_solution(solution_from_header(hdr, image.shape))
        except Exception:   # noqa: BLE001 - the overlay is optional
            viewer.clear_solution()

    def _export_dialog(self):
        if self.result is None:
            return
        src = Path(self.result[0]["path"])
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export a stretched preview", str(src.with_suffix(".png")),
                                                     "PNG (*.png);;TIFF (*.tif *.tiff)")
        if p:
            self.export(p)

    def export(self, out):
        """Write a 16-bit stretched preview of the last mosaic (worker thread)."""
        if self.result is None:
            return False
        if not str(out).lower().endswith((".png", ".tif", ".tiff")):
            out = str(out) + ".png"
        self.export_btn.setEnabled(False)

        def done(path):
            self.export_btn.setEnabled(True)
            self.info.setText(f"preview written: {path}")
            self.ctx.bus.log(f"mosaic preview written: {path}")

        def failed(e):
            self.export_btn.setEnabled(True)
            self.ctx.error(f"cannot export the preview: {e}")
        run_async(export_preview, self.result[0]["path"], out, on_done=done, on_error=failed)
        return True

    # --- events --------------------------------------------------------------------------------------------
    def on_event(self, topic, data):
        if topic == "assembly.state":
            self._set_running(data["state"] == "running")
            self.info.setText(data["message"])
            if data["state"] == "done":
                self.result = (data["record"], data["image"])
                self.show_btn.setEnabled(True)
                self.export_btn.setEnabled(True)
                rec = data["record"]
                solved = [Path(p["path"]).name for p in rec["panels"] if p["wcs_source"] == "solved"]
                extra = [f"weights in {Path(rec['weights_file']).name}"]
                if solved:
                    extra.append(f"plate-solved: {', '.join(solved)}")
                extra += rec["notes"]
                self.info.setText(f"{data['message']}\n" + "; ".join(extra))
                self.show_result()
        elif topic == "assembly.progress":
            self.progress.setValue(int(data["fraction"] * 1000))
            self.info.setText(data["message"])
        elif topic == "assembly.panels":
            self._frame_info = data
            self._show_map(data)
