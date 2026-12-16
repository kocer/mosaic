"""Mosaic panel: plan a mosaic on a sky map and shoot it (core.mosaicplan, core.mosaicrun).

The map is a gnomonic chart around the plan centre in degrees (east to the left, north up):
catalogue objects as ellipses, optionally the index stars around (query-starkd, cached by the
shared StarCatalogue), the panels (numbered in shooting order, coloured by state; done panels
where they were really taken), the mount position and the last solved field."""
from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets

from ...core import catalog
from ...core.mosaicplan import (CORNERS, MosaicPlan, estimate, footprint, panel_size, tan_deproject_many,
                                tan_project, tan_project_many, template_roi_bin, visibility)
from ...core.mosaicrun import Progress, progress_path
from ...core.storage import safe_name
from ..bridge import run_async
from .mount import parse_sexagesimal

COLS = ["#", "Panel", "State", "Frames", "Centring"]
STATE_COLOR = {"planned": "dim", "current": "accent", "done": "ok", "failed": "error", "skipped": "border"}
START_LABELS = {"meridian": "corner nearest the meridian", "top-left": "top-left corner",
                "top-right": "top-right corner", "bottom-left": "bottom-left corner",
                "bottom-right": "bottom-right corner"}
MAX_STAR_RADIUS_DEG = 6.0


@functools.lru_cache(maxsize=1)
def _catalogue_arrays():
    objs = catalog.load()
    return objs, np.array([o.ra for o in objs]), np.array([o.dec for o in objs])


def _catalog_names():
    names = []
    for o in catalog.load():
        if o.messier:
            names.append(o.messier)
        if o.common:
            names.extend(n.strip() for n in o.common.split(",") if n.strip())
    return sorted(set(names), key=str.lower)


class SkyMap(pg.PlotWidget):
    """Gnomonic chart (deg) around (ra0, dec0); x is xi (east positive, drawn to the left)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ra0, self.dec0 = 0.0, 0.0
        pi = self.getPlotItem()
        pi.invertX(True)
        pi.setAspectLocked(True)
        pi.showGrid(x=True, y=True, alpha=0.15)
        pi.setLabel("bottom", "deg (east left)")
        pi.setLabel("left", "deg (north up)")
        pi.setMenuEnabled(False)
        self.stars = pg.ScatterPlotItem(pxMode=True)
        self.objects = pg.PlotDataItem(connect="finite")
        self.object_marks = pg.ScatterPlotItem(symbol="x", size=6, pxMode=True)
        self.solved = pg.PlotDataItem()
        self.mount = pg.ScatterPlotItem(symbol="o", size=14, pxMode=True)
        for it in (self.stars, self.objects, self.object_marks, self.solved, self.mount):
            self.addItem(it)
        self.mount.setZValue(30)
        self.solved.setZValue(25)
        self._labels = []
        self._panel_items = []
        self.colors = {}

    # --- projection -------------------------------------------------------------------------------
    def set_centre(self, ra, dec):
        self.ra0, self.dec0 = ra, dec

    def xy(self, ra, dec):
        try:
            return tan_project(self.ra0, self.dec0, ra, dec)
        except ValueError:
            return None

    def _polygon(self, corners):
        pts = [self.xy(r, d) for r, d in corners]
        if any(p is None for p in pts):
            return None
        return QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in pts])

    # --- layers -----------------------------------------------------------------------------------
    def set_objects(self, objs):
        """Catalogue objects: ellipses (maj/min/pa) where the catalogue has a size, else crosses."""
        for t in self._labels:
            self.removeItem(t)
        self._labels = []
        xs, ys, mx, my = [], [], [], []
        t = np.linspace(0, 2 * np.pi, 49)
        for o in objs:
            if o.maj:
                a, b = o.maj / 120.0, (o.min or o.maj) / 120.0
                pa = math.radians(o.pa or 0.0)
                fx, fy = b * np.sin(t), a * np.cos(t)          # y along the major axis (PA)
                xi = -fx * math.cos(pa) + fy * math.sin(pa)
                eta = fx * math.sin(pa) + fy * math.cos(pa)
                ra, dec = tan_deproject_many(o.ra, o.dec, xi, eta)
                x, y, ok = tan_project_many(self.ra0, self.dec0, ra, dec)
                if not ok.all():
                    continue
                xs.extend(list(x) + [np.nan])
                ys.extend(list(y) + [np.nan])
            else:
                p = self.xy(o.ra, o.dec)
                if p is None:
                    continue
                mx.append(p[0])
                my.append(p[1])
        self.objects.setData(np.array(xs, float), np.array(ys, float))
        self.object_marks.setData(mx, my)
        named = sorted((o for o in objs if o.messier or (o.maj or 0) >= 5), key=lambda o: -(o.maj or 0))[:40]
        for o in named:
            p = self.xy(o.ra, o.dec)
            if p is None:
                continue
            ti = pg.TextItem(o.messier or catalog._pretty(o.name), anchor=(0.5, 1.0))
            ti.setPos(p[0], p[1] + (o.maj or 0) / 120.0)
            ti.setColor(self.colors.get("dim", "#8b919c"))
            ti.setZValue(5)
            self.addItem(ti)
            self._labels.append(ti)

    def set_stars(self, ra, dec, tier):
        if ra is None or len(ra) == 0:
            self.stars.setData([], [])
            return
        tier = np.asarray(tier, int)
        bright = tier >= 1                 # the faintest index level only clutters a chart this size
        x, y, ok = tan_project_many(self.ra0, self.dec0, np.asarray(ra)[bright], np.asarray(dec)[bright])
        sizes = np.array([1.5, 2.5, 4.5])[tier[bright][ok]]
        self.stars.setData(x[ok], y[ok], size=sizes)

    def set_panels(self, items):
        """items: (corners, label, state) per panel."""
        for it in self._panel_items:
            self.removeItem(it)
        self._panel_items = []
        c = self.colors
        crowded = len(items) > 16          # small panels: route number only, small font
        font = QtGui.QFont()
        font.setPointSizeF(7.0 if crowded else 9.0)
        for corners, label, state in items:
            if crowded:
                label = label.split("\n")[0]
            poly = self._polygon(corners)
            if poly is None:
                continue
            col = QtGui.QColor(c.get(STATE_COLOR.get(state, "dim"), "#8b919c"))
            item = QtWidgets.QGraphicsPolygonItem(poly)
            pen = pg.mkPen(col, width=2 if state == "current" else 1)
            item.setPen(pen)
            fill = QtGui.QColor(col)
            fill.setAlpha(70 if state == "current" else 35)
            item.setBrush(QtGui.QBrush(fill))
            item.setZValue(10)
            self.addItem(item)
            ctr = poly.boundingRect().center()
            ti = pg.TextItem(label, anchor=(0.5, 0.5), color=c.get("text", "#d7dae0") if state == "planned" else col)
            ti.setFont(font)
            ti.setPos(ctr.x(), ctr.y())
            ti.setZValue(11)
            self.addItem(ti)
            self._panel_items += [item, ti]

    def set_mount(self, ra, dec):
        p = self.xy(ra, dec) if ra is not None else None
        self.mount.setData([p[0]] if p else [], [p[1]] if p else [])

    def set_solved(self, corners):
        pts = [self.xy(r, d) for r, d in corners] if corners else []
        if not pts or any(p is None for p in pts):
            self.solved.setData([], [])
            return
        pts.append(pts[0])
        self.solved.setData([p[0] for p in pts], [p[1] for p in pts])

    def apply_colors(self, c):
        self.colors = c
        self.setBackground(c["base"])
        pi = self.getPlotItem()
        for ax in ("left", "bottom"):
            a = pi.getAxis(ax)
            a.setPen(pg.mkPen(c["border"]))
            a.setTextPen(pg.mkPen(c["dim"]))
        star = QtGui.QColor(c["dim"])
        star.setAlpha(170)
        self.stars.setBrush(pg.mkBrush(star))
        self.stars.setPen(None)
        self.objects.setPen(pg.mkPen(c["warn"], width=1))
        self.object_marks.setPen(pg.mkPen(c["warn"]))
        self.solved.setPen(pg.mkPen(c["accent"], width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.mount.setPen(pg.mkPen(c["warn"], width=2.5))
        self.mount.setBrush(None)
        for t in self._labels:
            t.setColor(c["dim"])


class MosaicPanel(QtWidgets.QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.runner = ctx.mosaic_runner
        self.plan = MosaicPlan()
        self.plan_path: Path | None = None
        self.progress: Progress | None = None
        # the panel field (w, h, source) taken from a plate solution, frozen once the plan is saved
        # or run: later solves (the run's own centrings, tomorrow's first solve, a solved stack)
        # must not move the panels of a plan that has progress
        self._solution_field = None
        self.object = None                      # catalog.DSO the plan is for
        self.current = None                     # (panel id, transient state) while running
        self.confirm = self._ask                # tests replace it
        self._star_data = None
        self._star_key = None
        self._map_key = None
        self._updating = False

        self.map = SkyMap()
        self.map.setMinimumHeight(260)

        # --- plan controls ---
        self.name = QtWidgets.QLineEdit("mosaic")
        self.find = QtWidgets.QLineEdit()
        self.find.setPlaceholderText("object: M31, NGC 7000, Orion ...")
        comp = QtWidgets.QCompleter(_catalog_names(), self)
        comp.setCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseInsensitive)
        comp.setFilterMode(QtCore.Qt.MatchFlag.MatchContains)
        comp.activated.connect(lambda _: self.find_object())
        self.find.setCompleter(comp)
        self.find.returnPressed.connect(self.find_object)
        find_btn = QtWidgets.QPushButton("Find")
        find_btn.clicked.connect(self.find_object)
        self.find_info = QtWidgets.QLabel("")
        self.find_info.setWordWrap(True)
        self.ra_in = QtWidgets.QLineEdit()
        self.ra_in.setPlaceholderText("RA  05 35 17  or  83.82 (deg), J2000")
        self.dec_in = QtWidgets.QLineEdit()
        self.dec_in.setPlaceholderText("Dec  -05 23 28")
        for w in (self.ra_in, self.dec_in):
            w.editingFinished.connect(self.changed)
        mount_btn = QtWidgets.QPushButton("Mount position")
        mount_btn.setToolTip("centre the plan where the mount points")
        mount_btn.clicked.connect(self.use_mount_position)
        self.rows = QtWidgets.QSpinBox()
        self.cols = QtWidgets.QSpinBox()
        for w in (self.rows, self.cols):
            w.setRange(1, 30)
            w.setValue(2)
        self.overlap = QtWidgets.QSpinBox()
        self.overlap.setRange(0, 80)
        self.overlap.setSuffix(" %")
        self.overlap.setValue(15)
        self.camera_rot = QtWidgets.QDoubleSpinBox()
        self.camera_rot.setRange(0, 360)
        self.camera_rot.setDecimals(1)
        self.camera_rot.setSuffix("°")
        self.camera_rot.setWrapping(True)
        self.camera_rot.setToolTip("position angle of the image +y axis, east of north (from a plate solution)")
        self.use_solution_btn = QtWidgets.QPushButton("Use last solution")
        self.use_solution_btn.setToolTip("camera rotation (and, with 'last plate solution', the panel field) "
                                         "from the newest plate solution of a camera frame")
        self.use_solution_btn.clicked.connect(self.use_last_solution)
        self.mosaic_rot_on = QtWidgets.QCheckBox("Mosaic rotation")
        self.mosaic_rot_on.setToolTip("lay the grid out at its own angle (rotate the camera to match)")
        self.mosaic_rot = QtWidgets.QDoubleSpinBox()
        self.mosaic_rot.setRange(0, 360)
        self.mosaic_rot.setDecimals(1)
        self.mosaic_rot.setSuffix("°")
        self.mosaic_rot.setWrapping(True)
        self.mosaic_rot.setEnabled(False)
        self.mosaic_rot_on.toggled.connect(self.mosaic_rot.setEnabled)
        self.fov_source = QtWidgets.QComboBox()
        self.fov_source.addItems(["profile + sequence ROI/bin", "last plate solution"])
        self.fov_info = QtWidgets.QLabel("")
        self.fov_info.setWordWrap(True)
        self.margin = QtWidgets.QSpinBox()
        self.margin.setRange(0, 100)
        self.margin.setSuffix(" %")
        self.margin.setValue(10)
        self.margin.setToolTip("extra room around the object")
        self.fit_btn = QtWidgets.QPushButton("Fit to object")
        self.fit_btn.setToolTip("rows and columns that cover the object's catalogue ellipse")
        self.fit_btn.clicked.connect(self.fit_to_object)
        self.start = QtWidgets.QComboBox()
        for k in ("meridian",) + CORNERS:
            self.start.addItem(START_LABELS[k], k)
        self.start.setToolTip("serpentine from this panel (meridian: the corner panel with the smallest hour angle now)")
        self.stars_on = QtWidgets.QCheckBox("Stars")
        self.stars_on.setToolTip("index stars around the plan (query-starkd; slow the first time, then cached)")
        self.stars_on.toggled.connect(lambda _: self._refresh_stars())
        for w in (self.rows, self.cols, self.overlap):
            w.valueChanged.connect(self.changed)
        for w in (self.camera_rot, self.mosaic_rot):
            w.valueChanged.connect(self.changed)
        self.mosaic_rot_on.toggled.connect(self.changed)
        self.fov_source.currentIndexChanged.connect(self.changed)
        self.start.currentIndexChanged.connect(self.changed)
        self.name.editingFinished.connect(self.changed)
        save_btn = QtWidgets.QPushButton("Save...")
        save_btn.clicked.connect(self.save_dialog)
        load_btn = QtWidgets.QPushButton("Load...")
        load_btn.clicked.connect(self.load_dialog)

        # --- checks ---
        self.estimate_btn = QtWidgets.QPushButton("Estimate")
        self.estimate_btn.setToolTip("time for the remaining panels with the Sequence panel's LIGHT steps")
        self.estimate_btn.clicked.connect(self.update_estimate)
        self.estimate_info = QtWidgets.QLabel("")
        self.estimate_info.setWordWrap(True)
        self.min_alt = QtWidgets.QSpinBox()
        self.min_alt.setRange(0, 80)
        self.min_alt.setValue(30)
        self.min_alt.setSuffix("°")
        self.min_alt.setToolTip("warn below this altitude")
        self.visibility_btn = QtWidgets.QPushButton("Visibility")
        self.visibility_btn.clicked.connect(self.check_visibility)
        self.visibility_info = QtWidgets.QLabel("")
        self.visibility_info.setWordWrap(True)
        self.warn_info = QtWidgets.QLabel("")
        self.warn_info.setObjectName("warn")
        self.warn_info.setWordWrap(True)

        # --- run ---
        self.tolerance = QtWidgets.QDoubleSpinBox()
        self.tolerance.setRange(1, 3600)
        self.tolerance.setDecimals(0)
        self.tolerance.setSuffix(" \"")
        self.tolerance.setValue(self.runner.tolerance_arcsec)
        self.solve_exposure = QtWidgets.QDoubleSpinBox()
        self.solve_exposure.setRange(0.001, 60)
        self.solve_exposure.setDecimals(3)
        self.solve_exposure.setSuffix(" s")
        self.solve_exposure.setValue(self.runner.solve_exposure_s)
        self.run_btn = QtWidgets.QPushButton("Run")
        self.run_btn.setObjectName("primary")
        self.run_btn.setToolTip("centre on every remaining panel and run the Sequence panel's LIGHT steps there")
        self.run_btn.clicked.connect(self.run)
        self.pause_btn = QtWidgets.QPushButton("Pause")
        self.pause_btn.clicked.connect(self.pause_resume)
        self.abort_btn = QtWidgets.QPushButton("Abort")
        self.abort_btn.clicked.connect(lambda: run_async(self.runner.abort))
        self.skip_btn = QtWidgets.QPushButton("Skip")
        self.skip_btn.setToolTip("skip the selected panel (the current one while running)")
        self.skip_btn.clicked.connect(self.skip)
        self.redo_btn = QtWidgets.QPushButton("Redo")
        self.redo_btn.setToolTip("shoot the selected panel again")
        self.redo_btn.clicked.connect(self.redo)
        self.retry_btn = QtWidgets.QPushButton("Retry failed")
        self.retry_btn.setToolTip("put the failed panels back in the queue; the frames they have are kept")
        self.retry_btn.clicked.connect(self.retry_failed)
        self.reset_btn = QtWidgets.QPushButton("Reset progress")
        self.reset_btn.clicked.connect(self.reset_progress)
        self.progress_bar = QtWidgets.QProgressBar()
        self.run_info = QtWidgets.QLabel("idle")
        self.run_info.setWordWrap(True)
        self.table = QtWidgets.QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(120)

        # --- layout ---
        plan_box = QtWidgets.QGroupBox("Plan")
        g = QtWidgets.QGridLayout(plan_box)
        g.addWidget(QtWidgets.QLabel("Name"), 0, 0)
        g.addWidget(self.name, 0, 1, 1, 3)
        g.addWidget(QtWidgets.QLabel("Target"), 1, 0)
        g.addWidget(self.find, 1, 1, 1, 2)
        g.addWidget(find_btn, 1, 3)
        g.addWidget(self.find_info, 2, 0, 1, 4)
        g.addWidget(QtWidgets.QLabel("Centre"), 3, 0)
        g.addWidget(self.ra_in, 3, 1)
        g.addWidget(self.dec_in, 3, 2)
        g.addWidget(mount_btn, 3, 3)
        g.addWidget(QtWidgets.QLabel("Rows x cols"), 4, 0)
        g.addWidget(self.rows, 4, 1)
        g.addWidget(self.cols, 4, 2)
        g.addWidget(self.fit_btn, 4, 3)
        g.addWidget(QtWidgets.QLabel("Overlap"), 5, 0)
        g.addWidget(self.overlap, 5, 1)
        g.addWidget(QtWidgets.QLabel("Margin"), 5, 2)
        g.addWidget(self.margin, 5, 3)
        g.addWidget(QtWidgets.QLabel("Camera rot."), 6, 0)
        g.addWidget(self.camera_rot, 6, 1)
        g.addWidget(self.use_solution_btn, 6, 2, 1, 2)
        g.addWidget(self.mosaic_rot_on, 7, 0, 1, 2)
        g.addWidget(self.mosaic_rot, 7, 2)
        g.addWidget(self.stars_on, 7, 3)
        g.addWidget(QtWidgets.QLabel("Panel field"), 8, 0)
        g.addWidget(self.fov_source, 8, 1, 1, 3)
        g.addWidget(self.fov_info, 9, 0, 1, 4)
        g.addWidget(QtWidgets.QLabel("Start"), 10, 0)
        g.addWidget(self.start, 10, 1, 1, 3)
        row = QtWidgets.QHBoxLayout()
        row.addStretch()
        row.addWidget(load_btn)
        row.addWidget(save_btn)
        g.addLayout(row, 11, 0, 1, 4)

        check_box = QtWidgets.QGroupBox("Check")
        c = QtWidgets.QGridLayout(check_box)
        c.addWidget(self.estimate_btn, 0, 0)
        c.addWidget(self.estimate_info, 0, 1, 1, 3)
        c.addWidget(self.visibility_btn, 1, 0)
        c.addWidget(QtWidgets.QLabel("min. altitude"), 1, 1)
        c.addWidget(self.min_alt, 1, 2)
        c.addWidget(self.visibility_info, 2, 0, 1, 4)
        c.addWidget(self.warn_info, 3, 0, 1, 4)

        run_box = QtWidgets.QGroupBox("Run")
        r = QtWidgets.QGridLayout(run_box)
        r.addWidget(QtWidgets.QLabel("Tolerance"), 0, 0)
        r.addWidget(self.tolerance, 0, 1)
        r.addWidget(QtWidgets.QLabel("Solve exp."), 0, 2)
        r.addWidget(self.solve_exposure, 0, 3)
        buttons = QtWidgets.QHBoxLayout()
        for b in (self.run_btn, self.pause_btn, self.abort_btn, self.skip_btn, self.redo_btn, self.retry_btn,
                  self.reset_btn):
            buttons.addWidget(b)
        r.addLayout(buttons, 1, 0, 1, 4)
        r.addWidget(self.progress_bar, 2, 0, 1, 4)
        r.addWidget(self.run_info, 3, 0, 1, 4)
        r.addWidget(self.table, 4, 0, 1, 4)

        controls = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(controls)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.addWidget(plan_box)
        cl.addWidget(check_box)
        cl.addWidget(run_box)
        cl.addStretch()
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(controls)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(self.map)
        split.addWidget(scroll)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(split)
        self.setMinimumWidth(480)

        self.apply_theme()
        ctx.bridge.event.connect(self.on_event)
        if ctx.pointing.last_camera is not None:
            self.camera_rot.setValue(ctx.pointing.last_camera.solution.rotation_deg % 360)
        self._set_running(False)
        self.changed()

    # --- plan from the controls -------------------------------------------------------------------
    def _centre(self):
        if not self.ra_in.text().strip() or not self.dec_in.text().strip():
            raise ValueError("find an object or enter the centre")
        ra = parse_sexagesimal(self.ra_in.text())
        dec = parse_sexagesimal(self.dec_in.text())
        if any(ch in self.ra_in.text().strip() for ch in ": hms"):
            ra *= 15.0                  # sexagesimal RA is in hours; a plain number is degrees
        if not 0 <= ra < 360 or not -90 <= dec <= 90:
            raise ValueError("centre out of range")
        return ra, dec

    def template(self):
        """The Sequence panel's sequence (its LIGHT steps are shot at every panel), or None."""
        sp = getattr(self.ctx.window, "sequence_panel", None)
        if sp is None:
            return None
        seq = sp.sequence()
        return seq if any(s.enabled and s.frame_type == "LIGHT" for s in seq.steps) else None

    def _panel_field(self, template):
        if self.fov_source.currentIndex() == 1:
            if self._solution_field is not None:
                w, h, src = self._solution_field
                return w, h, src
            last = self.ctx.pointing.last_camera     # not a solved file or stack: another field
            if last is None:
                raise ValueError("no plate solution yet for the panel field")
            s = last.solution
            return s.width_deg, s.height_deg, f"plate solution ({s.scale_arcsec:.3f}\"/px)"
        roi, b = template_roi_bin(template)
        w, h = panel_size(self.ctx.profile, roi, b)
        what = "full frame" if roi is None else f"ROI {roi[2]}x{roi[3]}"
        return w, h, f"profile {self.ctx.profile.focal_length_mm:.0f} mm, {what}, bin {b}"

    def build_plan(self):
        """A MosaicPlan from the controls (ValueError if something is missing)."""
        ra, dec = self._centre()
        w, h, src = self._panel_field(self.template())
        p = MosaicPlan(name=self.name.text().strip() or "mosaic", ra=ra, dec=dec, rows=self.rows.value(),
                       cols=self.cols.value(), overlap=self.overlap.value() / 100.0, panel_width_deg=w,
                       panel_height_deg=h, camera_rotation_deg=self.camera_rot.value() % 360,
                       mosaic_rotation_deg=self.mosaic_rot.value() % 360 if self.mosaic_rot_on.isChecked() else None,
                       start=self.start.currentData(), object=(self.object.messier or self.object.name) if self.object else "",
                       fov_source=src)
        p.validate()
        p.resolve_order(p.start, self.ctx.profile.site_lat_deg, self.ctx.profile.site_lon_deg)
        return p

    def changed(self, *_):
        if self._updating or self.runner.running:
            return
        try:
            plan = self.build_plan()
        except ValueError as e:
            self.fov_info.setText(str(e))
            self.warn_info.setText("")
            return
        self.plan = plan
        w, h = plan.extent_deg
        self.fov_info.setText(f"panel {plan.panel_width_deg * 60:.1f}' x {plan.panel_height_deg * 60:.1f}' "
                              f"({plan.fov_source}); mosaic {w:.2f}° x {h:.2f}°")
        self.warn_info.setText("\n".join(plan.warnings()))
        self._sync_progress()
        self.redraw()
        self.update_estimate()

    def _sync_progress(self):
        """The stored progress of the plan file, if it still describes this layout."""
        r = self.runner
        if r.plan is not None and r.progress is not None and r.progress.matches(self.plan):
            self.progress = r.progress
            return
        self.progress = None
        if self.plan_path is not None:
            try:
                self.progress = r.load(self.plan, self.plan_path)
            except (ValueError, OSError):
                self.progress = None

    # --- map ------------------------------------------------------------------------------------------
    def redraw(self):
        plan, m = self.plan, self.map
        key = (round(plan.ra, 4), round(plan.dec, 4))
        radius = math.hypot(*plan.extent_deg) / 2 * 1.4 + 0.3
        if key != self._map_key or radius > getattr(self, "_map_radius", 0):
            m.set_centre(plan.ra, plan.dec)
            self._map_key, self._map_radius = key, radius
            m.set_objects(self._objects_near(plan.ra, plan.dec, radius))
            m.set_stars(*(self._star_data or (None, None, None)))
            self._refresh_stars()
            ex, ey = plan.extent_deg
            pad = 0.6 * max(ex, ey) + 0.2      # the plan fills most of the map
            m.getPlotItem().getViewBox().setRange(xRange=(-pad, pad), yRange=(-pad, pad))
        self.redraw_panels()
        pos = self.ctx.mount.position
        m.set_mount(*(pos[:2] if pos else (None, None)))
        self._draw_solved()

    def redraw_panels(self):
        plan = self.plan
        items = []
        order = {p.id: i for i, p in enumerate(plan.ordered_panels(), 1)}
        for p in plan.panels():
            state = self.panel_state(p.id)
            corners = plan.footprint(p)
            pp = self.progress.panels.get(p.id) if self.progress else None
            if state == "done" and pp is not None and pp.solved:
                s = pp.solved
                corners = footprint(s["ra"], s["dec"], s["rotation_deg"], s.get("width_deg", plan.panel_width_deg),
                                    s.get("height_deg", plan.panel_height_deg))
            items.append((corners, f"{order[p.id]}\n{p.id}", state))
        self.map.set_panels(items)
        self._fill_table()

    def panel_state(self, pid):
        if self.current is not None and self.current[0] == pid:
            return "current"
        if self.progress is not None and pid in self.progress.panels:
            return self.progress.panels[pid].state
        return "planned"

    def _objects_near(self, ra, dec, radius):
        objs, ras, decs = _catalogue_arrays()
        d1, d2 = np.radians(decs), math.radians(dec)
        cosd = np.sin(d1) * math.sin(d2) + np.cos(d1) * math.cos(d2) * np.cos(np.radians(ras - ra))
        idx = np.nonzero(cosd > math.cos(math.radians(radius)))[0]
        return [objs[i] for i in idx]

    def _refresh_stars(self):
        if not self.stars_on.isChecked():
            self.map.set_stars(None, None, None)
            return
        plan = self.plan
        radius = min(MAX_STAR_RADIUS_DEG, math.hypot(*plan.extent_deg) / 2 * 1.4 + 0.3)
        key = (round(plan.ra, 3), round(plan.dec, 3), round(radius, 2))
        if key == self._star_key:
            self.map.set_stars(*self._star_data)
            return
        try:
            cat = self.ctx.sky_catalogue()
        except Exception as e:     # noqa: BLE001 - optional layer
            self.ctx.error(f"stars: {e}")
            return
        why = cat.why_unavailable()
        if why:
            self.ctx.error(f"stars: {why}")
            self.stars_on.setChecked(False)
            return
        self._star_key = key

        def done(res):
            if key != self._star_key:
                return              # the plan moved meanwhile
            ra, dec, tier, _ = res
            self._star_data = (ra, dec, tier)
            self.map.set_stars(ra, dec, tier)
        run_async(cat.stars_near, plan.ra, plan.dec, radius, on_done=done,
                  on_error=lambda e: self.ctx.error(f"stars: {e}"))

    def _draw_solved(self):
        last = self.ctx.pointing.last
        if last is None:
            self.map.set_solved(None)
            return
        s = last.solution
        h, w = s.shape
        try:
            corners = [s.pixel_to_sky(x, y) for x, y in ((-0.5, -0.5), (w - 0.5, -0.5), (w - 0.5, h - 0.5),
                                                         (-0.5, h - 0.5))]
        except Exception:      # noqa: BLE001 - a header astropy cannot read: no outline
            corners = None
        self.map.set_solved(corners)

    def _fill_table(self):
        plan = self.plan
        panels = plan.ordered_panels()
        total = self.runner.frames_total() if self.runner.running else self._template_frames()
        self.table.setRowCount(len(panels))
        for i, p in enumerate(panels):
            pp = self.progress.panels.get(p.id) if self.progress else None
            state = self.panel_state(p.id)
            if state == "current" and self.current:
                state = self.current[1]
            res = pp.solved.get("residual_arcsec") if pp and pp.solved else None
            vals = [str(i + 1), p.id, state, f"{pp.frames if pp else 0}/{total}" if total else str(pp.frames if pp else 0),
                    f"{res:.0f}\"" if res is not None else ""]
            for j, v in enumerate(vals):
                item = self.table.item(i, j)
                if item is None:
                    item = QtWidgets.QTableWidgetItem()
                    self.table.setItem(i, j, item)
                item.setText(v)
                if j == 2:
                    key = self.panel_state(p.id)
                    item.setForeground(QtGui.QColor(self.ctx.colors["text" if key == "planned" else STATE_COLOR[key]]))
                    item.setToolTip(pp.message if pp else "")

    def _template_frames(self):
        t = self.template()
        return sum(s.count for s in t.steps if s.enabled and s.frame_type == "LIGHT") if t else 0

    def selected_panel(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.table.item(rows[0].row(), 1)
        return item.text() if item else None

    # --- actions --------------------------------------------------------------------------------------
    def find_object(self):
        o = catalog.lookup(self.find.text())
        if o is None:
            hits = catalog.search(self.find.text(), limit=5)
            self.find_info.setText("not found" + (": did you mean " + ", ".join(h.label for h in hits) if hits else ""))
            return
        self.object = o
        self._updating = True
        self.ra_in.setText(f"{o.ra:.5f}")
        self.dec_in.setText(f"{o.dec:+.5f}")
        if self.name.text().strip() in ("", "mosaic") or self.name.text() == getattr(self, "_auto_name", None):
            self._auto_name = safe_name(o.messier or o.name)
            self.name.setText(self._auto_name)
        self._updating = False
        size = f", {o.maj:g}' x {o.min or o.maj:g}'" + (f" PA {o.pa:g}°" if o.pa is not None else "") if o.maj else ""
        self.find_info.setText(f"{o.label} ({o.type_name}{size})")
        self.changed()

    def use_mount_position(self):
        pos = self.ctx.mount.position
        if pos is None:
            self.ctx.error("mosaic: the mount is not connected")
            return
        self.object = None
        self.ra_in.setText(f"{pos[0]:.5f}")
        self.dec_in.setText(f"{pos[1]:+.5f}")
        self.changed()

    def use_last_solution(self):
        last = self.ctx.pointing.last_camera
        if last is None:
            self.ctx.error("mosaic: no camera frame has been plate-solved yet")
            return
        self.camera_rot.setValue(last.solution.rotation_deg % 360)
        self._solution_field = None             # the user asks for the newest field explicitly
        self.changed()

    def _freeze_field(self, plan):
        """Keep the plan's panel field from now on if it came from a plate solution."""
        self._solution_field = ((plan.panel_width_deg, plan.panel_height_deg, plan.fov_source)
                                if plan.fov_source.startswith("plate solution") else None)

    def fit_to_object(self):
        o = self.object
        if o is None or not o.maj:
            self.ctx.error("mosaic: find a catalogue object with a known size first")
            return
        try:
            plan = self.build_plan()
        except ValueError as e:
            self.ctx.error(f"mosaic: {e}")
            return
        plan.fit_ellipse(o.maj, o.min, o.pa, margin=self.margin.value() / 100.0)
        self._updating = True
        self.rows.setValue(plan.rows)
        self.cols.setValue(plan.cols)
        self._updating = False
        self.changed()

    def update_estimate(self):
        t = self.template()
        if t is None:
            self.estimate_info.setText("add LIGHT steps in the Sequence panel: they are shot at every panel")
            return
        done = self.progress.frames_done() if self.progress else None
        panels = [p for p in self.plan.ordered_panels()
                  if not (self.progress and self.progress.panels[p.id].state in ("done", "skipped"))]
        e = estimate(self.plan, t, panels=panels, frames_done=done, centring_s=30.0)
        self.estimate_info.setText(e.describe())
        self.estimate_info.setToolTip("assumed: 1 s readout per frame, 2°/s slews + 5 s settling, 30 s centring per panel")

    def check_visibility(self):
        p = self.ctx.profile
        if p.site_lat_deg is None or p.site_lon_deg is None:
            self.visibility_info.setText("set the site in Tools > Equipment and site")
            return
        self.visibility_btn.setEnabled(False)
        self.visibility_info.setText("computing...")

        def done(v):
            self.visibility_btn.setEnabled(True)
            self.visibility_info.setText("\n".join([v.describe()] + v.warnings))
            self.visibility_info.setObjectName("warn" if v.warnings else "")
            self.visibility_info.style().unpolish(self.visibility_info)
            self.visibility_info.style().polish(self.visibility_info)

        def failed(e):
            self.visibility_btn.setEnabled(True)
            self.visibility_info.setText(f"visibility: {e}")
        run_async(visibility, self.plan, p.site_lat_deg, p.site_lon_deg, None, float(self.min_alt.value()),
                  on_done=done, on_error=failed)

    def default_path(self):
        return Path(self.ctx.profile.storage_root).expanduser() / "mosaics" / f"{safe_name(self.plan.name)}.json"

    def save_plan(self, path):
        t = self.template()
        if t is not None:
            self.plan.set_template(t)
        self.plan.save(path)
        self.plan_path = Path(path)
        self._freeze_field(self.plan)
        self._sync_progress()
        self.redraw_panels()
        self.ctx.bus.log(f"mosaic plan saved: {path}")

    def load_plan(self, path):
        plan = MosaicPlan.load(path)
        self._freeze_field(plan)
        self._updating = True
        try:
            self.name.setText(plan.name)
            self.ra_in.setText(f"{plan.ra:.5f}")
            self.dec_in.setText(f"{plan.dec:+.5f}")
            self.rows.setValue(plan.rows)
            self.cols.setValue(plan.cols)
            self.overlap.setValue(round(plan.overlap * 100))
            self.camera_rot.setValue(plan.camera_rotation_deg)
            self.mosaic_rot_on.setChecked(plan.mosaic_rotation_deg is not None)
            if plan.mosaic_rotation_deg is not None:
                self.mosaic_rot.setValue(plan.mosaic_rotation_deg)
            self.start.setCurrentIndex(max(0, self.start.findData(plan.start)))
            self.object = catalog.lookup(plan.object) if plan.object else None
            sp = getattr(self.ctx.window, "sequence_panel", None)
            if plan.template and sp is not None:
                sp.set_sequence(plan.template_sequence())
        finally:
            self._updating = False
        self.plan_path = Path(path)
        self.changed()
        if self.plan.fingerprint() != plan.fingerprint():
            # the panel field from the profile differs from the stored one: keep the stored geometry
            self.plan = plan
            self.fov_info.setText(f"panel {plan.panel_width_deg * 60:.1f}' x {plan.panel_height_deg * 60:.1f}' "
                                  f"(as saved: {plan.fov_source})")
            self._sync_progress()
            self.redraw()
        self.ctx.bus.log(f"mosaic plan loaded: {path}")

    def save_dialog(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save mosaic plan", str(self.plan_path or self.default_path()),
                                                        "Mosaic plan (*.json)")
        if path:
            try:
                self.save_plan(path)
            except (OSError, ValueError) as e:
                self.ctx.error(f"mosaic: cannot save {path}: {e}")

    def load_dialog(self):
        start = str(self.plan_path.parent if self.plan_path else self.default_path().parent)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load mosaic plan", start, "Mosaic plan (*.json)")
        if path:
            try:
                self.load_plan(path)
            except (OSError, ValueError, TypeError, KeyError) as e:
                self.ctx.error(f"mosaic: cannot load {path}: {e}")

    def _ask(self, text):
        return QtWidgets.QMessageBox.question(self, "Mosaic", text) == QtWidgets.QMessageBox.StandardButton.Yes

    def run(self):
        t = self.template()
        if t is None:
            self.ctx.error("mosaic: add LIGHT steps in the Sequence panel; they are shot at every panel")
            return
        try:
            self.plan.validate()
            path = self.plan_path or self.default_path()
            self.save_plan(path)
            try:
                prog = Progress.load(progress_path(path), self.plan)
            except ValueError as e:
                if not self.confirm(f"{e}.\nStart this plan from scratch? (Frames already saved stay on disk.)"):
                    return
                prog = Progress.fresh(self.plan, progress_path(path))
                prog.save()
            self.runner.tolerance_arcsec = self.tolerance.value()
            self.runner.solve_exposure_s = self.solve_exposure.value()
            self.runner.start(self.plan, path, template=t, progress=prog)
        except Exception as e:     # noqa: BLE001 - refusals (not connected, busy, ...) are shown
            self.ctx.error(f"mosaic: {e}")
            return
        self.progress = prog
        self.redraw_panels()

    def pause_resume(self):
        if self.runner.state == "paused":
            self.runner.resume()
        else:
            self.runner.pause()

    def skip(self):
        pid = None if self.runner.running and self.selected_panel() in (None, self.runner.current) \
            else self.selected_panel()
        if pid is None and not self.runner.running:
            self.ctx.error("mosaic: select a panel to skip")
            return
        self._ensure_loaded()
        run_async(self.runner.skip, pid, on_done=lambda _: self._after_edit(),
                  on_error=lambda e: self.ctx.error(f"mosaic: {e}"))

    def redo(self):
        pid = self.selected_panel()
        if pid is None:
            self.ctx.error("mosaic: select a panel to shoot again")
            return
        self._ensure_loaded()
        try:
            self.runner.redo(pid)
        except Exception as e:     # noqa: BLE001
            self.ctx.error(f"mosaic: {e}")
        self._after_edit()

    def retry_failed(self):
        self._ensure_loaded()
        try:
            pids = self.runner.retry_failed()
        except Exception as e:     # noqa: BLE001
            self.ctx.error(f"mosaic: {e}")
            return
        self.ctx.bus.log(f"mosaic: {', '.join(pids)} back in the queue" if pids else "mosaic: no failed panels")
        self._after_edit()

    def reset_progress(self):
        if self.runner.running:
            return
        if self.progress is None or not self.confirm("Forget which panels are done? (Saved frames stay on disk.)"):
            return
        self.progress.reset(self.plan)
        self._after_edit()

    def _ensure_loaded(self):
        """Skip/redo while idle work on the runner's copy of the plan's progress."""
        if not self.runner.running and (self.runner.plan is None or self.runner.progress is None
                                        or not self.runner.progress.matches(self.plan)):
            if self.plan_path is None:
                self.save_plan(self.default_path())
            self.progress = self.runner.load(self.plan, self.plan_path)

    def _after_edit(self):
        self._sync_progress()
        self.redraw_panels()
        self.update_estimate()

    def _set_running(self, running, state="idle"):
        for w in (self.name, self.find, self.ra_in, self.dec_in, self.rows, self.cols, self.overlap, self.camera_rot,
                  self.use_solution_btn, self.mosaic_rot_on, self.fov_source, self.fit_btn, self.start,
                  self.reset_btn, self.tolerance, self.solve_exposure):
            w.setEnabled(not running)
        self.mosaic_rot.setEnabled(not running and self.mosaic_rot_on.isChecked())
        self.run_btn.setEnabled(not running)
        self.pause_btn.setEnabled(running and state in ("running", "paused"))
        self.pause_btn.setText("Resume" if state == "paused" else "Pause")
        self.abort_btn.setEnabled(running)

    # --- events ---------------------------------------------------------------------------------------
    def on_event(self, topic, data):
        if topic == "mosaic.state":
            running = data["state"] != "idle"
            self._set_running(running, data["state"])
            if not running:
                self.current = None
                self._after_edit()
        elif topic == "mosaic.panel":
            st = data["state"]
            self.current = (data["panel"], st) if st in ("centring", "capturing") else None
            if self.runner.progress is not None and self.runner.progress.matches(self.plan):
                self.progress = self.runner.progress
            att = f" (attempt {data['attempt']})" if data.get("attempt") and data["attempt"] > 1 else ""
            self.run_info.setText(f"{data['panel']}: {st}{att}" + (f", {data['frames_done']}/{data['frames_total']} frames"
                                                                   if st == "capturing" else "")
                                  + (f" - {data['message']}" if st == "failed" and data["message"] else ""))
            self.redraw_panels()
        elif topic == "mosaic.progress":
            total = data["frames_total"] or 1
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(data["frames_done"])
            self.progress_bar.setFormat(f"{data['panels_done']}/{data['panels_total']} panels, %v/%m frames")
        elif topic == "mosaic.finished":
            self.run_info.setText(data["message"])
        elif topic == "mount.position":
            self.map.set_mount(data["ra"], data["dec"])
        elif topic == "pointing.solved":
            self._draw_solved()
        elif topic == "pointing.finished" and self.fov_source.currentIndex() == 1 and self._solution_field is None:
            self.changed()                      # the panel field follows the newest solution until saved

    def showEvent(self, e):
        """The panel field and the estimate follow the Sequence panel (a tab of the same dock area):
        refresh whenever this panel comes to the front."""
        super().showEvent(e)
        self.changed()

    def apply_theme(self):
        """Colours from ctx.colors (red only in night mode)."""
        self.map.apply_colors(self.ctx.colors)
        if hasattr(self, "table"):
            self.redraw_panels()
