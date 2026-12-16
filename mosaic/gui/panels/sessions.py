"""Sessions panel: captured frames by night / target / type, their quality metrics and grading
flags, accept / reject, and plots over time. Selecting a frame shows it in the main viewer.

All file access runs off the GUI thread: scanning and FITS reading through `run_async`, metrics
in the library's worker processes (`Library.measure`), reported through `library.*` events.
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets

from ...core.fitsio import header_cards, read_fits, read_header_bytes
from ...core.library import GradingParams
from ..bridge import run_async

NUM = float("-inf")      # sort key of a missing number


def _f(v, fmt):
    return "" if v is None else format(v, fmt)


# (title, display(frame) -> str, sort key(frame))
COLUMNS = [
    ("Time", lambda f: _dt.datetime.fromtimestamp(f.time).strftime("%H:%M:%S"), lambda f: f.time),
    ("File", lambda f: Path(f.path).name, lambda f: Path(f.path).name),
    ("Exp s", lambda f: _f(f.exposure_s, "g"), lambda f: f.exposure_s if f.exposure_s is not None else NUM),
    ("Gain", lambda f: _f(f.gain, "d"), lambda f: f.gain if f.gain is not None else NUM),
    ("HFR", lambda f: _f(_m(f, "hfr"), ".2f"), lambda f: _num(f, "hfr")),
    ("FWHM", lambda f: _f(_m(f, "fwhm"), ".2f"), lambda f: _num(f, "fwhm")),
    ("Ecc", lambda f: _f(_m(f, "ecc"), ".2f"), lambda f: _num(f, "ecc")),
    ("Stars", lambda f: _stars(f), lambda f: _num(f, "stars")),
    ("Bkg", lambda f: _f(_m(f, "bg"), ".0f"), lambda f: _num(f, "bg")),
    ("Noise", lambda f: _f(_m(f, "noise"), ".1f"), lambda f: _num(f, "noise")),
    ("Status", lambda f: f.status, lambda f: f.status),
    ("Flags", lambda f: "; ".join(f.flags), lambda f: "; ".join(f.flags)),
]
NUMERIC = {2, 3, 4, 5, 6, 7, 8, 9}


def _m(f, key):
    return f.metrics.get(key) if f.metrics else None


def _num(f, key):
    v = _m(f, key)
    return NUM if v is None else float(v)


def _stars(f):
    n = _m(f, "stars")
    if n is None:
        return ""
    return f"{n}+" if f.metrics.get("stars_capped") else str(n)


def compact_card(card):
    """An 80-column FITS card as "KEY = value / comment" without the column padding."""
    key, rest = card[:8].rstrip(), card[10:]
    if card[8:10] != "= ":
        return card.rstrip()
    v = rest.lstrip()
    if v.startswith("'"):          # quoted string: '' is an escaped quote, a lone ' ends it
        i = 1
        while i < len(v):
            if v[i] == "'" and v[i + 1:i + 2] == "'":
                i += 2
            elif v[i] == "'":
                break
            else:
                i += 1
        value, comment = v[:i + 1], v[i + 1:]
        value = "'" + value[1:-1].rstrip() + "'"
    else:
        value, _, comment = v.partition("/")
        comment = "/" + comment if comment else ""
    comment = comment.strip().lstrip("/").strip()
    return f"{key:<8} = {value.strip()}" + (f"  / {comment}" if comment else "")


class FrameModel(QtCore.QAbstractTableModel):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.frames = []

    def set_frames(self, frames):
        """Returns True when the rows changed (a reset), False when only their values did."""
        if [f.path for f in frames] == [f.path for f in self.frames]:
            self.frames = frames          # same rows: keep the selection, repaint the values
            if frames:
                self.dataChanged.emit(self.index(0, 0), self.index(len(frames) - 1, len(COLUMNS) - 1))
            return False
        self.beginResetModel()
        self.frames = frames
        self.endResetModel()
        return True

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.frames)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(COLUMNS)

    def headerData(self, section, orientation, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if orientation == QtCore.Qt.Orientation.Horizontal and role == QtCore.Qt.ItemDataRole.DisplayRole:
            return COLUMNS[section][0]
        return None

    def data(self, index, role=QtCore.Qt.ItemDataRole.DisplayRole):
        f = self.frames[index.row()]
        col = index.column()
        R = QtCore.Qt.ItemDataRole
        if role == R.DisplayRole:
            return COLUMNS[col][1](f)
        if role == R.UserRole:
            return COLUMNS[col][2](f)
        if role == R.ForegroundRole:
            c = self.ctx.colors
            key = {"rejected": "error", "flagged": "warn", "accepted": "ok"}.get(f.status)
            if key and (col >= 10 or f.status == "rejected"):
                return QtGui.QColor(c[key])
            if f.metrics is None and col in NUMERIC and col > 3:
                return QtGui.QColor(c["dim"])
        if role == R.ToolTipRole:
            return "\n".join(f.flags) or f.error or f.path
        if role == R.TextAlignmentRole and col in NUMERIC:
            return int(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        return None


class SessionsPanel(QtWidgets.QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.lib = ctx.library
        self._load_token = 0
        self._shown = None             # path of the frame shown in the viewer / header view
        self._key = None               # (night, target, type) of the tree selection, parts may be None

        # --- top row: library actions and grading parameters
        self.rescan_btn = QtWidgets.QPushButton("Rescan")
        self.rescan_btn.clicked.connect(self.rescan)
        self.measure_btn = QtWidgets.QPushButton("Measure")
        self.measure_btn.setToolTip("compute the quality metrics of the frames shown (worker processes)")
        self.measure_btn.clicked.connect(self.measure_shown)
        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.lib.cancel_measure)
        self.auto = QtWidgets.QCheckBox("Auto-measure")
        self.auto.setToolTip("measure new frames from the sequencer, and the frames of a group when it is selected")
        self.auto.setChecked(self.lib.auto_measure)
        self.auto.toggled.connect(self._auto_toggled)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(160)
        self.progress.setFormat("%v / %m")
        self.progress.hide()
        self.k = QtWidgets.QDoubleSpinBox()
        self.k.setRange(1.0, 20.0)
        self.k.setSingleStep(0.5)
        self.k.setValue(self.lib.params.k)
        self.k.setToolTip("outlier limit: median + k * sigma (HFR, background, eccentricity)")
        self.star_frac = QtWidgets.QSpinBox()
        self.star_frac.setRange(5, 95)
        self.star_frac.setSuffix(" %")
        self.star_frac.setValue(int(round(self.lib.params.min_star_fraction * 100)))
        self.star_frac.setToolTip("flag frames with fewer stars than this fraction of the group median")
        for w in (self.k, self.star_frac):
            w.valueChanged.connect(self._params_changed)
        top = QtWidgets.QHBoxLayout()
        for w in (self.rescan_btn, self.measure_btn, self.cancel_btn, self.progress, self.auto):
            top.addWidget(w)
        top.addStretch()
        top.addWidget(QtWidgets.QLabel("k"))
        top.addWidget(self.k)
        top.addWidget(QtWidgets.QLabel("min stars"))
        top.addWidget(self.star_frac)

        # --- tree and table
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Session", "Frames", "Rej"])
        self.tree.setUniformRowHeights(True)
        hh = self.tree.header()
        hh.setStretchLastSection(False)
        hh.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for c in (1, 2):
            hh.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.tree.itemSelectionChanged.connect(self._tree_selected)

        self.model = FrameModel(ctx, self)
        self.proxy = QtCore.QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setSortRole(QtCore.Qt.ItemDataRole.UserRole)
        self.table = QtWidgets.QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, QtCore.Qt.SortOrder.AscendingOrder)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setWordWrap(False)
        self.table.selectionModel().currentRowChanged.connect(self._current_changed)

        # --- plots over time and the FITS header
        self.plots = pg.GraphicsLayoutWidget()
        self.plots.setMinimumHeight(180)
        self._plot_items, self._scatter, self._marks = [], [], []
        for row, (label, key) in enumerate((("HFR px", "hfr"), ("stars", "stars"), ("background", "bg"))):
            axis = {"bottom": pg.DateAxisItem()} if row == 2 else {}
            p = self.plots.addPlot(row=row, col=0, axisItems=axis)
            p.axis_label = label
            p.setMenuEnabled(False)
            p.hideButtons()
            p.getAxis("left").setWidth(48)
            if row < 2:
                p.getAxis("bottom").setStyle(showValues=False)
            if row:
                p.setXLink(self._plot_items[0])
            line = p.plot([], [])
            sc = pg.ScatterPlotItem(size=7)
            sc.sigClicked.connect(self._point_clicked)
            p.addItem(sc)
            mark = pg.InfiniteLine(angle=90, movable=False)
            mark.hide()
            p.addItem(mark, ignoreBounds=True)
            self._plot_items.append(p)
            self._scatter.append((key, line, sc))
            self._marks.append(mark)
        self.header_view = QtWidgets.QPlainTextEdit()
        self.header_view.setReadOnly(True)
        self.header_view.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        self.header_view.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.header_view.setPlaceholderText("FITS header of the selected frame")

        # --- bottom row: decisions and navigation
        def button(text, tip, slot, key):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(f"{tip} ({key})")
            b.clicked.connect(slot)
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)
            return b
        self.accept_btn = button("Accept", "keep the selected frames and go to the next", self.accept_selected, "A")
        self.reject_btn = button("Reject", "reject the selected frames and go to the next", self.reject_selected, "R")
        self.auto_btn = button("Automatic", "drop your decision: the grading flags decide", self.clear_selected, "U")
        self.prev_btn = button("Previous", "previous frame", lambda: self.step(-1), "P")
        self.next_btn = button("Next", "next frame", lambda: self.step(1), "N")
        self.folder_btn = QtWidgets.QPushButton("Open folder")
        self.folder_btn.clicked.connect(self.open_folder)
        self.info = QtWidgets.QLabel("")
        self.info.setObjectName("value")
        bottom = QtWidgets.QHBoxLayout()
        for b in (self.accept_btn, self.reject_btn, self.auto_btn, self.prev_btn, self.next_btn, self.folder_btn):
            bottom.addWidget(b)
        bottom.addStretch()
        bottom.addWidget(self.info)

        upper = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        upper.addWidget(self.tree)
        upper.addWidget(self.table)
        upper.setStretchFactor(1, 3)
        lower = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        lower.addWidget(self.plots)
        lower.addWidget(self.header_view)
        lower.setStretchFactor(0, 3)
        lower.setStretchFactor(1, 2)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(upper)
        split.addWidget(lower)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(split, 1)
        lay.addLayout(bottom)
        self.setMinimumWidth(560)

        # library events arrive in bursts (one per measured frame): redraw at most ~4 times a second
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(250)
        self._refresh_timer.timeout.connect(self.refresh)
        ctx.bridge.event.connect(self.on_event)
        self.apply_theme()
        QtCore.QTimer.singleShot(0, self.rescan)

    # --- library -----------------------------------------------------------------------------
    def rescan(self):
        """Follow the profile's storage root and scan it (off the GUI thread)."""
        self.lib.set_root(self.ctx.profile.storage_root)
        self.rescan_btn.setEnabled(False)
        run_async(self.lib.scan, on_done=lambda _st: self.rescan_btn.setEnabled(True),
                  on_error=self._scan_failed)

    def _scan_failed(self, e):
        self.rescan_btn.setEnabled(True)
        self.ctx.error(f"session scan failed: {type(e).__name__}: {e}")

    def measure_shown(self):
        paths = [f.path for f in self.model.frames]
        n = self.lib.measure(paths)
        self.info.setText(f"measuring {n} frames" if n else "all shown frames are measured")

    def _auto_toggled(self, on):
        self.lib.auto_measure = on
        if on:
            self.measure_shown()

    def _params_changed(self):
        self.lib.set_params(GradingParams(k=self.k.value(), min_star_fraction=self.star_frac.value() / 100))
        self.refresh()

    def on_event(self, topic, data):
        if topic == "library.scanned":
            self.rebuild_tree()
            self.ctx.bus.log(f"sessions: {data['files']} frames under {data['root']} "
                             f"({data['read']} headers read, {data['reused']} cached, "
                             f"{data['elapsed_s'] * 1000:.0f} ms)")
        elif topic == "library.changed":
            if data["reason"] == "added" and not self._tree_has_groups():
                self.rebuild_tree()
            if not self._refresh_timer.isActive():   # (re)starting it would starve it during a burst
                self._refresh_timer.start()
        elif topic == "library.progress":
            running = data["running"]
            self.progress.setVisible(running)
            self.cancel_btn.setEnabled(running)
            if running:
                self.progress.setMaximum(max(data["total"], 1))
                self.progress.setValue(data["done"])

    # --- tree ----------------------------------------------------------------------------------
    def _tree_has_groups(self):
        """True when every group of the library has a tree item (the counts are updated in refresh)."""
        have = set()
        it = QtWidgets.QTreeWidgetItemIterator(self.tree)
        while it.value():
            key = it.value().data(0, QtCore.Qt.ItemDataRole.UserRole)
            if key and key[2] is not None:
                have.add(tuple(key))
            it += 1
        return set(self.lib.groups()) <= have

    def rebuild_tree(self):
        keep, self._key = self._key, None     # re-selecting it queues its unmeasured frames again
        self.tree.blockSignals(True)
        self.tree.clear()
        nodes = {}
        groups = self.lib.groups()
        for (night, target, ftype), (n, rej) in groups.items():
            for key, parent_key, label in (((night, None, None), None, night),
                                           ((night, target, None), (night, None, None), self._target_label(night, target)),
                                           ((night, target, ftype), (night, target, None), ftype)):
                if key not in nodes:
                    parent = nodes[parent_key] if parent_key else self.tree
                    item = QtWidgets.QTreeWidgetItem(parent, [label, "", ""])
                    item.setData(0, QtCore.Qt.ItemDataRole.UserRole, key)
                    nodes[key] = item
        for night_item in (self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())):
            night_item.setExpanded(True)
        self.tree.blockSignals(False)
        self._update_counts(groups)
        target = nodes.get(keep) or (nodes.get(max(groups)) if groups else None)
        if target is not None:
            self.tree.setCurrentItem(target)     # emits itemSelectionChanged -> table
        else:
            self._key = None
            self.refresh()

    def _target_label(self, night, target):
        fs = self.lib.frames(night, target)
        obj = next((f.header.get("OBJECT") for f in fs if f.header.get("OBJECT")), None)
        return obj or target

    def _update_counts(self, groups=None):
        groups = groups if groups is not None else self.lib.groups()
        it = QtWidgets.QTreeWidgetItemIterator(self.tree)
        while it.value():
            item = it.value()
            key = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
            n = rej = 0
            for g, (gn, grej) in groups.items():
                if all(k is None or k == gk for k, gk in zip(key, g)):
                    n, rej = n + gn, rej + grej
            item.setText(1, str(n))
            item.setText(2, str(rej) if rej else "")
            it += 1

    def _tree_selected(self):
        items = self.tree.selectedItems()
        key = tuple(items[0].data(0, QtCore.Qt.ItemDataRole.UserRole)) if items else None
        if key and key != self._key and self.lib.auto_measure:   # lazily: the group looked at, first
            self.lib.measure([f.path for f in self.lib.frames(*key)], first=True)
        self._key = key
        self.refresh()

    # --- table and plots -------------------------------------------------------------------------
    def refresh(self):
        frames = self.lib.frames(*self._key) if self._key else []
        if self.model.set_frames(frames):
            self.table.resizeColumnsToContents()
        self._update_counts()
        self._update_plots(frames)
        n_rej = sum(f.rejected for f in frames)
        todo = sum(f.metrics is None and f.error is None for f in frames)
        self.info.setText(f"{len(frames)} frames, {n_rej} rejected" + (f", {todo} not measured" if todo else ""))
        if self._shown is not None:
            self._mark(self.lib.frame(self._shown))

    def _update_plots(self, frames):
        c = self.ctx.colors
        ok, bad = (pg.mkBrush(c["accent"]), pg.mkPen(c["accent"])), (pg.mkBrush(c["error"]), pg.mkPen(c["error"]))
        for key, line, sc in self._scatter:
            pts = [f for f in frames if f.metrics and f.metrics.get(key) is not None]
            x = [f.time for f in pts]
            y = [f.metrics[key] for f in pts]
            line.setData(x, y)
            style = [bad if f.rejected else ok for f in pts]
            sc.setData(x=x, y=y, data=[f.path for f in pts], brush=[s[0] for s in style], pen=[s[1] for s in style])

    def _mark(self, f):
        for m in self._marks:
            m.setVisible(f is not None)
            if f is not None:
                m.setPos(f.time)

    def _point_clicked(self, _item, points, *_):
        if points is not None and len(points):
            self.select_path(points[0].data())

    def select_path(self, path):
        for row in range(self.proxy.rowCount()):
            src = self.proxy.mapToSource(self.proxy.index(row, 0))
            if self.model.frames[src.row()].path == path:
                self.table.selectRow(row)
                return True
        return False

    def selected_frames(self):
        rows = sorted({self.proxy.mapToSource(i).row() for i in self.table.selectionModel().selectedRows()})
        return [self.model.frames[r] for r in rows]

    def current_frame(self):
        idx = self.table.currentIndex()
        if not idx.isValid():
            return None
        return self.model.frames[self.proxy.mapToSource(idx).row()]

    def _current_changed(self, current, _previous):
        f = self.model.frames[self.proxy.mapToSource(current).row()] if current.isValid() else None
        if f is None or f.path == self._shown:
            return
        self.show_frame(f)

    def show_frame(self, f):
        """Load the frame in the main viewer and its header in the header view (off the GUI thread)."""
        self._shown = f.path
        self._mark(f)
        self._load_token += 1
        token = self._load_token

        def load(path):
            img, hdr = read_fits(path)
            try:
                binning = max(1, int(hdr.get("XBINNING", 1)))
            except (TypeError, ValueError):
                binning = 1
            return img, binning, [compact_card(c) for c in header_cards(read_header_bytes(path))]

        def done(result):
            if token != self._load_token:
                return                       # the user has moved on
            img, binning, cards = result
            self.header_view.setPlainText("\n".join(cards))
            if self.ctx.window is not None:
                self.ctx.window.viewer.show_frame(img, binning=binning)
                self.ctx.window.statusBar().showMessage(f.path, 5000)

        def failed(e):
            if token == self._load_token:
                self.header_view.setPlainText(f"cannot read {f.path}:\n{type(e).__name__}: {e}")
        run_async(load, f.path, on_done=done, on_error=failed)

    def step(self, d):
        row = self.table.currentIndex().row()
        row = 0 if row < 0 else min(max(row + d, 0), self.proxy.rowCount() - 1)
        if self.proxy.rowCount():
            self.table.selectRow(row)

    # --- decisions ---------------------------------------------------------------------------------
    def _decide(self, decision, advance=True):
        frames = self.selected_frames()
        if not frames:
            return
        self.lib.set_decision([f.path for f in frames], decision)
        self.refresh()
        if advance and len(frames) == 1:
            self.step(1)

    def accept_selected(self):
        self._decide("accept")

    def reject_selected(self):
        self._decide("reject")

    def clear_selected(self):
        self._decide(None, advance=False)

    def folder(self):
        """The folder of the selected frame, else of the selected tree node, else the root."""
        f = self.current_frame()
        if f is not None:
            return Path(f.path).parent
        root = self.lib.root or Path(self.ctx.profile.storage_root).expanduser()
        return root.joinpath(*[k for k in (self._key or ()) if k is not None])

    def open_folder(self):
        d = self.folder()
        if not d.is_dir():
            self.ctx.error(f"{d} does not exist (yet)")
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(d)))

    # --- theme ---------------------------------------------------------------------------------------
    def apply_theme(self):
        """Colours from ctx.colors (red only in night mode)."""
        c = self.ctx.colors
        self.plots.setBackground(c["base"])
        for p in self._plot_items:
            p.setLabel("left", p.axis_label, color=c["dim"])
            for ax in ("left", "bottom"):
                a = p.getAxis(ax)
                a.setPen(pg.mkPen(c["border"]))
                a.setTextPen(pg.mkPen(c["dim"]))
        for (_key, line, _sc), mark in zip(self._scatter, self._marks):
            line.setPen(pg.mkPen(c["dim"], width=1))
            mark.setPen(pg.mkPen(c["warn"], width=1))
        self.refresh()
        self.table.viewport().update()
