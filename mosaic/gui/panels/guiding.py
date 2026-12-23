"""Guiding panel: calibration, drift correction and dithering of sequences, guiding on a planet or
star during recordings and live view, and a plot of the errors and corrections. All the work is in
core.guiding.Guider; the panel edits its settings and shows its events."""
from __future__ import annotations

from collections import deque

import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

from ...core.guidecal import Calibration, GuideError
from ..bridge import run_async
from .camera import ExposureEdit

METHODS = (("Pulse guide (:Mg)", "pulse"), ("Timed moves (:M / :Q)", "timed"))
CAL_TARGETS = (("star field", "field"), ("one star", "star"), ("planet", "planet"))
ROI_TARGETS = (("planet", "planet"), ("brightest star", "star"))
LOCKS = (("where it is at the start", "start"), ("in the centre of the ROI", "centre"))
POINTS = 2000


class GuidingPanel(QtWidgets.QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx, self.guider = ctx, ctx.guider
        self._loading = False
        self._mosaic = False
        self._camera_owner = ctx.device.owner
        self._inputs = {}                         # setting name -> (read, write)
        self._errors = deque(maxlen=POINTS)       # (time, ra, dec)
        self._sent = deque(maxlen=POINTS)         # (time, ra_ms, dec_ms)
        self._unit = ""
        body = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(body)
        for box in (self._calibration_box(), self._mount_box(), self._sequence_box(), self._stream_box()):
            lay.addWidget(box)
        lay.addStretch()
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidget(body)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(scroll)
        split.addWidget(self._plot_box())
        QtWidgets.QVBoxLayout(self).addWidget(split)
        self._load_settings(self.guider.settings)
        self._show_calibration()
        self.apply_theme()
        self._update_buttons()
        ctx.bridge.event.connect(self.on_event)

    # --- building ------------------------------------------------------------------------------------
    def _spin(self, name, lo, hi, step, decimals=0, suffix="", tip="", factor=1.0):
        w = QtWidgets.QDoubleSpinBox() if decimals else QtWidgets.QSpinBox()
        if decimals:
            w.setDecimals(decimals)
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setSuffix(suffix)
        w.setToolTip(tip)
        w.setKeyboardTracking(False)
        whole = decimals == 0 and factor == 1.0
        self._bind(name, w, w.valueChanged, lambda: int(w.value()) if whole else w.value() * factor,
                   lambda v: w.setValue(v / factor if decimals else int(round(v / factor))))
        return w

    def _combo(self, name, items, tip=""):
        w = QtWidgets.QComboBox()
        for text, value in items:
            w.addItem(text, value)
        w.setToolTip(tip)
        self._bind(name, w, w.currentIndexChanged, w.currentData, lambda v: w.setCurrentIndex(w.findData(v)))
        return w

    def _check(self, name, text, tip=""):
        w = QtWidgets.QCheckBox(text)
        w.setToolTip(tip)
        self._bind(name, w, w.toggled, w.isChecked, w.setChecked)
        return w

    def _bind(self, name, widget, signal, read, write):
        self._inputs[name] = (read, write)
        signal.connect(lambda *_: self._changed(name))

    def _mount_box(self):
        self.method = self._combo("method", METHODS,
                                  "how corrections are sent. Pulse: the hand box times the move (:Mg, not confirmed on "
                                  "the AudioStar). Timed: this computer starts and stops it. If calibration says that "
                                  "the stars do not move, try the other one. Changing it needs a new calibration.")
        self.rate = self._spin("guide_rate", 0.05, 2.0, 0.05, 2, " x sidereal",
                               "the guide rate set on the hand box; only sizes the calibration steps")
        self.aggr_ra = self._spin("aggressiveness_ra", 5, 150, 5, 0, " %", "part of each RA error corrected at once", 0.01)
        self.aggr_dec = self._spin("aggressiveness_dec", 5, 150, 5, 0, " %", "part of each Dec error corrected at once", 0.01)
        self.min_move = self._spin("min_move_px", 0, 20, 0.1, 1, " px", "smaller errors are left alone")
        self.max_pulse = self._spin("max_pulse_ms", 10, 9999, 100, 0, " ms", "the longest single correction")
        self.reversal = self._spin("dec_reversal_px", 0, 50, 0.5, 1, " px",
                                   "Dec changes direction only for an error this large (its gears have play)")
        self.backlash = self._check("compensate_backlash", "Dec backlash compensation",
                                    "add the measured backlash when Dec changes direction")
        self.flip = self._check("reverse_dec_after_flip", "Reverse Dec after a meridian flip",
                                "for mounts whose north button moves south on the other side of the pier")
        box = QtWidgets.QGroupBox("Corrections")
        f = QtWidgets.QFormLayout(box)
        for label, w in (("Method", self.method), ("Guide rate", self.rate), ("Aggressiveness RA", self.aggr_ra),
                         ("Aggressiveness Dec", self.aggr_dec), ("Minimum move", self.min_move),
                         ("Longest pulse", self.max_pulse), ("Dec reversal from", self.reversal)):
            f.addRow(label, w)
        f.addRow(self.backlash)
        f.addRow(self.flip)
        return box

    def _calibration_box(self):
        self.cal_exposure = ExposureEdit()
        self._bind("cal_exposure_s", self.cal_exposure, self.cal_exposure.valueChanged, self.cal_exposure.value,
                   self.cal_exposure.setValue)
        self.cal_target = self._combo("cal_target", CAL_TARGETS, "what is measured; the camera's ROI and binning are used")
        self.cal_step = self._spin("cal_step_ms", 0, 9999, 100, 0, " ms", "length of a calibration step")
        self.cal_step.setSpecialValueText("automatic")
        self.cal_btn = QtWidgets.QPushButton("Calibrate")
        self.cal_btn.setObjectName("primary")
        self.cal_btn.clicked.connect(self.calibrate)
        self.cal_abort = QtWidgets.QPushButton("Abort")
        self.cal_abort.clicked.connect(self.guider.abort_calibration)
        self.cal_progress = QtWidgets.QProgressBar()
        self.cal_progress.setRange(0, 100)
        self.cal_progress.setFormat("")
        self.cal_values = {}
        box = QtWidgets.QGroupBox("Calibration")
        f = QtWidgets.QFormLayout(box)
        f.addRow("Exposure", self.cal_exposure)
        f.addRow("Measure", self.cal_target)
        f.addRow("Step", self.cal_step)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.cal_btn)
        row.addWidget(self.cal_abort)
        f.addRow(row)
        f.addRow(self.cal_progress)
        for key, label in (("ra", "RA axis"), ("dec", "Dec axis"), ("ortho", "Orthogonality error"),
                           ("backlash", "Dec backlash"), ("made", "Made for")):
            self.cal_values[key] = QtWidgets.QLabel("-")
            self.cal_values[key].setObjectName("value")
            self.cal_values[key].setWordWrap(True)
            f.addRow(label, self.cal_values[key])
        self.cal_info = QtWidgets.QLabel("")
        self.cal_info.setWordWrap(True)
        f.addRow(self.cal_info)
        return box

    def _sequence_box(self):
        self.seq_on = self._check("sequence_enabled", "Correct drift between light frames",
                                  "every light frame is registered to the first one of the run; the mount is corrected "
                                  "before the next exposure starts")
        self.dither_every = self._spin("dither_every", 0, 1000, 1, 0, " frames", "move the image a little every N frames")
        self.dither_every.setSpecialValueText("off")
        self.dither_px = self._spin("dither_px", 0, 200, 1, 1, " px", "largest dither offset from the first frame")
        self.settle_px = self._spin("settle_px", 0, 50, 0.5, 1, " px", "a dither has settled when the error is below this")
        self.settle_s = self._spin("settle_s", 0, 300, 1, 1, " s", "wait after a dither before the next exposure")
        box = QtWidgets.QGroupBox("Sequences")
        f = QtWidgets.QFormLayout(box)
        f.addRow(self.seq_on)
        for label, w in (("Dither every", self.dither_every), ("Dither by up to", self.dither_px),
                         ("Settled within", self.settle_px), ("Wait after a dither", self.settle_s)):
            f.addRow(label, w)
        return box

    def _stream_box(self):
        self.roi_on = self._check("roi_enabled", "Guide during planetary recordings",
                                  "keeps the target in place while a video is recorded")
        self.roi_target = self._combo("roi_target", ROI_TARGETS)
        self.roi_lock = self._combo("roi_lock", LOCKS)
        self.roi_interval = self._spin("roi_interval_s", 0.1, 60, 0.5, 1, " s", "time between corrections; the positions "
                                       "measured meanwhile are averaged, which evens out the seeing")
        self.live_btn = QtWidgets.QPushButton("Guide on live view")
        self.live_btn.setToolTip("keep the target in place in the live view that is running")
        self.live_btn.clicked.connect(self._guide_live)
        box = QtWidgets.QGroupBox("Recordings and live view")
        f = QtWidgets.QFormLayout(box)
        f.addRow(self.roi_on)
        for label, w in (("Target", self.roi_target), ("Keep it", self.roi_lock), ("Correct every", self.roi_interval)):
            f.addRow(label, w)
        f.addRow(self.live_btn)
        return box

    def _plot_box(self):
        self.plots = pg.GraphicsLayoutWidget()
        self.error_plot = self.plots.addPlot(row=0, col=0)
        self.pulse_plot = self.plots.addPlot(row=1, col=0)
        self.plots.ci.layout.setRowStretchFactor(0, 2)
        self.pulse_plot.setXLink(self.error_plot)
        self.pulse_plot.setLabel("left", "sent, ms")
        self.pulse_plot.setLabel("bottom", "seconds")
        self.zero_lines = []
        for p in (self.error_plot, self.pulse_plot):
            p.getAxis("left").setWidth(60)
            line = pg.InfiniteLine(0, angle=0)
            p.addItem(line)
            self.zero_lines.append(line)
        self.ra_curve, self.dec_curve = self.error_plot.plot(), self.error_plot.plot()
        self.ra_sent, self.dec_sent = (self.pulse_plot.plot(connect="pairs") for _ in range(2))
        self.rms = QtWidgets.QLabel("no guide data")
        self.rms.setObjectName("value")
        self.legend = QtWidgets.QLabel()
        self.state = QtWidgets.QLabel("not guiding")
        self.state.setWordWrap(True)
        clear = QtWidgets.QPushButton("Clear")
        clear.clicked.connect(self.clear_plot)
        self.stop_btn = QtWidgets.QPushButton("Stop guiding")
        self.stop_btn.setToolTip("end calibration and guiding now; a sequence or recording goes on unguided")
        self.stop_btn.clicked.connect(self.guider.stop)
        box = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(box)
        g.setContentsMargins(0, 0, 0, 0)
        g.addWidget(self.state, 0, 0, 1, 3)
        g.addWidget(self.plots, 1, 0, 1, 3)
        g.addWidget(self.rms, 2, 0, 1, 2)
        g.addWidget(self.legend, 2, 2)
        g.addWidget(clear, 3, 1)
        g.addWidget(self.stop_btn, 3, 2)
        g.setRowStretch(1, 1)
        return box

    # --- settings ------------------------------------------------------------------------------------
    def _changed(self, name):
        if self._loading:
            return
        try:
            self.guider.update(**{name: self._inputs[name][0]()})
        except ValueError as e:
            self.ctx.error(f"guiding: {e}")
            self._load_settings(self.guider.settings)

    def _load_settings(self, settings):
        self._loading = True
        try:
            for name, (_, write) in self._inputs.items():
                write(getattr(settings, name))
        finally:
            self._loading = False

    # --- actions -------------------------------------------------------------------------------------
    def calibrate(self):
        self.cal_btn.setEnabled(False)
        run_async(self.guider.calibrate, on_error=self._calibration_failed)

    def _calibration_failed(self, e):
        if not isinstance(e, GuideError):           # those arrive as guide.state too
            self.ctx.error(f"guide calibration: {e}")
        self._update_buttons()

    def _guide_live(self):
        try:
            self.guider.start_roi("live")
        except Exception as e:     # noqa: BLE001 - not calibrated, mount busy, ...
            self.ctx.error(f"guiding: {e}")

    def _update_buttons(self):
        ready = self.ctx.mount.connected and self.ctx.device.connected and not self._mosaic
        calibrating, stream = self.guider.calibrating, self.guider.guiding_stream
        free = self._camera_owner in (None, self.ctx.device.LIVE)
        self.cal_btn.setEnabled(ready and free and not calibrating and not stream)
        self.cal_abort.setEnabled(calibrating)
        self.live_btn.setEnabled(ready and self._camera_owner == self.ctx.device.LIVE and not stream
                                 and self.guider.calibration is not None)
        self.method.setEnabled(not calibrating and not stream)

    # --- display ---------------------------------------------------------------------------------------
    def _show_calibration(self):
        cal: Calibration | None = self.guider.calibration
        if cal is None:
            for w in self.cal_values.values():
                w.setText("-")
            return
        scale = self.guider.scale_arcsec

        def axis(angle, rate):
            return f"{angle:+.1f}\u00b0, {rate:.2f} px/s" + (f' = {rate * scale:.2f}"/s' if scale else "")
        self.cal_values["ra"].setText(axis(cal.ra_angle, cal.ra_rate))
        self.cal_values["dec"].setText(axis(cal.dec_angle, cal.dec_rate) + (" (reversed)" if cal.dec_reversed else ""))
        self.cal_values["ortho"].setText(f"{cal.ortho_error_deg:.1f}\u00b0")
        px = cal.backlash_s * cal.dec_rate
        self.cal_values["backlash"].setText(f"{cal.backlash_s * 1000:.0f} ms, " +
                                            (f'{px * scale:.1f}"' if scale else f"{px:.1f} px"))
        mirrored = cal.reversed_parity if cal.flipped is None else cal.flipped
        self.cal_values["made"].setText(f"bin {cal.binning}, camera at {cal.implied_rotation(mirrored) % 360:.1f}\u00b0"
                                        f"{' mirrored' if mirrored else ''}, {cal.method}")

    def clear_plot(self):
        self._errors.clear()
        self._sent.clear()
        self.rms.setText("no guide data")
        self._draw()

    def _draw(self):
        t0 = min([q[0][0] for q in (self._errors, self._sent) if q], default=0.0)
        t = [e[0] - t0 for e in self._errors]
        self.ra_curve.setData(t, [e[1] for e in self._errors])
        self.dec_curve.setData(t, [e[2] for e in self._errors])
        for curve, i in ((self.ra_sent, 1), (self.dec_sent, 2)):      # a vertical line from 0 per correction
            sent = [s for s in self._sent if s[i]]
            curve.setData([s[0] - t0 for s in sent for _ in (0, 1)], [v for s in sent for v in (0, s[i])])

    def _on_frame(self, d):
        if not d["ok"]:
            self.state.setText(f"target not found: {d['message']}")
            return
        if d["unit"] != self._unit:                 # arcsec and pixels do not share an axis
            self._errors.clear()
            self._unit = d["unit"]
            self.error_plot.setLabel("left", f"error, {self._unit}")
        self._errors.append((d["time"], d["ra"], d["dec"]))
        if d["rms_total"] is not None:
            u = '"' if self._unit == "arcsec" else " px"
            self.rms.setText(f"RMS  RA {d['rms_ra']:.2f}{u}  Dec {d['rms_dec']:.2f}{u}  total {d['rms_total']:.2f}{u}")
        self._draw()

    def _on_state(self, d):
        names = {"sequence": "sequence", "roi": "stream", "calibration": "calibration"}
        if d["source"] == "calibration":
            if d["state"] == "running":
                self.cal_progress.setValue(0)
            else:
                self.cal_progress.setValue(100 if d["state"] == "done" else 0)
                self.cal_progress.setFormat(d["state"])
            if d["message"]:                        # "done" has none: guide.calibration described it
                self.cal_info.setText(d["message"])
        else:
            self.state.setText(f"{names[d['source']]}: {d['state']}" + (f", {d['message']}" if d["message"] else ""))
            if d["state"] == "running":
                self.clear_plot()
        self._update_buttons()

    def on_event(self, topic, data):
        if topic == "guide.frame":
            self._on_frame(data)
        elif topic == "guide.correction":
            if data["skipped"]:
                self.state.setText(f"no correction: {data['skipped']}")
            self._sent.append((data["time"], data["ra_ms"], data["dec_ms"]))
            self._draw()
        elif topic == "guide.state":
            self._on_state(data)
        elif topic == "guide.progress":
            self.cal_progress.setValue(int(100 * data["fraction"]))
            self.cal_progress.setFormat(f"{data['stage']} {data['step']}/{data['steps']}")
        elif topic == "guide.calibration":
            self._show_calibration()
            self.cal_info.setText(data["message"])
            self._update_buttons()
        elif topic == "guide.settings":
            self._load_settings(data["settings"])
        elif topic == "guide.dither":
            size = f", {data['error_px']:.1f} px off" if data["error_px"] is not None else ""
            self.state.setText(f"dither: {data['state']}{size}")
        elif topic == "camera.owner":
            self._camera_owner = data["owner"]
            self._update_buttons()
        elif topic == "mosaic.state":
            self._mosaic = data["state"] != "idle"
            self._update_buttons()
        elif topic in ("camera.connected", "camera.disconnected", "mount.connected", "mount.disconnected"):
            self._update_buttons()

    def apply_theme(self):
        """RA is a solid line, Dec dashed and dimmer: at night both are red."""
        c = self.ctx.colors
        dash = QtCore.Qt.PenStyle.DashLine
        self.plots.setBackground(c["base"])
        for p in (self.error_plot, self.pulse_plot):
            for ax in ("left", "bottom"):
                p.getAxis(ax).setPen(pg.mkPen(c["dim"]))
                p.getAxis(ax).setTextPen(pg.mkPen(c["dim"]))
                p.getAxis(ax).labelStyle["color"] = c["dim"]
                p.getAxis(ax).setLabel(p.getAxis(ax).labelText)
        for line in self.zero_lines:
            line.setPen(pg.mkPen(c["border"]))
        for curve, key, style in ((self.ra_curve, "accent", None), (self.dec_curve, "dim", dash)):
            curve.setPen(pg.mkPen(c[key], width=1.5, **({"style": style} if style else {})))
            curve.setSymbol("o")
            curve.setSymbolSize(4)
            curve.setSymbolPen(None)
            curve.setSymbolBrush(c[key])
        self.ra_sent.setPen(pg.mkPen(c["accent"], width=3))
        self.dec_sent.setPen(pg.mkPen(c["dim"], width=3))
        self.legend.setText(f"<span style='color:{c['accent']}'>RA solid</span>  "
                            f"<span style='color:{c['dim']}'>Dec dashed</span>")
