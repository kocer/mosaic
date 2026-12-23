"""Image viewer: pyqtgraph ImageItem (GPU-friendly LUT rendering), histogram/levels, stretch,
zoom/pan, crosshair, pixel readout and star markers with HFR.

Frames may arrive much faster than they can be drawn; `show_frame()` only stores the newest one
and a timer draws at most `max_fps` times per second, so the GUI never queues up frames.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets

from qhy178 import analysis

from ..core import astro
from .bridge import run_async

pg.setConfigOptions(imageAxisOrder="row-major", antialias=False)

STRETCHES = ("Auto STF", "Auto linear", "Auto asinh", "Manual")


def auto_levels(img, lo_pct=0.1, hi_pct=99.9):
    s = img[::4, ::4] if img.size > 1_000_000 else img
    lo, hi = np.percentile(s, (lo_pct, hi_pct))
    if hi <= lo:
        hi = lo + 1
    return float(lo), float(hi)


def _mtf(m, x):
    """PixInsight's midtones transfer function: maps m to 0.5, 0 to 0 and 1 to 1."""
    return ((m - 1) * x) / ((2 * m - 1) * x - m)


def stf_params(img, full, shadows_clip=-2.8, target_bkg=0.25):
    """Screen-transfer-function auto stretch (as PixInsight's STF): black point at
    median + shadows_clip * MAD, midtones chosen so the background lands at target_bkg.
    Returns (black point in data units, midtones balance m)."""
    s = (img[::4, ::4] if img.size > 1_000_000 else img).astype(np.float64) / full
    med = float(np.median(s))
    mad = 1.4826 * float(np.median(np.abs(s - med)))
    c0 = min(max(med + shadows_clip * mad, 0.0), 1.0)
    x = med - c0
    m = float(_mtf(target_bkg, x)) if 0 < x < 1 else 0.5
    return c0 * full, min(max(m, 1e-6), 1 - 1e-6)


def stf_lut(m, n, red=False):
    t = np.linspace(0, 1, n)
    v = np.clip(_mtf(m, t) * 255, 0, 255).astype(np.uint8)
    z = np.zeros_like(v)
    return np.stack([v, z, z], axis=1) if red else np.stack([v, v, v], axis=1)


def asinh_lut(n=1024, beta=12.0, red=False):
    x = np.linspace(0, 1, n)
    y = np.arcsinh(beta * x) / np.arcsinh(beta)
    v = (y * 255).astype(np.uint8)
    if red:
        return np.stack([v, np.zeros_like(v), np.zeros_like(v)], axis=1)
    return np.stack([v, v, v], axis=1)


def linear_lut(n=256, red=False):
    v = np.linspace(0, 255, n).astype(np.uint8)
    return np.stack([v, np.zeros_like(v), np.zeros_like(v)], axis=1) if red else np.stack([v, v, v], axis=1)


HIST_HEIGHT = 80        # px; the histogram is a strip under the image


class Viewer(QtWidgets.QWidget):
    hovered = QtCore.pyqtSignal(object)          # (x, y, value) or None
    stars_measured = QtCore.pyqtSignal(object)   # list of analysis.Star (image coordinates)

    def __init__(self, parent=None, max_fps=30):
        super().__init__(parent)
        self.night = False
        self.stretch = STRETCHES[0]
        self.analyse = True
        self._pending = None
        self._image = None
        self._frame = None
        self._binning = None
        self._analysing = False
        self._fitted_shape = None

        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setBackground("#0b0c0e")
        self.vb = self.glw.addViewBox(row=0, col=0, lockAspect=True, invertY=True, enableMenu=False)
        self.img = pg.ImageItem()
        self.vb.addItem(self.img)
        self.hist = pg.HistogramLUTItem(image=self.img, orientation="horizontal", gradientPosition="bottom")
        self.hist.gradient.hide()           # the LUT is ours (stretch, night mode); keep the level handles
        self.hist.vb.setMinimumHeight(30)
        self.hist.setMaximumHeight(HIST_HEIGHT)
        self.glw.addItem(self.hist, row=1, col=0)
        self._auto_fit = True               # follow window resizes until the user zooms or pans
        self.vb.sigRangeChangedManually.connect(lambda *_: setattr(self, "_auto_fit", False))
        self.vb.sigResized.connect(lambda *_: self.fit() if self._auto_fit else None)
        self.hist.sigLevelsChanged.connect(self._levels_dragged)

        pen = pg.mkPen((90, 160, 255, 160), width=1)
        self.cross_h = pg.InfiniteLine(angle=0, pen=pen, movable=False)
        self.cross_v = pg.InfiniteLine(angle=90, pen=pen, movable=False)
        for ln in (self.cross_h, self.cross_v):
            ln.setVisible(False)
            self.vb.addItem(ln, ignoreBounds=True)
        self.star_marks = pg.ScatterPlotItem(size=18, pen=pg.mkPen((255, 210, 60), width=1.2), brush=None,
                                             symbol="o", pxMode=True)
        self.vb.addItem(self.star_marks, ignoreBounds=True)

        # plate-solution overlay: centre mark and RA/Dec, north and east arrows
        self.overlay_enabled = True
        self._solution = None                     # solver.Solution shown by the overlay
        self.wcs_lines = pg.PlotDataItem(connect="pairs")
        self.wcs_label = pg.TextItem(anchor=(0, 1))
        self.wcs_n = pg.TextItem("N", anchor=(0.5, 0.5))
        self.wcs_e = pg.TextItem("E", anchor=(0.5, 0.5))
        self._wcs_items = (self.wcs_lines, self.wcs_label, self.wcs_n, self.wcs_e)
        for it in self._wcs_items:
            it.setVisible(False)
            self.vb.addItem(it, ignoreBounds=True)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.glw)

        self.glw.scene().sigMouseMoved.connect(self._mouse_moved)
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._draw_pending)
        self._timer.start(int(1000 / max_fps))
        self.set_night(False)

    # --- public ------------------------------------------------------------------------------
    def show_frame(self, image, frame=None, binning=None):
        """Thread-agnostic entry point (call on the GUI thread): the newest image wins. `binning`:
        the image's binning when there is no Frame (a file's XBINNING, a stack's); None: unknown."""
        self._pending = (image, frame, binning)

    def set_stretch(self, name):
        self.stretch = name
        self._apply_lut()
        if self._image is not None and name != "Manual":
            self._set_levels(self._image)

    def set_night(self, night, colors=None):
        self.night = night
        self._apply_lut()
        col = (200, 30, 30) if night else (230, 200, 80)
        self.hist.plot.setPen(pg.mkPen(col))
        self.hist.plot.setBrush(pg.mkBrush(col[0], col[1], col[2], 60))
        self.hist.region.setBrush(pg.mkBrush(120, 0, 0, 40) if night else pg.mkBrush(60, 110, 200, 40))
        for ln in self.hist.region.lines:
            ln.setPen(pg.mkPen(col, width=1.5))
        self.glw.setBackground("#050000" if night else "#0b0c0e")
        self.star_marks.setPen(pg.mkPen((200, 30, 30) if night else (255, 210, 60), width=1.2))
        # the overlay takes the theme's accent (red-only in night mode)
        self.set_overlay_color(colors["accent"] if colors else ((200, 30, 30) if night else (91, 155, 230)))

    def set_overlay_color(self, color):
        """Colour of the solution overlay (a theme colour: red in night mode)."""
        c = QtGui.QColor(*color) if isinstance(color, tuple) else QtGui.QColor(color)
        self._overlay_color = (c.red(), c.green(), c.blue())
        self.wcs_lines.setPen(pg.mkPen(self._overlay_color, width=1.5))
        for t in (self.wcs_label, self.wcs_n, self.wcs_e):
            t.setColor(self._overlay_color)

    def set_solution(self, solution):
        """Show a plate solution (solver.Solution) of the image on screen: centre RA/Dec and
        north/east arrows. It stays while frames of the same size follow (the camera did not
        rotate); clear_solution() removes it, e.g. when the mount slews."""
        self._solution = solution
        if solution is not None:
            self._layout_overlay(solution)
        self._draw_overlay()

    def clear_solution(self):
        self._solution = None
        self._draw_overlay()

    def set_overlay_enabled(self, on):
        self.overlay_enabled = on
        self._draw_overlay()

    @property
    def overlay_visible(self):
        return self.wcs_lines.isVisible()

    def _draw_overlay(self):
        """Show the overlay if it belongs to an image of the size on screen (cheap: per frame)."""
        sol = self._solution
        show = bool(self.overlay_enabled and sol is not None and self._image is not None
                    and tuple(self._image.shape[:2]) == tuple(sol.shape))
        for it in self._wcs_items:
            it.setVisible(show)

    def _layout_overlay(self, sol):
        """Overlay geometry in image pixels: arrows towards north and east from the centre."""
        h, w = sol.shape
        cx, cy = (w - 1) / 2, (h - 1) / 2
        L = 0.15 * min(w, h)
        step = 0.1 * min(sol.width_deg, sol.height_deg)
        wcs = sol.wcs()
        dec_n = sol.dec + step if sol.dec + step <= 90 else sol.dec - step
        sign_n = 1.0 if sol.dec + step <= 90 else -1.0
        cos_d = max(np.cos(np.radians(sol.dec)), 1e-6)
        (xn, yn), (xe, ye) = wcs.all_world2pix([[sol.ra, dec_n], [sol.ra + step / cos_d, sol.dec]], 0)
        pts = []
        for (px, py), sign, label in (((xn, yn), sign_n, self.wcs_n), ((xe, ye), 1.0, self.wcs_e)):
            v = np.array([px - cx, py - cy]) * sign
            v = v / (np.hypot(*v) or 1.0) * L
            tip = np.array([cx, cy]) + v
            back, side = -0.12 * v, np.array([-v[1], v[0]]) * 0.06
            pts += [(cx, cy), tuple(tip), tuple(tip), tuple(tip + back + side), tuple(tip), tuple(tip + back - side)]
            label.setPos(*(np.array([cx, cy]) + v * 1.12))
        m = 0.02 * min(w, h)                     # centre cross
        pts += [(cx - m, cy), (cx + m, cy), (cx, cy - m), (cx, cy + m)]
        xs, ys = zip(*pts)
        self.wcs_lines.setData(xs, ys)
        self.wcs_label.setText(f"{astro.hms(sol.ra)} {astro.dms(sol.dec)}  rot {sol.rotation_deg:.1f}°"
                               f"{' (mirrored)' if sol.flipped else ''}  {sol.scale_arcsec:.2f}\"/px")
        self.wcs_label.setPos(cx + m, cy - m)

    def set_crosshair(self, on):
        for ln in (self.cross_h, self.cross_v):
            ln.setVisible(on)
        self._place_crosshair()

    def fit(self):
        self._auto_fit = True
        if self._image is not None:
            h, w = self._image.shape[:2]
            self.vb.setRange(QtCore.QRectF(0, 0, w, h), padding=0.01)

    def zoom_1to1(self):
        if self._image is None:
            return
        self._auto_fit = False
        h, w = self._image.shape[:2]
        vw, vh = self.vb.width(), self.vb.height()
        c = self.vb.viewRect().center()
        self.vb.setRange(QtCore.QRectF(c.x() - vw / 2, c.y() - vh / 2, vw, vh), padding=0)

    @property
    def image(self):
        return self._image

    @property
    def frame(self):
        """The qhy178 Frame of the image on screen, or None (e.g. an opened file)."""
        return self._frame

    @property
    def binning(self):
        """Binning of the image on screen: its Frame's, else the one it was shown with (None: unknown)."""
        return self._frame.settings.bin if self._frame is not None else self._binning

    # --- drawing -----------------------------------------------------------------------------
    def _apply_lut(self):
        if self.stretch == "Auto STF":
            if self._image is not None:
                self._set_levels(self._image)   # the STF LUT depends on the image
            return
        lut = asinh_lut(red=self.night) if self.stretch == "Auto asinh" else linear_lut(red=self.night)
        self.img.setLookupTable(lut)

    def _set_levels(self, image):
        full = 255.0 if image.dtype == np.uint8 else 65535.0
        if self.stretch == "Auto STF":
            lo, m = stf_params(image, full)
            hi = full
            # a long LUT: the background sits in the first per mille of the range on 16-bit data
            self.img.setLookupTable(stf_lut(m, 65536 if full > 255 else 256, red=self.night))
        else:
            lo, hi = auto_levels(image, 0.5 if self.stretch == "Auto asinh" else 0.1, 99.95)
        self._setting_levels = True
        self.img.setLevels((lo, hi))
        self.hist.setLevels(lo, hi)
        # show the histogram around the interesting part, not the whole 16-bit range
        top = float(np.percentile(image[::8, ::8], 99.9))
        self.hist.setHistogramRange(max(0.0, lo - 0.05 * (top - lo)), max(top * 1.1, lo + 10), padding=0)
        self._setting_levels = False

    def _levels_dragged(self):
        if not getattr(self, "_setting_levels", False) and self.stretch != "Manual":
            self.stretch = "Manual"      # the user took over

    def _draw_pending(self):
        if self._pending is None:
            return
        image, frame, binning = self._pending
        self._pending = None
        first = self._image is None or self._image.shape != image.shape
        self._image, self._frame, self._binning = image, frame, binning
        if self.stretch == "Manual" and not first:
            self.img.setImage(image, autoLevels=False)
        else:
            self.img.setImage(image, autoLevels=False)
            self._set_levels(image)
        if first or self._fitted_shape != image.shape:
            self._fitted_shape = image.shape
            self.fit()
            self.star_marks.clear()
        self._place_crosshair()
        self._draw_overlay()
        if self.analyse and not self._analysing:
            self._analysing = True
            run_async(_measure, image, on_done=self._stars_done, on_error=self._stars_failed)

    def _place_crosshair(self):
        if self._image is not None:
            h, w = self._image.shape[:2]
            self.cross_h.setPos(h / 2)
            self.cross_v.setPos(w / 2)

    def _stars_done(self, result):
        self._analysing = False
        shape, stars = result
        if self._image is None or self._image.shape != shape:
            return
        self.star_marks.setData([s.x for s in stars], [s.y for s in stars])
        self.stars_measured.emit(stars)

    def _stars_failed(self, e):
        self._analysing = False

    def _mouse_moved(self, pos):
        if self._image is None or not self.vb.sceneBoundingRect().contains(pos):
            self.hovered.emit(None)
            return
        p = self.vb.mapSceneToView(pos)
        x, y = int(np.floor(p.x())), int(np.floor(p.y()))
        h, w = self._image.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            self.hovered.emit((x, y, self._image[y, x].item()))
        else:
            self.hovered.emit(None)


def _measure(image):
    """Star measurement for the overlay (worker thread)."""
    # calibrated (float) frames: analysis.full_scale() only knows the camera's integer types
    sat = analysis.saturation_level(image.dtype) if image.dtype.kind in "ui" else None
    stars = analysis.measure_field(image, n=12, saturation=sat)
    return image.shape, stars
