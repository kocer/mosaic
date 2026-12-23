"""Mount panel: connect, position, goto/sync by coordinates, stop, time/site upload, and plate
solving: solve & sync, centre on target (core.pointing.Pointing) with progress and abort. While a
mosaic runs it owns the mount and Pointing: everything but STOP is disabled (the Mosaic panel
pauses or aborts the run)."""
from __future__ import annotations

import datetime as _dt
import glob
import os
import re

from PyQt6 import QtCore, QtWidgets

from ...core import astro, catalog
from ...core import solver as solver_mod
from ...core.pointing import PointingBusy
from ..bridge import run_async
from .camera import ExposureEdit

_SEX = re.compile(r"^\s*([+-]?)\s*(\d+(?:\.\d*)?)(?:[\s:hd°*]+(\d+(?:\.\d*)?))?(?:[\s:m'′]+(\d+(?:\.\d*)?))?[\s\"s″]*$")


def parse_sexagesimal(text: str) -> float:
    """'05 35 17.3', '5:35:17', '5h35m17s', '-5 23 28', '83.82' -> float (in the input's unit)."""
    m = _SEX.match(text)
    if not m:
        raise ValueError(f"cannot read {text!r}")
    sign = -1.0 if m.group(1) == "-" else 1.0
    a, b, c = (float(g) if g else 0.0 for g in m.group(2, 3, 4))
    return sign * (a + b / 60 + c / 3600)


def serial_ports():
    if os.name == "nt":
        return [f"COM{i}" for i in range(1, 21)]
    byid = sorted(glob.glob("/dev/serial/by-id/*"))
    return byid + sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))


class MountPanel(QtWidgets.QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.mount = ctx.mount
        self.port = QtWidgets.QComboBox()
        self.port.setEditable(True)
        self.port.addItems(serial_ports())
        self.port.addItem("Simulated mount")
        refresh = QtWidgets.QPushButton("↻")
        refresh.setFixedWidth(28)
        refresh.setToolTip("rescan serial ports")
        refresh.clicked.connect(self._rescan)
        self.connect_btn = QtWidgets.QPushButton("Connect")
        self.connect_btn.setObjectName("primary")
        self.connect_btn.clicked.connect(self.toggle_connect)
        self.status = QtWidgets.QLabel("not connected")
        self.status.setObjectName("value")
        self.status.setWordWrap(True)

        self.pos_ra = QtWidgets.QLabel("-")
        self.pos_dec = QtWidgets.QLabel("-")
        self.pos_altaz = QtWidgets.QLabel("-")
        for w in (self.pos_ra, self.pos_dec):
            w.setObjectName("value")
        self.slewing = QtWidgets.QLabel("")
        self.slewing.setObjectName("warn")

        self.find = QtWidgets.QLineEdit()
        self.find.setPlaceholderText("object: M42, NGC 7000, Pleiades ...")
        self.find.returnPressed.connect(self.find_object)
        self.find_info = QtWidgets.QLabel("")
        self.find_info.setWordWrap(True)
        names = []
        for o in catalog.load():
            if o.messier:
                names.append(o.messier)
            if o.common:
                names.extend(n.strip() for n in o.common.split(",") if n.strip())
        comp = QtWidgets.QCompleter(sorted(set(names), key=str.lower), self)
        comp.setCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseInsensitive)
        comp.setFilterMode(QtCore.Qt.MatchFlag.MatchContains)
        comp.activated.connect(lambda _: self.find_object())
        self.find.setCompleter(comp)
        self.ra_in = QtWidgets.QLineEdit()
        self.ra_in.setPlaceholderText("RA  05 35 17.3  or  83.82 (deg), J2000")
        self.dec_in = QtWidgets.QLineEdit()
        self.dec_in.setPlaceholderText("Dec  -05 23 28")
        self.goto_btn = QtWidgets.QPushButton("Goto")
        self.goto_btn.clicked.connect(self.goto)
        self.sync_btn = QtWidgets.QPushButton("Sync")
        self.sync_btn.setToolTip("tell the mount it is pointing at these coordinates")
        self.sync_btn.clicked.connect(self.sync)
        self.stop_btn = QtWidgets.QPushButton("STOP")
        self.stop_btn.clicked.connect(self.stop)
        self.time_btn = QtWidgets.QPushButton("Send time and site")
        self.time_btn.setToolTip("upload this computer's time, date and the profile's site to the hand box")
        self.time_btn.clicked.connect(self.send_time)

        self.pointing = ctx.pointing
        self.solver_choice = QtWidgets.QComboBox()
        self.solver_choice.addItems(solver_mod.BACKENDS)
        self.solver_choice.setToolTip("plate solver: astrometry.net (solve-field), the built-in quad solver, "
                                      "or the built-in one first and astrometry.net if it fails")
        backend = getattr(ctx.solver, "backend", None)
        if backend in solver_mod.BACKENDS:
            self.solver_choice.setCurrentText(backend)
        self.solver_choice.currentTextChanged.connect(self.set_solver_backend)
        self.solver_state = QtWidgets.QLabel("")
        self.solver_state.setWordWrap(True)
        self.solve_exposure = ExposureEdit()
        self.solve_exposure.setValue(2.0)
        self.solve_exposure.setToolTip("exposure of the frames taken for plate solving (doubled after a failed solve)")
        self.tolerance = QtWidgets.QDoubleSpinBox()
        self.tolerance.setRange(1, 3600)
        self.tolerance.setDecimals(0)
        self.tolerance.setSuffix(" \"")
        self.tolerance.setValue(30)
        self.tolerance.setToolTip("centring stops once the target is this close to the sensor centre")
        self.solve_sync_btn = QtWidgets.QPushButton("Solve && sync")
        self.solve_sync_btn.setToolTip("take a frame, plate-solve it and sync the mount to the result")
        self.solve_sync_btn.clicked.connect(self.solve_and_sync)
        self.center_btn = QtWidgets.QPushButton("Center on target")
        self.center_btn.setToolTip("goto, solve, correct and repeat until the target coordinates are centred")
        self.center_btn.clicked.connect(self.center)
        self.abort_btn = QtWidgets.QPushButton("Abort")
        self.abort_btn.clicked.connect(lambda: run_async(self.pointing.abort))
        self.solve_progress = QtWidgets.QProgressBar()
        self.solve_progress.setTextVisible(True)
        self.solve_progress.setFormat("")
        self.solve_info = QtWidgets.QLabel("")
        self.solve_info.setWordWrap(True)
        self._camera_connected = ctx.device.connected
        self._camera_owner = ctx.device.owner   # camera.owner: a sequence's camera cannot centre
        self._mosaic = False                    # a mosaic runs (mosaic.state)

        conn = QtWidgets.QGroupBox("Connection")
        cl = QtWidgets.QGridLayout(conn)
        cl.addWidget(self.port, 0, 0)
        cl.addWidget(refresh, 0, 1)
        cl.addWidget(self.connect_btn, 0, 2)
        cl.addWidget(self.status, 1, 0, 1, 3)
        pos = QtWidgets.QGroupBox("Position (J2000)")
        pl = QtWidgets.QFormLayout(pos)
        pl.addRow("RA", self.pos_ra)
        pl.addRow("Dec", self.pos_dec)
        pl.addRow("Alt / Az", self.pos_altaz)
        pl.addRow("", self.slewing)
        tgt = QtWidgets.QGroupBox("Target")
        tl = QtWidgets.QGridLayout(tgt)
        tl.addWidget(self.find, 0, 0, 1, 2)
        tl.addWidget(self.find_info, 1, 0, 1, 2)
        tl.addWidget(self.ra_in, 2, 0, 1, 2)
        tl.addWidget(self.dec_in, 3, 0, 1, 2)
        tl.addWidget(self.goto_btn, 4, 0)
        tl.addWidget(self.sync_btn, 4, 1)
        ps = QtWidgets.QGroupBox("Plate solving")
        sl = QtWidgets.QGridLayout(ps)
        sl.addWidget(QtWidgets.QLabel("Solver"), 0, 0)
        sl.addWidget(self.solver_choice, 0, 1)
        sl.addWidget(self.solver_state, 1, 0, 1, 2)
        sl.addWidget(QtWidgets.QLabel("Exposure"), 2, 0)
        sl.addWidget(self.solve_exposure, 2, 1)
        sl.addWidget(QtWidgets.QLabel("Tolerance"), 3, 0)
        sl.addWidget(self.tolerance, 3, 1)
        sl.addWidget(self.solve_sync_btn, 4, 0)
        sl.addWidget(self.center_btn, 4, 1)
        sl.addWidget(self.solve_progress, 5, 0)
        sl.addWidget(self.abort_btn, 5, 1)
        sl.addWidget(self.solve_info, 6, 0, 1, 2)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(conn)
        lay.addWidget(pos)
        lay.addWidget(tgt)
        lay.addWidget(ps)
        lay.addWidget(self.stop_btn)
        lay.addWidget(self.time_btn)
        lay.addStretch()
        ctx.bridge.event.connect(self.on_event)
        self._set_connected(False)
        self._show_solver_state()

    def _rescan(self):
        cur = self.port.currentText()
        self.port.clear()
        self.port.addItems(serial_ports())
        self.port.addItem("Simulated mount")
        self.port.setCurrentText(cur)

    def _set_connected(self, on):
        self.connect_btn.setText("Disconnect" if on else "Connect")
        self._update_mount_buttons()
        self._update_solve_buttons()
        if not on:
            for w in (self.pos_ra, self.pos_dec, self.pos_altaz):
                w.setText("-")
            self.slewing.setText("")

    def _update_mount_buttons(self):
        on = self.mount.connected
        self.connect_btn.setEnabled(not self._mosaic)
        self.port.setEnabled(not on and not self._mosaic)
        for w in (self.goto_btn, self.sync_btn, self.time_btn):
            w.setEnabled(on and not self._mosaic)
        self.stop_btn.setEnabled(on)            # always: it is the emergency stop

    def toggle_connect(self):
        self.connect_btn.setEnabled(False)
        if self.mount.connected:
            run_async(self.mount.disconnect, on_error=lambda e: self.ctx.error(f"mount: {e}"))
            return
        sim = self.port.currentText() == "Simulated mount"
        self.status.setText("connecting...")
        run_async(self.mount.connect, None if sim else self.port.currentText(), sim=sim,
                  on_error=self._failed)

    def _failed(self, e):
        self.status.setText("not connected")
        self._set_connected(False)
        self.ctx.error(f"mount: {e}")

    def _target(self):
        ra = parse_sexagesimal(self.ra_in.text())
        dec = parse_sexagesimal(self.dec_in.text())
        t = self.ra_in.text().strip()
        if any(c in t for c in ": hms"):
            ra *= 15.0                    # sexagesimal RA is in hours; a plain number is degrees
        if not 0 <= ra < 360 or not -90 <= dec <= 90:
            raise ValueError("coordinates out of range")
        return ra, dec

    MIN_ALT_DEG = 15.0

    def _horizon_ok(self, ra, dec, what):
        """Altitude check before moving the mount (needs the site in the profile). Below the
        horizon: ask; low: warn in the log. Returns False if the user declined."""
        p = self.ctx.profile
        if p.site_lat_deg is None or p.site_lon_deg is None:
            return True
        now = _dt.datetime.now(_dt.timezone.utc)
        alt, az = astro.altaz(*astro.j2000_to_jnow(ra, dec, now), now, p.site_lat_deg, p.site_lon_deg)
        if alt < 0:
            r = QtWidgets.QMessageBox.question(
                self, what, f"The target is {-alt:.0f}\u00b0 below the horizon (azimuth {az:.0f}\u00b0). "
                            f"{what} anyway?")
            return r == QtWidgets.QMessageBox.StandardButton.Yes
        if alt < self.MIN_ALT_DEG:
            self.ctx.bus.log(f"target is low: altitude {alt:.0f}\u00b0 (seeing and extinction will suffer)", "warning")
        return True

    def find_object(self):
        o = catalog.lookup(self.find.text())
        if o is None:
            hits = catalog.search(self.find.text(), limit=5)
            self.find_info.setText("not found" + (": did you mean " + ", ".join(h.label for h in hits) if hits else ""))
            return
        self.ra_in.setText(astro.hms(o.ra).replace("h", " ").replace("m", " ").rstrip("s"))
        self.dec_in.setText(astro.dms(o.dec).replace("\u00b0", " ").replace("'", " ").rstrip('"'))
        size = f", {o.maj:g}'" if o.maj else ""
        mag = f", mag {o.mag:g}" if o.mag is not None else ""
        alt = ""
        p = self.ctx.profile
        if p.site_lat_deg is not None and p.site_lon_deg is not None:
            now = _dt.datetime.now(_dt.timezone.utc)
            a, _ = astro.altaz(*astro.j2000_to_jnow(o.ra, o.dec, now), now, p.site_lat_deg, p.site_lon_deg)
            alt = f", altitude now {a:+.0f}\u00b0"
        self.find_info.setText(f"{o.label} ({o.type_name}{mag}{size}{alt})")
        self.ctx.target_name = o.messier or o.name

    def goto(self):
        try:
            ra, dec = self._target()
        except ValueError as e:
            self.ctx.error(str(e))
            return
        if not self._horizon_ok(ra, dec, "Goto"):
            return
        run_async(self.mount.goto, ra, dec, on_error=lambda e: self.ctx.error(f"goto: {e}"))

    def sync(self):
        try:
            ra, dec = self._target()
        except ValueError as e:
            self.ctx.error(str(e))
            return
        if QtWidgets.QMessageBox.question(self, "Sync", f"Tell the mount it points at {astro.hms(ra)} {astro.dms(dec)}?") \
                == QtWidgets.QMessageBox.StandardButton.Yes:
            run_async(self.mount.sync, ra, dec, on_error=lambda e: self.ctx.error(f"sync: {e}"))

    def stop(self):
        if self.mount.connected:
            run_async(self.mount.stop, on_error=lambda e: self.ctx.error(f"stop: {e}"))

    def send_time(self):
        p = self.ctx.profile
        run_async(self.mount.set_time_and_site, p.site_lat_deg, p.site_lon_deg,
                  on_error=lambda e: self.ctx.error(f"time/site: {e}"))

    # --- plate solving -------------------------------------------------------------------------
    def set_solver_backend(self, name):
        """Switch the app's solver (the next solve uses it) and remember the choice."""
        try:
            self.ctx.solver.set_backend(name)
            solver_mod.save_backend(name)
        except (OSError, ValueError) as e:
            self.ctx.error(f"solver: {e}")
        self._show_solver_state()

    def _show_solver_state(self):
        """Warn (theme colour "warn") when the chosen backend cannot solve: no index, no solve-field."""
        why = self.ctx.solver.why_unavailable() if hasattr(self.ctx.solver, "why_unavailable") else ""
        self.solver_state.setText(why)
        self.solver_state.setVisible(bool(why))
        self.solver_state.setObjectName("warn" if why else "")
        self.solver_state.style().unpolish(self.solver_state)
        self.solver_state.style().polish(self.solver_state)

    def _update_solve_buttons(self):
        busy = self.pointing.busy
        camera_free = self._camera_owner in (None, self.ctx.device.LIVE)
        ready = self.mount.connected and self._camera_connected and camera_free and not busy and not self._mosaic
        self.solve_sync_btn.setEnabled(ready)
        self.center_btn.setEnabled(ready)
        self.abort_btn.setEnabled(busy and not self._mosaic)      # the mosaic's centring: Mosaic panel
        self.solver_choice.setEnabled(not busy and not self._mosaic)
        need = "" if self.mount.connected and self._camera_connected else "needs the mount and the camera connected"
        for w in (self.solve_sync_btn, self.center_btn):
            w.setStatusTip(need)

    def solve_and_sync(self):
        self._start_solving("solving...")
        run_async(self.pointing.solve_and_sync, exposure_s=self.solve_exposure.value(), on_error=self._solve_error)

    def center(self):
        try:
            ra, dec = self._target()
        except ValueError as e:
            self.ctx.error(str(e))
            return
        if not self._horizon_ok(ra, dec, "Center"):
            return
        self._start_solving(f"centring on {astro.hms(ra)} {astro.dms(dec)}...")
        self.solve_progress.setRange(0, 5)
        run_async(self.pointing.center, ra, dec, tolerance_arcsec=self.tolerance.value(), max_iterations=5,
                  exposure_s=self.solve_exposure.value(), on_error=self._solve_error)

    def _start_solving(self, text):
        self._set_info_style("")
        self.solve_info.setText(text)
        self.solve_progress.setRange(0, 0)          # busy until the first progress event
        self.solve_progress.setFormat("")

    def _set_info_style(self, name):
        """Object name "warn" colours the label through the theme's stylesheet."""
        self.solve_info.setObjectName(name)
        self.solve_info.style().unpolish(self.solve_info)
        self.solve_info.style().polish(self.solve_info)

    def _solve_error(self, e):
        # failures inside an operation arrive as pointing.finished; this is for refusals (busy, ...)
        if isinstance(e, PointingBusy):
            self.ctx.error(f"plate solving: {e}")

    def _pointing_event(self, topic, data):
        if topic == "pointing.state":
            self._update_solve_buttons()
        elif topic == "pointing.progress":
            it, n = data["iteration"], data["max_iterations"]
            parts = []
            if it:
                self.solve_progress.setRange(0, n)
                self.solve_progress.setValue(it - (0 if data["stage"] == "solved" else 1))
                self.solve_progress.setFormat(f"{it}/{n}")
                parts.append(f"iteration {it}/{n}")
            parts.append(data["stage"] + (f" {data['exposure_s']:g} s" if data["stage"] == "exposing" else ""))
            if data["residual_arcsec"] is not None:
                parts.append(f"off by {_arcsec(data['residual_arcsec'])}")
            if data["rotation_deg"] is not None:
                parts.append(f"rotation {data['rotation_deg']:.1f}°")
            self.solve_info.setText(", ".join(parts))
        elif topic == "pointing.solve_failed":
            nxt = data["retry_exposure_s"]
            self.solve_info.setText(f"no solution at {data['exposure_s']:g} s" + (f"; retrying at {nxt:g} s" if nxt else ""))
        elif topic == "pointing.finished" and data["operation"] in ("center", "sync"):
            self.solve_progress.setRange(0, 1)
            self.solve_progress.setValue(1 if data["success"] else 0)
            self.solve_progress.setFormat("done" if data["success"] else ("aborted" if data["aborted"] else "failed"))
            text = data["message"]
            if data["rotation_deg"] is not None:
                text += f"; field rotation {data['rotation_deg']:.1f}°"
            self.solve_info.setText(text)
            self._set_info_style("" if data["success"] or data["aborted"] else "warn")

    def on_event(self, topic, data):
        if topic.startswith("pointing."):
            self._pointing_event(topic, data)
            return
        if topic == "mosaic.state":
            self._mosaic = data["state"] != "idle"
            self._update_mount_buttons()
            self._update_solve_buttons()
            return
        if topic in ("camera.connected", "camera.disconnected"):
            self._camera_connected = topic == "camera.connected"
            if not self._camera_connected:
                self._camera_owner = None
            self._update_solve_buttons()
            return
        if topic == "camera.owner":
            self._camera_owner = data["owner"]
            self._update_solve_buttons()
            return
        if topic == "mount.connected":
            i = data["info"]
            self.status.setText(f"{i['product']} {i['firmware']} ({i['mode']})" + ("  [sim]" if i.get("sim") else ""))
            self._set_connected(True)
        elif topic == "mount.disconnected":
            self.status.setText("not connected")
            self._set_connected(False)
        elif topic == "mount.position":
            self.pos_ra.setText(astro.hms(data["ra"]))
            self.pos_dec.setText(astro.dms(data["dec"]))
            self.slewing.setText("slewing..." if data["slewing"] else "")
            p = self.ctx.profile
            if p.site_lat_deg is not None and p.site_lon_deg is not None:
                alt, az = astro.altaz(data["ra_jnow"], data["dec_jnow"], _dt.datetime.now(_dt.timezone.utc),
                                      p.site_lat_deg, p.site_lon_deg)
                self.pos_altaz.setText(f"{alt:+.1f}° / {az:.1f}°")
            else:
                self.pos_altaz.setText("set the site in Equipment and site")


def _arcsec(v):
    return f"{v / 60:.1f}'" if v >= 60 else f"{v:.1f}\""
