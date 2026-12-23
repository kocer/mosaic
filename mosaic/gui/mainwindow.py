"""Main window: viewer in the centre, dockable panels, menus, status bar."""
from __future__ import annotations

import time

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from .. import __version__
from ..core.assembly import AssemblyRunner
from ..core.calibration import Library, LiveCalibration, MasterBuilder, StepTracker
from ..core.camera import CameraDevice
from ..core.events import Bus
from ..core.guiding import Guider
from ..core.mount import MountDevice, SimLX200Port
from ..core.pointing import Pointing, PointingBusy
from ..core.library import Library as SessionLibrary
from ..core.livestack import LiveStacker
from ..core.mosaicrun import MosaicRunner
from ..core.planetary import PlanetaryRunner
from ..core.planetcapture import PlanetaryRecorder
from ..core.profile import Profile
from ..core.sequence import Sequencer
from ..core.skysim import Optics
from ..core.solver import SelectableSolver, load_backend
from ..core.stacking import StackRunner
from ..core.storage import Storage
from . import theme
from .bridge import QtBridge, run_async
from .panels.assembly import AssemblyPanel
from .panels.calibration import CalibrationPanel
from .panels.camera import CameraPanel
from .panels.guiding import GuidingPanel
from .panels.log import LogPanel
from .panels.mosaic import MosaicPanel
from .panels.mount import MountPanel
from .panels.planetary import PlanetaryPanel
from .panels.sequence import SequencePanel
from .panels.sessions import SessionsPanel
from .panels.stack import StackPanel
from .viewer import STRETCHES, Viewer
from .workspaces import CAPTURE, PLAN, PROCESS, WORKSPACES, PanelScroll, Workspaces, guard_wheel


class Context:
    """Everything the panels share."""

    def __init__(self, app, transport_factory=None):
        self.app = app
        self.bus = Bus()
        self.bridge = QtBridge(self.bus)
        self.profile = Profile.load()
        self.device = CameraDevice(self.bus, transport_factory=transport_factory)
        # the simulated mount and the sky simulator share one telescope: the camera sees the
        # sky where the simulated mount really points (its pointing model is off on purpose)
        self.sim_mount_options = dict(pointing_error_deg=(0.5, -0.3), slew_noise_arcsec=5.0,
                                      drift_arcsec_min=(1.0, 0.5), pe_arcsec=6.0, pe_period_s=480.0,
                                      dec_backlash_arcsec=6.0)
        self.sky_sim_options = {}            # extra SkySimTransport arguments (tests: time_scale)
        self.sky_optics = Optics(focal_length_mm=400.0, rotation_deg=15.0)   # the simulated telescope
        self._sim_mount = None
        self._sky_catalogue = None
        self.mount = MountDevice(self.bus, sim_port_factory=self.sim_mount)
        self.solver = SelectableSolver(load_backend())    # backend chosen in the Mount panel
        self.pointing = Pointing(self.bus, self.device, self.mount, self.solver, self.profile)
        self.storage = Storage(self.profile)
        self.sequencer = Sequencer(self.bus, self.device, self.storage)
        self.mosaic_runner = MosaicRunner(self.bus, self.pointing, self.sequencer)
        self.calib_library = Library(lambda: self.profile.storage_root)
        self.calib_builder = MasterBuilder(self.bus, self.calib_library)
        self.step_tracker = StepTracker(self.bus)
        self.live_calibration = LiveCalibration(self.bus, self.calib_library)
        self.library = SessionLibrary(bus=self.bus)     # root: set by the Sessions panel from the profile
        self.library.attach()
        self.stacker = StackRunner(self.bus, self.calib_library, self.library)
        self.live_stacker = LiveStacker(self.bus, self.calib_library)
        self.assembler = AssemblyRunner(self.bus, self.solver)
        self.planetary = PlanetaryRunner(self.bus)
        self.planet_recorder = PlanetaryRecorder(self.bus, self.device, self.profile)
        self.guider = Guider(self.bus, self.device, self.mount, self.sequencer, self.profile)
        self.colors = theme.apply(app)
        self.camera_panel = None
        self.window = None

    def sim_mount(self) -> SimLX200Port:
        if self._sim_mount is None:
            self._sim_mount = SimLX200Port(**self.sim_mount_options)
        return self._sim_mount

    def sky_catalogue(self):
        if self._sky_catalogue is None:
            from ..core.skysim import StarCatalogue
            self._sky_catalogue = StarCatalogue(self.solver.index_dir)
        return self._sky_catalogue

    def make_sky_transport(self):
        """A camera transport showing the catalogue sky at the simulated mount's true pointing."""
        from ..core.skysim import SkySimTransport
        return SkySimTransport(self.sim_mount(), self.sky_optics, catalogue=self.sky_catalogue(),
                               **self.sky_sim_options)

    def error(self, message):
        self.bus.log(message, "error")
        if self.window is not None:
            self.window.statusBar().showMessage(message, 8000)


class ProfileDialog(QtWidgets.QDialog):
    def __init__(self, profile: Profile, parent=None, solved=None):
        super().__init__(parent)
        self.setWindowTitle("Equipment and site")
        self.p = profile
        self.solved = solved
        f = QtWidgets.QFormLayout(self)

        def dspin(lo, hi, val, dec=1, suffix=""):
            w = QtWidgets.QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setDecimals(dec)
            w.setSuffix(suffix)
            w.setValue(val)
            return w
        self.telescope = QtWidgets.QLineEdit(profile.telescope)
        self.focal = dspin(0, 20000, profile.focal_length_mm, 0, " mm")
        self.focal.setSpecialValueText("unknown")
        self.aperture = dspin(0, 2000, profile.aperture_mm, 0, " mm")
        self.aperture.setSpecialValueText("unknown")
        self.observer = QtWidgets.QLineEdit(profile.observer)
        self.lat = dspin(-90, 90, profile.site_lat_deg or 0, 5, " deg")
        self.lon = dspin(-180, 180, profile.site_lon_deg or 0, 5, " deg")
        self.root = QtWidgets.QLineEdit(profile.storage_root)
        browse = QtWidgets.QPushButton("...")
        browse.clicked.connect(self._browse)
        rrow = QtWidgets.QHBoxLayout()
        rrow.addWidget(self.root)
        rrow.addWidget(browse)
        self.template = QtWidgets.QLineEdit(profile.name_template)
        self.template.setToolTip("fields: {target} {type} {exposure} {gain} {offset} {bits} {bin} {date} {time} {seq}")
        self.scale = QtWidgets.QLabel()
        self.focal.valueChanged.connect(self._update_scale)
        f.addRow("Telescope", self.telescope)
        f.addRow("Focal length", self.focal)
        f.addRow("Aperture", self.aperture)
        f.addRow("Image scale", self.scale)
        self.use_solved_btn = None
        if solved is not None and solved.binning:     # the binning of an image may be unknown
            fl = self.solved_focal_length()
            self.use_solved_btn = QtWidgets.QPushButton(f"Use the solved scale as focal length ({fl:.0f} mm)")
            self.use_solved_btn.setToolTip(f'last plate solution: {solved.solution.scale_arcsec:.3f}"/px at '
                                           f"bin {solved.binning}x{solved.binning}, {profile.pixel_um:g} um pixels")
            self.use_solved_btn.clicked.connect(lambda: self.focal.setValue(round(self.solved_focal_length())))
            f.addRow("", self.use_solved_btn)
        f.addRow("Observer", self.observer)
        f.addRow("Latitude (N+)", self.lat)
        f.addRow("Longitude (E+)", self.lon)
        f.addRow("Save frames in", rrow)
        f.addRow("File names", self.template)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok |
                                        QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self._update_scale()

    def solved_focal_length(self):
        s = self.solved
        return 206.264806 * self.p.pixel_um * s.binning / s.solution.scale_arcsec

    def _browse(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Save frames in", self.root.text())
        if d:
            self.root.setText(d)

    def _update_scale(self):
        fl = self.focal.value()
        if fl > 0:
            sc = 206.264806 * self.p.pixel_um / fl
            self.scale.setText(f'{sc:.2f}"/px, field {3056 * sc / 60:.1f}\' x {2048 * sc / 60:.1f}\'')
        else:
            self.scale.setText("set the focal length")

    def accept(self):
        p = self.p
        new = Profile(**{**p.__dict__})
        new.telescope, new.focal_length_mm, new.aperture_mm = self.telescope.text(), self.focal.value(), self.aperture.value()
        new.observer, new.site_lat_deg, new.site_lon_deg = self.observer.text(), self.lat.value(), self.lon.value()
        new.storage_root, new.name_template = self.root.text(), self.template.text()
        try:
            new.validate()
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Profile", str(e))
            return
        p.__dict__.update(new.__dict__)
        p.save()
        super().accept()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, ctx: Context):
        super().__init__()
        self.ctx = ctx
        ctx.window = self
        self.setWindowTitle(f"mosaic {__version__}")
        self.settings = QtCore.QSettings("mosaic", "mosaic")
        self._fps_times = []
        self._shown = False

        self.viewer = Viewer()
        self.viewer.set_overlay_color(ctx.colors["accent"])
        self.viewer.hovered.connect(self._hovered)
        self.viewer.stars_measured.connect(self._stars)

        self.camera_panel = CameraPanel(ctx)
        ctx.camera_panel = self.camera_panel
        self.sequence_panel = SequencePanel(ctx)
        self.log_panel = LogPanel(ctx)
        self.mount_panel = MountPanel(ctx)
        self.calibration_panel = CalibrationPanel(ctx)
        self.sessions_panel = SessionsPanel(ctx)
        self.stack_panel = StackPanel(ctx)
        self.mosaic_panel = MosaicPanel(ctx)
        self.assembly_panel = AssemblyPanel(ctx)
        self.planetary_panel = PlanetaryPanel(ctx)
        self.guiding_panel = GuidingPanel(ctx)
        self.docks = {}
        for title, panel in (("Camera", self.camera_panel), ("Mount", self.mount_panel),
                             ("Guiding", self.guiding_panel), ("Sequence", self.sequence_panel),
                             ("Sessions", self.sessions_panel), ("Calibration", self.calibration_panel),
                             ("Stack", self.stack_panel), ("Mosaic", self.mosaic_panel),
                             ("Mosaic assembly", self.assembly_panel),
                             ("Planetary", self.planetary_panel), ("Log", self.log_panel)):
            self._dock(title, panel)
        # the sky map fills the centre in Plan; everywhere else the image does
        self.centre = QtWidgets.QStackedWidget()
        self.centre.addWidget(self.viewer)
        self.centre.addWidget(self.mosaic_panel.map)
        self.setCentralWidget(self.centre)
        self.workspaces = Workspaces(self, self.docks, self.settings)
        self.workspaces.changed.connect(self._workspace_changed)

        self.pix_label = QtWidgets.QLabel()
        self.fps_label = QtWidgets.QLabel()
        self.star_label = QtWidgets.QLabel()
        sb = self.statusBar()
        log_btn = QtWidgets.QToolButton()
        log_btn.setDefaultAction(self.docks["Log"].toggleViewAction())
        log_btn.setAutoRaise(True)
        sb.addPermanentWidget(log_btn)
        for w in (self.star_label, self.fps_label, self.pix_label):
            sb.addPermanentWidget(w)

        self._build_toolbar()
        self._build_menus()
        ctx.bridge.event.connect(self.on_event)
        geo = self.settings.value("geometry")
        if geo is None or not self.restoreGeometry(geo):
            room = QtGui.QGuiApplication.primaryScreen().availableSize()
            self.resize(min(1500, room.width()), min(950, room.height()))
        start = self.settings.value("workspace/current")
        self.workspaces.switch(start if start in WORKSPACES else CAPTURE)
        if self.settings.value("night", False, type=bool):
            self.night_action.setChecked(True)
        ctx.bus.log(f"mosaic {__version__} ready; frames are saved under {ctx.profile.storage_root}")

    def _dock(self, title, panel):
        d = QtWidgets.QDockWidget(title, self)
        d.setObjectName(f"dock_{title}")
        guard_wheel(panel)
        d.setWidget(PanelScroll(panel))
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, d)
        self.docks[title] = d
        return d

    def _workspace_changed(self, name):
        planning = name == PLAN
        self.centre.setCurrentWidget(self.mosaic_panel.map if planning else self.viewer)
        self.view_toolbar.setVisible(not planning)      # it acts on the image

    def show_viewer(self):
        """Make the image visible (Plan shows the sky map instead)."""
        if self.workspaces.current == PLAN:
            self.workspaces.switch(PROCESS)

    def showEvent(self, e):
        super().showEvent(e)
        if not self._shown:             # dock widths only stick once the window has its real size
            self._shown = True
            if self.settings.value(f"workspace/{self.workspaces.current}") is None:
                QtCore.QTimer.singleShot(0, self.workspaces.resize_side)

    def _build_toolbar(self):
        ws = self.addToolBar("Workspaces")
        ws.setObjectName("toolbar_workspaces")
        ws.setMovable(False)
        ws.addWidget(self.workspaces.bar)
        for i, name in enumerate(WORKSPACES):
            QtGui.QShortcut(f"Ctrl+{i + 1}", self, activated=lambda n=name: self.workspaces.switch(n))
        tb = self.view_toolbar = self.addToolBar("View")
        tb.setObjectName("toolbar_view")
        tb.setMovable(False)
        self.stretch = QtWidgets.QComboBox()
        self.stretch.addItems(STRETCHES)
        self.stretch.currentTextChanged.connect(self.viewer.set_stretch)
        tb.addWidget(QtWidgets.QLabel(" Stretch "))
        tb.addWidget(self.stretch)
        tb.addSeparator()
        fit = tb.addAction("Fit")
        fit.setShortcut("F")
        fit.triggered.connect(self.viewer.fit)
        one = tb.addAction("1:1")
        one.setShortcut("1")
        one.triggered.connect(self.viewer.zoom_1to1)
        cross = tb.addAction("Crosshair")
        cross.setCheckable(True)
        cross.setShortcut("C")
        cross.toggled.connect(self.viewer.set_crosshair)
        stars = tb.addAction("Stars")
        stars.setCheckable(True)
        stars.setChecked(True)
        stars.toggled.connect(self._toggle_stars)
        tb.addSeparator()
        self.solve_action = tb.addAction("Solve")
        self.solve_action.setShortcut("S")
        self.solve_action.setToolTip("plate-solve the image in the viewer (S)")
        self.solve_action.triggered.connect(self.solve_view)
        self.overlay_action = tb.addAction("Solution overlay")
        self.overlay_action.setCheckable(True)
        self.overlay_action.setChecked(True)
        self.overlay_action.setToolTip("centre RA/Dec and north/east arrows of the last plate solution")
        self.overlay_action.toggled.connect(self.viewer.set_overlay_enabled)

    def _build_menus(self):
        m = self.menuBar()
        f = m.addMenu("&File")
        op = f.addAction("Open FITS...")
        op.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        op.triggered.connect(self.open_fits)
        f.addSeparator()
        q = f.addAction("Quit")
        q.setShortcut(QtGui.QKeySequence.StandardKey.Quit)
        q.triggered.connect(self.close)
        v = m.addMenu("&View")
        for d in self.docks.values():
            v.addAction(d.toggleViewAction())
        v.addSeparator()
        self.night_action = v.addAction("Night mode (red)")
        self.night_action.setCheckable(True)
        self.night_action.setShortcut("Ctrl+N")
        self.night_action.toggled.connect(self.set_night)
        rl = v.addAction("Reset layout")
        rl.triggered.connect(self.workspaces.reset)
        t = m.addMenu("&Tools")
        pr = t.addAction("Equipment and site...")
        pr.triggered.connect(self.edit_profile)
        bm = t.addAction("Build calibration master...")
        bm.triggered.connect(lambda: self.calibration_panel.build_dialog())
        st = t.addAction("Stack frames...")
        st.setToolTip("register and combine light frames (Stack panel)")
        st.triggered.connect(self.show_stack_panel)
        mo = t.addAction("Plan a mosaic...")
        mo.setToolTip("lay out and shoot a panel mosaic (Mosaic panel)")
        mo.triggered.connect(self.show_mosaic_panel)
        self.assemble_action = t.addAction("Assemble mosaic...")
        self.assemble_action.setToolTip("reproject, match and blend panel stacks into one image (Mosaic assembly panel)")
        self.assemble_action.triggered.connect(self.show_assembly_panel)
        pl = t.addAction("Planetary...")
        pl.setToolTip("record planet videos, stack them (lucky imaging), sharpen, derotate (Planetary panel)")
        pl.triggered.connect(self.show_planetary_panel)
        gu = t.addAction("Guiding...")
        gu.setToolTip("calibrate and guide with the imaging camera: drift correction, dithering (Guiding panel)")
        gu.triggered.connect(self.show_guiding_panel)
        rs = t.addAction("Rescan sessions")
        rs.setToolTip("re-read the storage folder into the Sessions panel")
        rs.triggered.connect(self.sessions_panel.rescan)
        h = m.addMenu("&Help")
        ab = h.addAction("About")
        ab.triggered.connect(lambda: QtWidgets.QMessageBox.about(
            self, "mosaic", f"mosaic {__version__}\nAstro imaging for the QHY5III178 (open qhy178 driver).\nGPL-3.0-or-later"))

    # --- actions -----------------------------------------------------------------------------
    def set_night(self, on):
        self.ctx.colors = theme.apply(self.ctx.app, night=on)
        self.viewer.set_night(on, self.ctx.colors)
        self.calibration_panel.refresh()          # status colours come from ctx.colors
        self.sessions_panel.apply_theme()
        self.mosaic_panel.apply_theme()
        self.assembly_panel.apply_theme()         # the footprint map takes ctx.colors
        self.planetary_panel.apply_theme()
        self.guiding_panel.apply_theme()
        self.settings.setValue("night", on)

    def show_stack_panel(self):
        self.workspaces.show_dock("Stack")

    def show_mosaic_panel(self):
        self.workspaces.show_dock("Mosaic")

    def show_assembly_panel(self):
        self.workspaces.show_dock("Mosaic assembly")

    def show_planetary_panel(self):
        self.workspaces.show_dock("Planetary")

    def show_guiding_panel(self):
        self.workspaces.show_dock("Guiding")

    def edit_profile(self):
        if ProfileDialog(self.ctx.profile, self, solved=self.ctx.pointing.last).exec():
            self.ctx.bus.log("equipment and site profile saved")
            self.ctx.bus.emit("calibration.library", entries=self.ctx.calib_library.entries())  # root may have moved
            self.sessions_panel.rescan()        # the storage root may have changed

    def open_fits(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open FITS", self.ctx.profile.storage_root,
                                                        "FITS (*.fits *.fit *.fts)")
        if not path:
            return
        try:
            from ..core.fitsio import read_fits
            img, hdr = read_fits(path)
        except Exception as e:
            self.ctx.error(f"cannot open {path}: {e}")
            return
        if img.dtype.kind == "f" and not np.isfinite(img).all():
            # stacks and mosaics mark uncovered pixels NaN; automatic levels need finite data
            finite = np.isfinite(img)
            img = np.where(finite, img, np.percentile(img[finite], 0.1) if finite.any() else 0).astype(img.dtype)
        self.viewer.clear_solution()
        try:
            binning = max(1, int(hdr.get("XBINNING", 1)))
        except (TypeError, ValueError):
            binning = 1
        self.show_viewer()
        self.viewer.show_frame(img, binning=binning)
        self.statusBar().showMessage(path, 5000)

    def solve_view(self):
        """Plate-solve the image on screen on a worker thread (solve-field runs as its own process,
        the built-in solver in that thread)."""
        img = self.viewer.image
        if img is None:
            self.ctx.error("nothing to solve: no image in the viewer")
            return
        frame = self.viewer.frame
        binning = self.viewer.binning           # None: unknown (no scale hint from the profile)
        self.statusBar().showMessage("solving...")
        self.solve_action.setEnabled(False)

        def failed(e):
            self.solve_action.setEnabled(True)
            if isinstance(e, PointingBusy):
                self.ctx.error(str(e))
            else:                                   # Pointing has logged it already
                self.statusBar().showMessage(f"solve failed: {e}", 8000)
        # the mount position is a hint for camera frames only: an opened file may show any sky
        run_async(self.ctx.pointing.solve_image, img, binning=binning,
                  settings=frame.settings if frame is not None else None, use_mount_hint=frame is not None,
                  on_done=lambda _: self.solve_action.setEnabled(True), on_error=failed)

    def _toggle_stars(self, on):
        self.viewer.analyse = on
        if not on:
            self.viewer.star_marks.clear()
            self.star_label.setText("")

    # --- events ------------------------------------------------------------------------------
    def on_event(self, topic, data):
        if topic == "camera.frame":
            # live frames are shown calibrated (calibration.frame) while that is switched on; sequence
            # frames give way to the live stack (stack.live) while live stacking is on
            if not (data["source"] == "live" and self.ctx.live_calibration.enabled) and \
                    not (data["source"] == "sequence" and self.ctx.live_stacker.enabled):
                self.viewer.show_frame(data["image"], data["frame"])
            now = time.monotonic()
            self._fps_times = [t for t in self._fps_times if now - t < 2] + [now]
            if len(self._fps_times) > 1:
                fps = (len(self._fps_times) - 1) / (self._fps_times[-1] - self._fps_times[0])
                f = data["frame"]
                self.fps_label.setText(f"{data['source']}  {fps:.1f} fps  exp {f.exposure_us / 1e3:.1f} ms  ")
        elif topic == "log":
            if data["level"] == "error":        # hidden by default: an error brings it up
                self.docks["Log"].show()
        elif topic == "calibration.frame":
            if self.ctx.live_calibration.enabled:
                self.viewer.show_frame(data["image"], data["frame"])
        elif topic == "stack.live":
            if self.ctx.live_stacker.enabled and data["image"] is not None:
                self.viewer.show_frame(data["image"], binning=data.get("binning"))
        elif topic == "stack.state":
            if data["state"] == "done" and data["image"] is not None:
                self.viewer.show_frame(data["image"], binning=(data.get("record") or {}).get("binning"))
        elif topic in ("camera.disconnected", "live.state") and not data.get("running", False):
            self.fps_label.setText("")
        elif topic == "pointing.solved":
            self.viewer.set_solution(data["solution"])
            self.statusBar().showMessage(f"solved: {data['solution'].describe()}", 15000)
        elif topic == "pointing.state":
            self._pointing_busy = data["busy"]
            self._update_solve_action()
        elif topic == "mosaic.state":
            self._mosaic_running = data["state"] != "idle"
            self._update_solve_action()
        elif topic == "mount.goto" or (topic == "mount.position" and data["slewing"]):
            self.viewer.clear_solution()          # the overlay no longer describes the view

    def _update_solve_action(self):
        """Solve needs Pointing; a running mosaic owns it (also between two centrings)."""
        self.solve_action.setEnabled(not getattr(self, "_pointing_busy", False)
                                     and not getattr(self, "_mosaic_running", False))

    def _hovered(self, v):
        if v is None:
            self.pix_label.setText("")
        else:
            x, y, val = v
            self.pix_label.setText(f"x {x}  y {y}  value {val}  ")

    def _stars(self, stars):
        if stars:
            hfr = float(np.median([s.hfr for s in stars]))
            self.star_label.setText(f"{len(stars)} stars, HFR {hfr:.2f} px  ")
        else:
            self.star_label.setText("no stars  ")

    def closeEvent(self, e):
        self.settings.setValue("geometry", self.saveGeometry())
        self.workspaces.save()
        try:
            self.ctx.mosaic_runner.abort()
            self.ctx.mosaic_runner.wait(10)
            self.ctx.guider.stop()                 # before the camera and the mount go away
            self.ctx.planet_recorder.stop()
            self.ctx.planet_recorder.wait(10)          # the SER is closed properly
            self.ctx.pointing.abort()
            self.ctx.pointing.wait_idle(10)        # its solve-field (and children) are gone then
            if self.ctx.sequencer.state != "idle":
                self.ctx.sequencer.abort(controller=self.ctx.sequencer.controller)
                self.ctx.sequencer.wait(10)
            self.ctx.guider.close()
            self.ctx.device.disconnect(force=True)
            self.ctx.mount.disconnect()
            self.ctx.calib_builder.cancel()
            self.ctx.calib_builder.wait(10)
            self.ctx.live_calibration.close()
            self.ctx.stacker.cancel()
            self.ctx.stacker.wait(30)
            self.ctx.assembler.cancel()
            self.ctx.assembler.wait(30)
            self.ctx.planetary.cancel()
            self.ctx.planetary.wait(30)
            self.ctx.live_stacker.close()
        finally:
            self.ctx.library.close()
            if self.ctx._sky_catalogue is not None:
                self.ctx._sky_catalogue.close()
            self.ctx.bridge.close()
        e.accept()
