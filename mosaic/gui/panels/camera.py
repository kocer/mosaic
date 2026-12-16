"""Camera panel: connect, settings, live view. Settings, live view and Disconnect are offered only
while nobody but live view owns the camera (`camera.owner`) and no mosaic runs."""
from __future__ import annotations

from PyQt6 import QtCore, QtWidgets

from qhy178.camera import centered_roi
from qhy178.protocol import GAIN_MAX, OFFSET_MAX

from ..bridge import run_async

ROI_PRESETS = [("Full 3056x2048", None), ("1024x768 centre", centered_roi(1024, 768)),
               ("640x480 centre", centered_roi(640, 480)), ("320x240 centre", centered_roi(320, 240))]


class ExposureEdit(QtWidgets.QDoubleSpinBox):
    """Exposure in seconds with a sensible step at every scale."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDecimals(4)
        self.setRange(0.0001, 3600.0)
        self.setSuffix(" s")
        self.setValue(0.1)
        self.setStepType(QtWidgets.QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        self.setKeyboardTracking(False)


class CameraPanel(QtWidgets.QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.dev = ctx.device
        self._updating = False

        self.status = QtWidgets.QLabel("not connected")
        self.status.setObjectName("value")
        self.sim = QtWidgets.QCheckBox("Simulated camera")
        self.sim_source = QtWidgets.QComboBox()
        self.sim_source.addItems(["random stars", "sky at the simulated mount"])
        self.sim_source.setToolTip("what the simulated camera sees; the sky comes from the astrometry.net index "
                                   "files where the simulated mount really points")
        why = ctx.sky_catalogue().why_unavailable()
        if why:
            self.sim_source.model().item(1).setEnabled(False)
            self.sim_source.setItemData(1, why, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.sim_source.setEnabled(False)
        self.sim.toggled.connect(lambda on: self.sim_source.setEnabled(on and not self.dev.connected))
        self.connect_btn = QtWidgets.QPushButton("Connect")
        self.connect_btn.setObjectName("primary")
        self.connect_btn.clicked.connect(self.toggle_connect)

        self.exposure = ExposureEdit()
        self.gain = QtWidgets.QSpinBox()
        self.gain.setRange(0, GAIN_MAX)
        self.offset = QtWidgets.QSpinBox()
        self.offset.setRange(0, OFFSET_MAX)
        self.bits = QtWidgets.QComboBox()
        self.bits.addItems(["16-bit", "8-bit"])
        self.binning = QtWidgets.QComboBox()
        self.binning.addItems(["1x1", "2x2", "3x3", "4x4"])
        self.roi = QtWidgets.QComboBox()
        for name, _ in ROI_PRESETS:
            self.roi.addItem(name)
        self.traffic = QtWidgets.QSpinBox()
        self.traffic.setRange(0, 60)
        self.traffic.setToolTip("USB bandwidth throttle: 0 = fastest readout")
        for w in (self.exposure, self.gain, self.offset, self.traffic):
            w.valueChanged.connect(self.push_settings)
        for w in (self.bits, self.binning, self.roi):
            w.currentIndexChanged.connect(self.push_settings)

        self.live_btn = QtWidgets.QPushButton("Live view")
        self.live_btn.setCheckable(True)
        self.live_btn.toggled.connect(self.toggle_live)

        conn = QtWidgets.QGroupBox("Connection")
        cl = QtWidgets.QVBoxLayout(conn)
        cl.addWidget(self.status)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.sim)
        row.addWidget(self.sim_source)
        row.addStretch()
        row.addWidget(self.connect_btn)
        cl.addLayout(row)

        self.settings_box = QtWidgets.QGroupBox("Settings")
        form = QtWidgets.QFormLayout(self.settings_box)
        form.addRow("Exposure", self.exposure)
        form.addRow("Gain", self.gain)
        form.addRow("Offset", self.offset)
        form.addRow("Transfer", self.bits)
        form.addRow("Binning", self.binning)
        form.addRow("Region", self.roi)
        form.addRow("USB traffic", self.traffic)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(conn)
        lay.addWidget(self.settings_box)
        lay.addWidget(self.live_btn)
        lay.addStretch()

        self._owner = self.dev.owner            # camera owner (camera.owner events)
        self._mosaic = False                    # a mosaic runs (mosaic.state)
        ctx.bridge.event.connect(self.on_event)
        self._set_connected(False)

    # --- events ------------------------------------------------------------------------------
    def on_event(self, topic, data):
        if topic == "camera.connected":
            info = data["info"]
            self.status.setText("Simulated camera" if data["sim"] else f"QHY5III178M ({info.get('usb', 'USB')})")
            self._set_connected(True)
        elif topic == "camera.disconnected":
            self.status.setText("not connected")
            self._set_connected(False)
        elif topic == "camera.settings":
            self._show_settings(data["settings"])
        elif topic == "live.state":
            self.live_btn.blockSignals(True)
            self.live_btn.setChecked(data["running"])
            self.live_btn.blockSignals(False)
        elif topic == "camera.owner":
            self._owner = data["owner"]
            self._update_controls()
        elif topic == "mosaic.state":
            self._mosaic = data["state"] != "idle"
            self._update_controls()

    def _set_connected(self, on):
        self.connect_btn.setText("Disconnect" if on else "Connect")
        self.connect_btn.setEnabled(True)
        self.sim.setEnabled(not on)
        self.sim_source.setEnabled(not on and self.sim.isChecked())
        if not on:
            self.live_btn.setChecked(False)
            self._owner = None
        self._update_controls()

    def _update_controls(self):
        """Another owner (a sequence, Pointing) or a running mosaic: hands off the camera."""
        on = self.dev.connected
        free = self._owner in (None, self.dev.LIVE) and not self._mosaic
        self.settings_box.setEnabled(on and free)
        self.live_btn.setEnabled(on and free)
        self.connect_btn.setEnabled(free)

    def _show_settings(self, s):
        self._updating = True
        try:
            self.exposure.setValue(s.exposure_us / 1e6)
            self.gain.setValue(int(s.gain))
            self.offset.setValue(int(s.offset))
            self.bits.setCurrentIndex(0 if s.bits == 16 else 1)
            self.binning.setCurrentIndex(s.bin - 1)
            idx = next((i for i, (_, r) in enumerate(ROI_PRESETS) if r == s.roi), 0)
            self.roi.setCurrentIndex(idx)
            self.traffic.setValue(int(s.usb_traffic))
        finally:
            self._updating = False

    # --- actions -----------------------------------------------------------------------------
    def toggle_connect(self):
        if self.dev.connected:
            self.connect_btn.setEnabled(False)
            run_async(self.dev.disconnect, on_done=lambda _: None,
                      on_error=lambda e: (self.ctx.error(f"disconnect failed: {e}"), self._update_controls()))
            return
        self.connect_btn.setEnabled(False)
        self.status.setText("connecting... (loading firmware if needed)")
        sky = self.sim.isChecked() and self.sim_source.currentIndex() == 1
        run_async(self.dev.connect, sim=self.sim.isChecked(), on_done=lambda _: None,
                  transport_factory=self.ctx.make_sky_transport if sky else None, on_error=self._connect_failed)

    def _connect_failed(self, e):
        self.status.setText("not connected")
        self._set_connected(False)
        self.ctx.error(f"could not connect: {e}")

    def current_settings(self) -> dict:
        return dict(exposure_us=self.exposure.value() * 1e6, gain=self.gain.value(), offset=self.offset.value(),
                    bits=16 if self.bits.currentIndex() == 0 else 8, bin=self.binning.currentIndex() + 1,
                    roi=ROI_PRESETS[self.roi.currentIndex()][1], usb_traffic=self.traffic.value())

    def push_settings(self, *_):
        if self._updating or not self.dev.connected:
            return
        run_async(self.dev.set, **self.current_settings(),
                  on_error=lambda e: self.ctx.error(f"settings rejected: {e}"))

    def toggle_live(self, on):
        if not self.dev.connected:
            return
        fn = self.dev.start_live if on else self.dev.stop_live
        run_async(fn, on_error=lambda e: (self.ctx.error(f"live view: {e}"), self.live_btn.setChecked(False)))
