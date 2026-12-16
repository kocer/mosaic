"""CameraDevice: the single owner of the qhy178 camera.

Live view and the sequencer both need the camera; only one may drive it at a time. Ownership is
explicit: `acquire(owner)` / `release(owner)`. Live view is a plain owner too, so starting a
sequence stops the live stream instead of fighting it.
"""
from __future__ import annotations

import threading
import time

from qhy178 import QHY178, Settings
from qhy178.camera import StreamError


class CameraBusy(RuntimeError):
    pass


class CameraDevice:
    LIVE = "live"

    def __init__(self, bus, transport_factory=None, live_max_fps=30.0):
        self.bus = bus
        self._factory = transport_factory
        self.cam = None
        self.sim = False
        self.live_max_fps = live_max_fps
        self._owner = None
        self._lock = threading.RLock()
        self._live_thread = None
        self._live_stop = threading.Event()

    # --- connection ------------------------------------------------------------------------
    @property
    def connected(self):
        return self.cam is not None

    def connect(self, sim=False, firmware=None, settings=None, transport_factory=None):
        """Blocking (firmware upload can take a second): call from a worker thread in a GUI.
        `transport_factory` overrides the one given to the constructor for this connection."""
        with self._lock:
            if self.cam is not None:
                return
            factory = transport_factory or self._factory
            if factory is not None:
                transport = factory()
            elif sim:
                from qhy178.sim import SimTransport
                transport = SimTransport()
            else:
                from qhy178.transport import UsbTransport
                transport = UsbTransport(firmware=firmware)
            cam = QHY178(transport, settings or Settings())
            try:
                cam.init()
            except BaseException:
                cam.close()
                raise
            self.cam = cam
            from qhy178.sim import SimTransport
            self.sim = sim or isinstance(transport, SimTransport)
            info = cam.info()
        self.bus.emit("camera.connected", info=info, sim=self.sim)
        self.bus.emit("camera.settings", settings=self.cam.s)
        self.bus.log(f"camera connected ({'simulated' if self.sim else info.get('usb', 'USB')})")

    def disconnect(self, reason=None):
        self.stop_live()
        with self._lock:
            cam, self.cam, self._owner = self.cam, None, None
        if cam is None:
            return
        try:
            cam.abort()
            cam.close()
        finally:
            self.bus.emit("camera.disconnected", reason=reason)
            self.bus.log("camera disconnected" + (f": {reason}" if reason else ""))

    def require(self):
        if self.cam is None:
            raise RuntimeError("camera not connected")
        return self.cam

    # --- settings ----------------------------------------------------------------------------
    @property
    def settings(self) -> Settings:
        return self.require().s

    def set(self, **kw):
        """Apply settings (works while live). Returns the new Settings."""
        cam = self.require()
        cam.set(**kw)
        self.bus.emit("camera.settings", settings=cam.s)
        return cam.s

    # --- ownership ---------------------------------------------------------------------------
    @property
    def owner(self):
        return self._owner

    def acquire(self, owner, preempt_live=True):
        with self._lock:
            self.require()
            if self._owner in (None, owner):
                self._owner = owner
                return
            busy = self._owner
        if busy == self.LIVE and preempt_live:
            self.stop_live()
            with self._lock:
                if self._owner is None:
                    self._owner = owner
                    return
                busy = self._owner
        raise CameraBusy(f"camera in use by {busy}")

    def release(self, owner):
        with self._lock:
            if self._owner == owner:
                self._owner = None

    # --- exposures (for the sequencer and one-off snapshots) -------------------------------------
    def expose(self, owner, timeout=None, **settings):
        """One fresh exposure with the given settings (owner must hold the camera)."""
        if self._owner != owner:
            raise CameraBusy(f"{owner} does not own the camera")
        cam = self.require()
        if settings:
            self.set(**settings)
        return cam.snap(timeout)

    def abort(self):
        cam = self.cam
        if cam is not None:
            cam.abort()

    # --- live view ---------------------------------------------------------------------------
    @property
    def live(self):
        return self._live_thread is not None

    def start_live(self):
        self.acquire(self.LIVE, preempt_live=False)
        if self._live_thread is not None:
            return
        self._live_stop.clear()
        self._live_thread = threading.Thread(target=self._live_loop, name="mosaic-live", daemon=True)
        self._live_thread.start()
        self.bus.emit("live.state", running=True)

    def stop_live(self):
        t = self._live_thread
        if t is None:
            return
        self._live_stop.set()
        cam = self.cam
        if cam is not None:
            cam.abort()
        t.join(timeout=10)
        self._live_thread = None
        self.release(self.LIVE)
        self.bus.emit("live.state", running=False)

    def _live_loop(self):
        cam = self.cam
        min_dt = 1.0 / self.live_max_fps if self.live_max_fps else 0.0
        last = 0.0
        try:
            cam.start()
            while not self._live_stop.is_set():
                try:
                    f = cam.latest(timeout=0.5 + (cam.regs.frame_us() / 1e6 if cam.regs else 1.0))
                except TimeoutError:
                    continue
                except StreamError:
                    if self._live_stop.is_set():
                        break
                    raise
                now = time.monotonic()
                if now - last < min_dt:
                    continue          # the display cannot use more; the next frame will do
                last = now
                self.bus.emit("camera.frame", frame=f, image=f.array(), source="live")
        except Exception as e:
            self.bus.emit("camera.error", message=f"live view stopped: {type(e).__name__}: {e}")
            self.bus.log(f"live view stopped: {e}", "error")
        finally:
            try:
                cam.stop()
            except Exception:
                pass
            if not self._live_stop.is_set():      # died on its own: undo what stop_live() would
                self._live_thread = None
                self.release(self.LIVE)
                self.bus.emit("live.state", running=False)
