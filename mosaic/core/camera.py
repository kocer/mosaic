"""CameraDevice: the single owner of the qhy178 camera.

Live view and the sequencer both need the camera; only one may drive it at a time. Ownership is
explicit: `acquire(owner)` / `release(owner)`. Live view is a plain owner too, so starting a
sequence stops the live stream instead of fighting it.

Ownership is enforced, not advisory: `expose`, `abort`, `set` and `disconnect` act only for the
current owner (`set` and `disconnect` also while nobody or live view holds the camera; live view
is the user's own stream). Anyone else gets `CameraBusy` (`abort` returns False instead, so an
abort path never raises). Every change of owner is published as `camera.owner`.

`abort(owner)` is never lost: the driver only interrupts a `snap()` that is already waiting for
its frame, so an abort that lands just before (or while) `expose` starts the snap is remembered
until the owner releases the camera; `expose` then refuses to start (StreamError "aborted") or
the snap in flight is aborted again until it gives up.

`open_stream(owner)` gives the owner the continuous stream (every frame, in order: planetary
video recording) as a `FrameStream`; the same ownership and abort rules apply to it.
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
        self._closing = False               # disconnect() in progress: nobody may acquire
        self._abort_pending = False         # abort(owner) for the current owner; cleared on owner change
        self._exposing = 0                  # id of the expose() in flight (0: none)
        self._exposures = 0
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

    def disconnect(self, reason=None, owner=None, force=False):
        """Close the camera. Refused (CameraBusy) while an owner other than `owner` or live view
        holds it, unless `force` (shutting down, or the device is gone). From the check on nobody
        can take the camera (acquire raises), so a sequence cannot start under a disconnect."""
        with self._lock:
            if self.cam is None:
                return
            if not force:
                self._check_owner(owner, "disconnect")
            self._closing = True
        try:
            self.stop_live()
            with self._lock:
                cam, self.cam = self.cam, None
                self._set_owner(None)
        finally:
            self._closing = False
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

    def set(self, owner=None, **kw):
        """Apply settings (works while live). Returns the new Settings. Refused (CameraBusy) while
        an owner other than `owner` or live view holds the camera."""
        with self._lock:
            cam = self.require()
            self._check_owner(owner, "change the settings")
            cam.set(**kw)
            s = cam.s
        self.bus.emit("camera.settings", settings=s)
        return s

    # --- ownership ---------------------------------------------------------------------------
    @property
    def owner(self):
        return self._owner

    def acquire(self, owner, preempt_live=True):
        if owner is None:
            raise ValueError("owner must not be None")
        with self._lock:
            self.require()
            if self._closing:
                raise CameraBusy("the camera is being disconnected")
            if self._owner in (None, owner):
                self._set_owner(owner)
                return
            busy = self._owner
        if busy == self.LIVE and preempt_live:
            self.stop_live()
            with self._lock:
                if self._owner is None and not self._closing and self.cam is not None:
                    self._set_owner(owner)
                    return
                busy = self._owner or "a disconnect"
        raise CameraBusy(f"camera in use by {busy}")

    def release(self, owner):
        with self._lock:
            if owner is not None and self._owner == owner:
                self._set_owner(None)

    def _set_owner(self, owner):
        """Call with self._lock held. `camera.owner` is emitted under the lock, so subscribers see
        the changes in the order they happened (the GUI bridge only queues them)."""
        previous = self._owner
        if owner == previous:
            return
        self._owner, self._abort_pending = owner, False
        self.bus.emit("camera.owner", owner=owner, previous=previous)

    def _check_owner(self, owner, what):
        """Call with self._lock held: may `owner` (None: nobody in particular) change the camera?"""
        if self._owner not in (None, self.LIVE, owner):
            raise CameraBusy(f"cannot {what}: the camera is in use by {self._owner}")

    # --- exposures (for the sequencer and one-off snapshots) -------------------------------------
    def expose(self, owner, timeout=None, **settings):
        """One fresh exposure with the given settings (owner must hold the camera). Raises
        StreamError("aborted") without exposing if `abort(owner)` came first."""
        with self._lock:
            if owner is None or self._owner != owner:
                raise CameraBusy(f"{owner} does not own the camera")
            cam = self.require()
            if self._abort_pending:
                raise StreamError("aborted")
            self._exposures += 1
            self._exposing = self._exposures
        try:
            if settings:
                self.set(owner, **settings)
            return cam.snap(timeout)
        finally:
            with self._lock:
                self._exposing = 0

    def abort(self, owner):
        """Interrupt the exposure of `owner` (and refuse its next ones until it releases the
        camera). Does nothing, and returns False, if `owner` does not hold the camera: nobody can
        abort an exposure someone else started."""
        with self._lock:
            cam = self.cam
            if cam is None or owner is None or self._owner != owner:
                return False
            self._abort_pending = True
            exposing = self._exposing
        cam.abort()
        if exposing:
            # the driver aborts only a snap that is already waiting for its frame: keep aborting
            # until this expose() is over, or an abort landing just before the wait is lost
            threading.Thread(target=self._abort_until_done, args=(cam, exposing), name="mosaic-abort",
                             daemon=True).start()
        return True

    def _abort_until_done(self, cam, exposing, period_s=0.02):
        while self._exposing == exposing:
            cam.abort()
            time.sleep(period_s)

    # --- continuous stream (planetary recording) -----------------------------------------------
    def open_stream(self, owner, queue_bytes=None, timeout=None, **settings):
        """A FrameStream of every frame, in order, from the camera's continuous stream (qhy178
        `start()` + `get()`), for `owner` (who must hold the camera). Settings are applied
        first (a change of ROI or bit depth must happen before the stream starts). `queue_bytes`
        bounds the frames waiting for the reader (qhy178 drops the oldest beyond it and counts
        them); it is restored when the stream is closed. `abort(owner)` makes the waiting
        `next()` raise StreamError("aborted"), as for `expose`."""
        with self._lock:
            if owner is None or self._owner != owner:
                raise CameraBusy(f"{owner} does not own the camera")
            self.require()
            if self._abort_pending:
                raise StreamError("aborted")
        if settings:
            self.set(owner, **settings)
        return FrameStream(self, owner, queue_bytes, timeout)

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


class FrameStream:
    """Iterator over the frames of the continuous stream opened by `CameraDevice.open_stream`.

    Use it as a context manager (or call close()): closing stops the stream. `frames` counts the
    frames delivered; `dropped` the frames the driver discarded because the reader fell more than
    `queue_bytes` behind; `seq_gaps` the frames missing between the driver's sequence numbers of
    the frames delivered (the same frames, counted from the other side); `resyncs` the stream
    resynchronisations (lost USB data) seen while it ran, known after close()."""

    def __init__(self, device, owner, queue_bytes, timeout):
        self.device, self.owner, self.timeout = device, owner, timeout
        cam = device.require()
        self.cam = cam
        self._saved_queue = cam.queue_bytes
        if queue_bytes:
            cam.queue_bytes = int(queue_bytes)
        self._dropped0 = cam.dropped
        self._resyncs0 = cam.resyncs
        self.frames = 0
        self.seq_gaps = 0
        self.resyncs = 0
        self._last_seq = None
        self._closed = False
        cam.start()

    @property
    def dropped(self):
        return self.cam.dropped - self._dropped0

    @property
    def frame_period_s(self):
        r = self.cam.regs
        return r.frame_us() / 1e6 if r is not None else None

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed:
            raise StopIteration
        dev = self.device
        with dev._lock:
            if dev._owner != self.owner or dev.cam is not self.cam:
                raise CameraBusy(f"{self.owner} no longer owns the camera")
            if dev._abort_pending:
                raise StreamError("aborted")
            dev._exposures += 1
            dev._exposing = dev._exposures
        try:
            f = self.cam.get(self.timeout)
        finally:
            with dev._lock:
                dev._exposing = 0
        if self._last_seq is not None and f.seq > self._last_seq + 1:
            self.seq_gaps += f.seq - self._last_seq - 1
        self._last_seq = f.seq
        self.frames += 1
        return f

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.cam.stop()
        finally:
            self.cam.queue_bytes = self._saved_queue
            self.resyncs = self.cam.resyncs - self._resyncs0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
