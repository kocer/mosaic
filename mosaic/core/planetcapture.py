"""Planetary video recording: find the planet in a frame, put a ROI around it, record a SER.

`roi_for_planet` turns a frame (any ROI and binning) and the planet found in it (planetary.
detect_disc) into a sensor ROI centred on the planet: side = `margin` x the disc diameter plus
`drift_px` on each side (tracking drift and seeing during the recording), x and width on the
driver's 4-pixel grid, inside the 3056x2048 sensor. A smaller ROI means a higher frame rate
(the IMX178 reads only the ROI's rows: 8-bit reaches ~111 fps at 1024x768, ~172 fps at
640x480 on this camera).

`PlanetaryRecorder` records with the camera held under its own owner token ("planetary:<n>",
like the Sequencer's): settings (ROI, bits, exposure, gain) are applied, the continuous stream
is opened through `CameraDevice.open_stream`, every frame goes to a SER (qhy178.io.SerWriter)
with its mid-exposure time (UTC; the driver estimates the exposure start from the USB completion
time of the frame), until the duration or frame count is reached, stop() or abort().
Dropped frames are reported three ways: frames the driver discarded because the writer fell
behind (its queue holds `queue_mb`), gaps in the driver's frame numbers, and the frames the
programmed frame period would have given in the time recorded minus those received (frames lost
before the driver saw them: USB resyncs). A JSON sidecar `<name>.ser.json` keeps the target, the
settings, the planet's ephemeris at the start and these statistics.

Events: `planetary.record` (state "running", "done", "failed", "cancelled"; message; path;
stats), `planetary.record_progress` (frames, elapsed_s, fps, dropped, total_frames,
duration_s) at most 4 times a second, and `camera.frame` with source "planetary" at most
`preview_fps` times a second.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import itertools
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from qhy178.io import SerWriter
from qhy178.protocol import IMG_H, IMG_W, ROI_ALIGN

from .planetary import detect_disc
from .storage import observing_night, safe_name

_RUN_IDS = itertools.count(1)
PLANETS = ("Jupiter", "Saturn", "Mars")


@dataclass
class RecordSettings:
    target: str = "Jupiter"
    exposure_ms: float = 5.0
    gain: int = 30
    offset: int = 0
    bits: int = 8
    roi: Optional[Tuple[int, int, int, int]] = None      # sensor ROI; None: the full sensor
    duration_s: Optional[float] = 60.0
    frames: Optional[int] = None                         # stop after this many (whichever first)
    queue_mb: int = 1024                                 # frames waiting for the writer
    preview_fps: float = 10.0

    def validate(self):
        if not self.duration_s and not self.frames:
            raise ValueError("give a duration or a number of frames")
        if self.duration_s is not None and self.duration_s < 0:
            raise ValueError("the duration must be >= 0")
        if self.frames is not None and self.frames < 0:
            raise ValueError("the frame count must be >= 0")
        if self.bits not in (8, 16):
            raise ValueError("bits must be 8 or 16")
        self.camera_settings()               # qhy178 checks gain, offset, exposure, ROI
        return self

    def camera_settings(self):
        from qhy178 import Settings
        s = dict(bits=self.bits, gain=int(self.gain), offset=int(self.offset),
                 exposure_us=max(1.0, self.exposure_ms * 1000.0), bin=1,
                 roi=tuple(int(v) for v in self.roi) if self.roi else None)
        Settings(**s).validate()
        return s


def roi_for_planet(image, frame=None, margin=1.6, drift_px=24, min_side=64, binning=1, origin=(0, 0)):
    """(sensor ROI (x, y, w, h), Disc in image pixels) for the planet in `image`, or None.

    `frame` (qhy178 Frame) gives the image's ROI origin and binning; without one, `origin` and
    `binning` do."""
    d = detect_disc(image)
    if d is None:
        return None
    if frame is not None:
        origin, binning = (frame.geom.x, frame.geom.y), frame.settings.bin
    # sensor coordinates of the centre (a binned pixel covers binning x binning sensor pixels)
    sx = origin[0] + (d.cx + 0.5) * binning
    sy = origin[1] + (d.cy + 0.5) * binning
    side = max(min_side, margin * 2 * d.radius * binning + 2 * drift_px)
    w = min(IMG_W, int(math.ceil(side / 16.0)) * 16)
    h = min(IMG_H, int(math.ceil(side / 16.0)) * 16)
    x = int(round(sx - w / 2))
    x = min(max(0, x - x % ROI_ALIGN), IMG_W - w)
    y = min(max(0, int(round(sy - h / 2))), IMG_H - h)
    return (x, y, w, h), d


def default_path(storage_root, target, settings: RecordSettings, when=None) -> Path:
    """<root>/<night>/<target>/SER/<target>_<yyyymmdd_hhmmss>_<exp>ms_g<gain>_<bits>b.ser (unused)."""
    when = when or _dt.datetime.now().astimezone()
    night = observing_night(when)
    folder = Path(storage_root).expanduser() / night.isoformat() / safe_name(target or "planet") / "SER"
    base = (f"{safe_name(target or 'planet')}_{when.strftime('%Y%m%d_%H%M%S')}_{settings.exposure_ms:g}ms_"
            f"g{settings.gain}_{settings.bits}b")
    p, i = folder / f"{base}.ser", 1
    while p.exists():
        p, i = folder / f"{base}_{i}.ser", i + 1
    return p


def planet_ephemeris(target, when=None):
    """Ephemeris dict of a planet target ("Jupiter"...), or None for anything else."""
    from . import ephemeris
    try:
        e = ephemeris.ephemeris(target, when or _dt.datetime.now(_dt.timezone.utc))
    except ValueError:
        return None
    d = dataclasses.asdict(e)
    d["when"] = e.when.isoformat()
    return d


class RecorderBusy(RuntimeError):
    pass


class PlanetaryRecorder:
    """Records SER videos through CameraDevice ownership (see the module docstring)."""

    OWNER = "planetary"

    def __init__(self, bus, device, profile=None):
        self.bus, self.device, self.profile = bus, device, profile
        self.owner = None
        self.last = None                    # stats of the last recording
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    @property
    def busy(self):
        return self._thread is not None

    # --- ROI from the camera ----------------------------------------------------------------------
    def snap_roi(self, exposure_ms=10.0, gain=30, bits=8, margin=1.6, drift_px=24, timeout=None):
        """Take one full-sensor frame (holding the camera meanwhile) and return
        (roi, disc, frame, image); roi is None when no planet was found. Blocking: run it off
        the GUI thread."""
        token = f"{self.OWNER}:{next(_RUN_IDS)}"
        with self._lock:
            if self._thread is not None:
                raise RecorderBusy("a recording is running")
            self.device.acquire(token)
        try:
            frame = self.device.expose(token, timeout=timeout, exposure_us=exposure_ms * 1000.0, gain=int(gain),
                                       bits=bits, roi=None, bin=1)
            image = frame.array()
        finally:
            self.device.release(token)
        self.bus.emit("camera.frame", frame=frame, image=image, source="planetary")
        found = roi_for_planet(image, frame, margin, drift_px)
        roi, disc = found if found else (None, None)
        return roi, disc, frame, image

    # --- recording ------------------------------------------------------------------------------
    def start(self, settings: RecordSettings, path=None) -> Path:
        """Validate, take the camera (stops live view) and record on a thread. Returns the path."""
        settings.validate()
        with self._lock:
            if self._thread is not None:
                raise RecorderBusy("a recording is already running")
            root = self.profile.storage_root if self.profile is not None else "."
            path = Path(path) if path else default_path(root, settings.target, settings)
            if path.suffix.lower() != ".ser":
                raise ValueError("the recording must be a .ser file")
            token = f"{self.OWNER}:{next(_RUN_IDS)}"
            self.device.acquire(token)
            self.owner = token
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, args=(settings, path, token), name="mosaic-planetary-rec",
                                            daemon=True)
            self.bus.emit("planetary.record", state="running", message=f"recording {path.name}", path=str(path),
                          stats=None)
            self._thread.start()
        return path

    def stop(self):
        """End the recording after the current frame; the file is closed properly."""
        self._stop.set()
        owner = self.owner
        if owner is not None:
            self.device.abort(owner)          # a frame wait in progress returns at once

    def wait(self, timeout=None):
        t = self._thread
        if t is not None:
            t.join(timeout)
        return self._thread is None

    def _meta(self):
        p = self.profile
        return dict(observer=getattr(p, "observer", "") or "", telescope=getattr(p, "telescope", "") or "")

    def _run(self, st: RecordSettings, path: Path, token):
        from qhy178.camera import StreamError
        state, message, stats, ser, stream = "failed", "", None, None, None
        span = [None, None]                  # driver completion times of the first and last frame
        t_start = time.monotonic()
        eph = planet_ephemeris(st.target)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = self.device.open_stream(token, queue_bytes=st.queue_mb << 20, **st.camera_settings())
            last_progress = last_preview = 0.0
            t_start = time.monotonic()
            for f in stream:
                span[0] = span[0] if span[0] is not None else f.t_done
                span[1] = f.t_done
                img = f.array()
                if ser is None:
                    ser = SerWriter(path, img.shape[1], img.shape[0], st.bits, **self._meta())
                ser.write(img, f.start_time + f.exposure_us / 2e6)
                now = time.monotonic()
                elapsed = now - t_start
                if st.preview_fps and now - last_preview >= 1.0 / st.preview_fps:
                    last_preview = now
                    self.bus.emit("camera.frame", frame=f, image=img, source="planetary")
                if now - last_progress >= 0.25:
                    last_progress = now
                    self.bus.emit("planetary.record_progress", frames=ser.count, elapsed_s=elapsed,
                                  fps=ser.count / max(elapsed, 1e-9), dropped=stream.dropped,
                                  total_frames=st.frames, duration_s=st.duration_s)
                if (st.frames and ser.count >= st.frames) or (st.duration_s and elapsed >= st.duration_s) \
                        or self._stop.is_set():
                    break
            state = "cancelled" if self._stop.is_set() else "done"
        except StreamError as e:
            if self._stop.is_set():
                state = "cancelled"
            else:
                message = f"recording failed: {e}"
        except Exception as e:   # noqa: BLE001 - reported on the bus
            message = f"recording failed: {type(e).__name__}: {e}"
        finally:
            elapsed = time.monotonic() - t_start
            if stream is not None:
                stream.close()
            if ser is not None:
                ser.close()
            self.device.release(token)
            stats = self._stats(st, path, ser, stream, elapsed, span, eph)
            if ser is not None:
                Path(str(path) + ".json").write_text(json.dumps(stats, indent=2, default=str))
            if state != "failed" or not message:
                message = (f"recorded {stats['frames']} frames in {elapsed:.1f} s ({stats['fps']:.1f} fps), "
                           f"{stats['dropped']} dropped -> {path.name}") if ser is not None else \
                    (message or "recording ended before the first frame")
                if state == "cancelled":
                    message = "recording stopped: " + message
            self.last = stats
            with self._lock:
                self._thread = None
                self.owner = None
            self.bus.log(message, {"done": "info", "cancelled": "warning"}.get(state, "error"))
            self.bus.emit("planetary.record", state=state, message=message, path=str(path), stats=stats)

    @staticmethod
    def _stats(st, path, ser, stream, elapsed, span, eph):
        frames = ser.count if ser is not None else 0
        period = stream.frame_period_s if stream is not None else None
        # frames the programmed frame period gives between the first and the last frame received
        expected = int(round((span[1] - span[0]) / period)) + 1 if period and span[0] is not None else None
        dropped = stream.dropped if stream is not None else 0
        return {
            "path": str(path), "target": st.target, "settings": dataclasses.asdict(st), "frames": frames,
            "seconds": elapsed, "fps": frames / elapsed if elapsed > 0 else 0.0,
            "frame_period_s": period, "expected_frames": expected,
            "dropped": dropped,                                         # discarded: writer too slow
            "sequence_gaps": stream.seq_gaps if stream is not None else 0,
            "missing": max(0, expected - frames - dropped) if expected is not None else None,
            "resyncs": stream.resyncs if stream is not None else 0,
            "width": ser.width if ser is not None else None, "height": ser.height if ser is not None else None,
            "ephemeris": eph,
        }
