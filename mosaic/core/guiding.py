"""Guiding with the imaging camera: there is no guide camera, the pictures themselves are measured.

`Guider` owns the settings and the calibration (guidecal.py) and guides in two situations:

* Sequences ("sequence"): between exposures. The Sequencer calls a frame hook after every saved
  frame and starts the next exposure when it returns. A LIGHT frame is registered to the first one
  of the run, its offset becomes one RA/Dec correction, and every `dither_every` frames the aim is
  moved by a random offset (always from the first frame's position, so dithers do not add up),
  followed by `settle_s` of rest. The frame after a dither tells whether it settled. This removes
  what accumulates from frame to frame; it cannot remove the movement within an exposure.
* Streams ("roi"): planetary recording or live view. Frames published as `camera.frame` (or fed
  from a FrameStream: `guide_stream`) are measured on a thread of their own, the newest one wins,
  and once every `roi_interval_s` the median position is steered back to the lock position.

The camera is never touched while guiding (only calibration takes it, as "guiding:<n>"). The mount
is moved through MountDevice.guide alone: no move during a slew; a goto or STOP takes the mount
away and ends guiding. Every correction is capped, and guiding stops by itself, with a
`guide.state` event, when the target is lost, the error passes `max_error_px`, or the error
keeps growing in spite of the corrections (wrong calibration, slipping clutch).
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as _dt
import itertools
import json
import math
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .guidecal import (Calibration, Calibrator, CentroidMeasurer, CentroidShift, FieldMeasurer, GuideAborted,
                       GuideError, LostTarget, step_for, wrap180)
from .mount import GUIDE_METHODS, MAX_GUIDE_MS, MountBusy
from .profile import config_dir

_IDS = itertools.count(1)
ROTATION_TOLERANCE_DEG = 1.5         # a solution this far from the calibration's rotation turns it


@dataclass
class GuideSettings:
    method: str = "pulse"                # mount.GUIDE_METHODS; "timed" if the hand box ignores :Mg
    guide_rate: float = 0.5              # x sidereal, as set on the hand box (sizes calibration steps only)
    # calibration
    cal_exposure_s: float = 2.0
    cal_target: str = "field"            # "field" (star registration), "star" or "planet" (one centroid)
    cal_step_ms: int = 0                 # 0: from the image scale and the guide rate
    cal_steps: int = 4
    # control
    aggressiveness_ra: float = 0.8       # fraction of the measured error corrected
    aggressiveness_dec: float = 0.8
    min_move_px: float = 0.3             # smaller errors are left alone (unbinned pixels, as all below)
    max_pulse_ms: int = 2500
    dec_reversal_px: float = 1.0         # Dec changes direction only for an error at least this big
    compensate_backlash: bool = True     # add the calibrated backlash when Dec changes direction
    reverse_dec_after_flip: bool = False   # the mount's north turns south after a meridian flip
    # safety
    max_error_px: float = 60.0
    lost_limit: int = 3                  # frames in a row (sequences) without the target
    lost_s: float = 3.0                  # seconds (streams) without the target
    # sequences
    sequence_enabled: bool = False
    dither_every: int = 0                # frames; 0: no dithering
    dither_px: float = 5.0               # radius
    settle_px: float = 2.5
    settle_s: float = 3.0
    # streams
    roi_enabled: bool = False            # guide during planetary recordings
    roi_target: str = "planet"           # or "star"
    roi_interval_s: float = 1.0
    roi_lock: str = "start"              # keep it where it was, or "centre": bring it to the ROI's centre

    def validate(self):
        def need(ok, what):
            if not ok:
                raise ValueError(what)
        need(self.method in GUIDE_METHODS, f"the guide method is one of {', '.join(GUIDE_METHODS)}")
        need(self.cal_target in ("field", "star", "planet"), "the calibration target is field, star or planet")
        need(self.roi_target in ("star", "planet"), "the stream target is star or planet")
        need(self.roi_lock in ("start", "centre"), "the lock position is start or centre")
        need(0.05 <= self.guide_rate <= 2, "the guide rate must be 0.05 to 2 x sidereal")
        need(self.cal_exposure_s > 0 and self.cal_steps >= 3, "calibration needs an exposure and 3 or more steps")
        need(self.cal_step_ms == 0 or 50 <= self.cal_step_ms <= MAX_GUIDE_MS, "calibration steps are 50 to 9999 ms")
        need(0 < self.aggressiveness_ra <= 1.5 and 0 < self.aggressiveness_dec <= 1.5,
             "aggressiveness must be above 0 and at most 1.5")
        need(10 <= self.max_pulse_ms <= MAX_GUIDE_MS, "the longest correction must be 10 to 9999 ms")
        need(self.lost_limit >= 1 and self.max_error_px > 0, "bad safety limits")
        for name in ("min_move_px", "dec_reversal_px", "dither_every", "dither_px", "settle_px", "settle_s",
                     "roi_interval_s", "lost_s"):
            need(getattr(self, name) >= 0, f"{name} must be >= 0")
        return self


# --- control -----------------------------------------------------------------------------------------
class AxisController:
    """Proportional corrections of one axis, with what Dec needs against backlash. Remembers the
    direction the axis last moved in (0: unknown)."""

    def __init__(self):
        self.direction = 0

    def pulse_ms(self, need_s, error_px, aggressiveness, min_move_px, max_ms, reversal_px=0.0, backlash_ms=0.0):
        """Signed guide time for an axis that has to be guided `need_s` seconds."""
        way = 1 if need_s > 0 else -1
        reversing = self.direction == -way
        if abs(error_px) < max(min_move_px, reversal_px if reversing else 0.0):
            return 0
        ms = min(max_ms, abs(need_s) * 1000.0 * aggressiveness)
        if reversing:
            ms += backlash_ms
        ms = int(round(min(ms, MAX_GUIDE_MS)))
        if ms:
            self.direction = way
        return way * ms


class Watchdog:
    """Says why guiding must stop: the error is too large, or grew over `STREAK` corrected frames."""
    STREAK = 4

    def __init__(self, max_px, floor_px=2.0):
        self.max_px, self.floor_px = max_px, floor_px
        self._errors = deque(maxlen=self.STREAK + 1)

    def reset(self):
        self._errors.clear()

    def check(self, error_px):
        """Call with the error (length) each correction starts from; returns "" while all is well."""
        self._errors.append(error_px)
        if error_px > self.max_px:
            return f"the error is {error_px:.0f} px (limit {self.max_px:.0f})"
        e = list(self._errors)
        if len(e) > self.STREAK and e[-1] > self.floor_px and all(b > 1.1 * a for a, b in zip(e, e[1:])):
            return f"the error keeps growing in spite of the corrections (now {error_px:.1f} px); calibrate again"
        return ""


class Stats:
    """RMS of the last `n` errors about the target, per axis and total."""

    def __init__(self, n=200):
        self._e = deque(maxlen=n)

    def add(self, ra, dec):
        self._e.append((ra, dec))

    def rms(self):
        if not self._e:
            return None, None, None
        ra, dec = np.sqrt(np.mean(np.square(self._e), axis=0))
        return float(ra), float(dec), math.hypot(ra, dec)


class _Run:
    """Guiding state of one sequence run."""

    def __init__(self, token, settings):
        self.token = token
        self.key = None                         # frame format; another one starts a new reference
        self.active = True
        self.watch = Watchdog(settings.max_error_px)
        self.stats = Stats()
        self.index = 0
        self.lost = 0

    def new_reference(self, key):
        self.key = key
        self.measurer = FieldMeasurer()
        self.aim = np.zeros(2)                  # where the image should be, relative to the reference
        self.since_dither = 0
        self.settling = False
        self.watch.reset()


class Guider:
    """See the module docstring. `calibrate` blocks (run it off the GUI thread); everything else
    returns at once. Settings and calibration are kept in `<config>/guiding.json`; the guide method
    is its key "method" and is set through `update(method="timed")` (GUI: Guiding panel)."""

    OWNER = "guiding"

    def __init__(self, bus, device, mount, sequencer=None, profile=None, path=None, rng=None):
        self.bus, self.device, self.mount, self.profile = bus, device, mount, profile
        self.path = Path(path) if path else config_dir() / "guiding.json"
        self.settings, self.calibration = GuideSettings(), None
        self._scale = None                      # arcsec per unbinned pixel, from the last plate solution
        self._rng = rng or random.Random()
        self._ra, self._dec = AxisController(), AxisController()
        self._cal_lock = threading.Lock()
        self._cal_abort = threading.Event()
        self.calibrating = False
        self._run = None
        self._roi = None
        self._load()
        self.mount.guide_method = self.settings.method
        self._unsubscribe = [bus.subscribe(topic, fn) for topic, fn in (
            ("pointing.solved", self._on_solved), ("mount.stop", self._on_mount_moved),
            ("mount.goto", self._on_mount_moved), ("mount.disconnected", self._on_mount_moved),
            ("planetary.record", self._on_record), ("live.state", self._on_live), ("camera.frame", self._on_camera_frame),
            ("sequence.finished", self._on_sequence_finished))]
        if sequencer is not None:
            self._unsubscribe.append(sequencer.add_frame_hook(self.on_saved_frame))

    def close(self):
        self.stop()
        roi = self._roi
        if roi is not None:
            roi.wait(5)
        for fn in self._unsubscribe:
            fn()
        self._unsubscribe = []

    # --- settings and calibration storage ---------------------------------------------------------
    def update(self, **kw):
        """Change settings, save them and publish `guide.settings`."""
        new = dataclasses.replace(self.settings, **kw).validate()
        self.settings = new
        self.mount.guide_method = new.method
        self._save()
        self.bus.emit("guide.settings", settings=new)
        return new

    def _load(self):
        try:
            raw = json.loads(self.path.read_text())
            known = {f.name for f in dataclasses.fields(GuideSettings)}
            settings = GuideSettings(**{k: v for k, v in raw.items() if k in known}).validate()
            calibration = Calibration.from_dict(raw["calibration"]) if raw.get("calibration") else None
        except FileNotFoundError:
            return
        except (OSError, ValueError, TypeError, AttributeError) as e:
            self.bus.log(f"guiding settings not read ({e}); using the defaults", "warning")
            return
        self.settings, self.calibration = settings, calibration

    def _save(self):
        data = dataclasses.asdict(self.settings)
        data["calibration"] = self.calibration.to_dict() if self.calibration else None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2))
            tmp.replace(self.path)
        except OSError as e:
            self.bus.log(f"guiding settings not saved: {e}", "warning")

    @property
    def scale_arcsec(self):
        """Arcsec per unbinned pixel: from the last plate solution, else from the profile; or None."""
        return self._scale or (self.profile.pixel_scale_arcsec() if self.profile is not None else None)

    def why_not(self, binning=None):
        """Why guiding (of frames of `binning`) is impossible now, or ""."""
        if not self.mount.connected:
            return "the mount is not connected"
        if self.calibration is None:
            return "guiding is not calibrated"
        return self.calibration.why_invalid(binning or self.calibration.binning, self.settings.method)

    def _set_calibration(self, cal, reason, message, level="info"):
        self.calibration = cal
        self._save()
        self.bus.log(message, level)
        self.bus.emit("guide.calibration", calibration=cal.to_dict() if cal else None, reason=reason, message=message)

    def _on_solved(self, topic, rotation_deg, flipped, scale_arcsec, binning, source, **_):
        """Match the calibration to the camera rotation a plate solution found."""
        if source != "camera":
            return
        if binning:
            self._scale = scale_arcsec / binning
        cal = self.calibration
        if cal is None:
            return
        if cal.flipped is not None and cal.flipped != flipped:
            self._set_calibration(None, "invalid", "the image is mirrored differently than when guiding was "
                                  "calibrated: calibrate again", "warning")
            return
        turn = wrap180(rotation_deg - cal.implied_rotation(flipped))
        if abs(turn) <= ROTATION_TOLERANCE_DEG:
            if cal.flipped is None:
                self._set_calibration(dataclasses.replace(cal, flipped=bool(flipped)), "matched",
                                      "guide calibration agrees with the plate solution")
            return
        cal = cal.rotated(rotation_deg, flipped)
        note = ""
        if abs(turn) > 170 and self.settings.reverse_dec_after_flip:
            cal, note = dataclasses.replace(cal, dec=(-cal.dec[0], -cal.dec[1])), ", Dec reversed (meridian flip)"
        self._set_calibration(cal, "rotated", f"guide calibration turned by {turn:+.1f} deg to the camera rotation "
                                              f"of the plate solution{note}")

    # --- shared pieces --------------------------------------------------------------------------------
    def _state(self, source, state, message=""):
        level = {"lost": "error", "failed": "error", "stopped": "warning", "aborted": "warning"}.get(state, "info")
        if message:
            self.bus.log(f"guiding: {message}", level)
        self.bus.emit("guide.state", source=source, state=state, message=message)

    def _declination(self):
        p = self.mount.position
        return p[1] if p else None

    def _correct(self, token, need_s, error_px, reason, cancel=None):
        """One capped correction of both axes. Raises MountBusy if the mount may not be moved."""
        st, cal, full = self.settings, self.calibration, reason == "dither"
        limit = MAX_GUIDE_MS if full else st.max_pulse_ms
        floor = 0.0 if full else st.min_move_px
        ra = self._ra.pulse_ms(need_s[0], error_px[0], 1.0 if full else st.aggressiveness_ra, floor, limit)
        dec = self._dec.pulse_ms(need_s[1], error_px[1], 1.0 if full else st.aggressiveness_dec, floor, limit,
                                 0.0 if full else st.dec_reversal_px,
                                 cal.backlash_s * 1000 if st.compensate_backlash else 0.0)
        if ra or dec:
            self.mount.guide(token, ra, dec, cancel=cancel)
        return ra, dec

    def _publish(self, source, index, error, split_px, stats, counted=True, **extra):
        scale = self.scale_arcsec
        k = scale or 1.0
        ra, dec = float(split_px[0]) * k, float(split_px[1]) * k
        if counted:
            stats.add(ra, dec)
        rms_ra, rms_dec, rms = stats.rms()
        self.bus.emit("guide.frame", source=source, index=index, time=time.time(), ok=True, message="",
                      dx=float(error[0]), dy=float(error[1]), ra=ra, dec=dec, unit="arcsec" if scale else "px",
                      rms_ra=rms_ra, rms_dec=rms_dec, rms_total=rms, **extra)

    def _publish_lost(self, source, index, message):
        self.bus.emit("guide.frame", source=source, index=index, time=time.time(), ok=False, message=message, dx=None,
                      dy=None, ra=None, dec=None, unit="", rms_ra=None, rms_dec=None, rms_total=None)

    def stop(self):
        """End whatever guiding is going on (a sequence run goes on unguided; the setting stays)."""
        self.abort_calibration()
        self._end_run("stopped", "stopped")
        roi = self._roi
        if roi is not None:
            roi.end("stopped", "stopped")

    def _on_mount_moved(self, topic, **_):
        why = {"mount.stop": "STOP was pressed", "mount.goto": "the mount was sent elsewhere"}.get(
            topic, "the mount was disconnected")
        self._dec.direction = 0                     # which side the gears rest on is unknown now
        self._end_run("stopped", why)
        roi = self._roi
        if roi is not None:
            roi.end("stopped", why)

    # --- calibration ---------------------------------------------------------------------------------
    def calibrate(self) -> Calibration:
        """Measure the calibration with the camera's current ROI, binning and gain. Raises GuideError
        (GuideAborted after abort_calibration), CameraBusy or MountBusy; the outcome is also
        published as `guide.state` and `guide.calibration`."""
        if not self._cal_lock.acquire(blocking=False):
            raise GuideError("calibration is already running")
        try:
            self._cal_abort.clear()
            self.calibrating = True
            self._state("calibration", "running", "calibrating")
            cal = self._calibrate(f"{self.OWNER}:{next(_IDS)}")
        except Exception as e:
            aborted = self._cal_abort.is_set()
            self.calibrating = False
            self._state("calibration", "aborted" if aborted else "failed",
                        "calibration aborted" if aborted else f"calibration failed: {e}")
            if aborted and not isinstance(e, GuideAborted):
                raise GuideAborted("calibration aborted") from None
            raise
        else:
            self.calibrating = False
            self._dec.direction = -1                # it ended going south, gears engaged
            message = f"calibrated: {cal.summary(self.scale_arcsec)}"
            self._set_calibration(cal, "measured", message)
            self._state("calibration", "done", "")
            return cal
        finally:
            self._cal_lock.release()

    def abort_calibration(self):
        if self.calibrating:
            self._cal_abort.set()
            owner = self.device.owner
            if owner and owner.startswith(self.OWNER + ":"):
                self.device.abort(owner)

    def _calibrate(self, token):
        st = self.settings
        self.mount.acquire(token)                   # before the camera: refused while a stream is guided
        try:
            with self._camera(token) as binning:
                _, dec = self.mount.read_position()
                step_ms = st.cal_step_ms or step_for(self.scale_arcsec, st.guide_rate, dec)
                cal = Calibrator(self._cal_take(token), self._cal_guide(token), self.mount.clock.now, step_ms,
                                 st.cal_steps, self._cal_report).run()
                if self.mount.owner != token:
                    raise GuideError("the mount was moved during calibration")
            return dataclasses.replace(cal, binning=binning, method=st.method, dec_deg=dec,
                                       created=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))
        finally:
            self.mount.release(token)

    @contextlib.contextmanager
    def _camera(self, token):
        """Hold the camera; afterwards put the exposure back and restart live view if it ran."""
        dev = self.device
        dev.require()
        was_live = dev.live
        dev.acquire(token)
        saved = dev.settings.exposure_us
        try:
            yield dev.settings.bin
        finally:
            try:
                if dev.connected and dev.settings.exposure_us != saved:
                    dev.set(token, exposure_us=saved)
            finally:
                dev.release(token)
            if was_live and dev.connected:
                dev.start_live()

    def _cal_take(self, token):
        st = self.settings
        measurer = FieldMeasurer() if st.cal_target == "field" else CentroidShift(st.cal_target)

        def take():
            if self._cal_abort.is_set():
                raise GuideAborted("calibration aborted")
            frame = self.device.expose(token, exposure_us=st.cal_exposure_s * 1e6)
            image = frame.array()
            self.bus.emit("camera.frame", frame=frame, image=image, source="guiding")
            return measurer.measure(image, frame)
        return take

    def _cal_guide(self, token):
        def guide(ra_ms, dec_ms):
            if not self.mount.guide(token, ra_ms, dec_ms, cancel=self._cal_abort):
                raise GuideAborted("calibration aborted" if self._cal_abort.is_set() else "the mount was stopped")
        return guide

    def _cal_report(self, stage, step, steps, shift):
        order = ("reference", "east", "west", "north", "south")
        fraction = (max(0, order.index(stage) - 1) + min(1.0, step / steps)) / 4 if stage != "reference" else 0.0
        self.bus.emit("guide.progress", stage=stage, step=step, steps=steps, fraction=fraction,
                      dx=float(shift[0]), dy=float(shift[1]))

    # --- sequences -------------------------------------------------------------------------------------
    def on_saved_frame(self, saved):
        """The Sequencer's frame hook (sequence.SavedFrame): measure, correct, dither, settle."""
        if not self.settings.sequence_enabled or saved.step.frame_type != "LIGHT":
            return
        run = self._run
        if run is None or run.token != saved.run:
            run = self._run = _Run(saved.run, self.settings)
            why = self.why_not(saved.frame.settings.bin)
            if why:
                self._end_run("failed", f"{why}; the sequence runs unguided")
                return
            self._state("sequence", "running", "correcting drift between frames")
        if not run.active:
            return
        try:
            self._guide_frame(run, saved)
        except Exception as e:     # noqa: BLE001 - the sequence goes on without guiding
            self._end_run("failed", f"{type(e).__name__}: {e}")

    def _end_run(self, state, message):
        run = self._run
        if run is not None and run.active:
            run.active = False
            self._state("sequence", state, message)

    def _on_sequence_finished(self, topic, **_):
        self._end_run("done", "")

    def _guide_frame(self, run, saved):
        s = saved.frame.settings
        key = (saved.image.shape, s.bin, s.roi)
        if key != run.key:
            why = self.why_not(s.bin)
            if why:
                return self._end_run("failed", f"{why}; the sequence runs unguided")
            run.new_reference(key)
        run.index += 1
        try:
            shift = run.measurer.measure(saved.image, saved.frame)
        except LostTarget as e:
            return self._frame_lost(run, str(e))
        run.lost = 0
        error = shift - run.aim
        times, px = self.calibration.split(error, self._declination())
        size = float(np.linalg.norm(error))
        settled = self._check_settled(run, size)
        self._publish("sequence", run.index, error, px, run.stats, counted=settled is not False, settled=settled,
                      aim=tuple(map(float, run.aim)), path=str(saved.path))
        why = run.watch.check(size)
        if why:
            return self._end_run("lost", why)
        if saved.more and run.active:
            self._between_frames(run, saved, times, px)

    def _frame_lost(self, run, message):
        run.lost += 1
        self._publish_lost("sequence", run.index, message)
        if run.lost >= self.settings.lost_limit:
            self._end_run("lost", f"no match in {run.lost} frames ({message}); the sequence runs unguided")
        else:
            self.bus.log(f"guiding: frame not measured ({message})", "warning")

    def _check_settled(self, run, size):
        """None: no dither to settle; else whether this frame is within settle_px of the new aim."""
        if not run.settling:
            return None
        run.settling = size > self.settings.settle_px
        self.bus.emit("guide.dither", state="unsettled" if run.settling else "settled", dx=float(run.aim[0]),
                      dy=float(run.aim[1]), error_px=size)
        return not run.settling

    def _between_frames(self, run, saved, times, px):
        st, reason = self.settings, "drift"
        run.since_dither += 1
        if st.dither_every and st.dither_px and run.since_dither >= st.dither_every and not run.settling:
            reason, aim = "dither", self._dither_offset()
            more_t, more_px = self.calibration.split(run.aim - aim, self._declination())
            times, px, run.aim = times + more_t, px + more_px, aim
            run.since_dither, run.settling = 0, True
            run.watch.reset()
            self.bus.emit("guide.dither", state="moving", dx=float(aim[0]), dy=float(aim[1]), error_px=None)
        token, skipped, sent = f"{self.OWNER}:{next(_IDS)}", "", (0, 0)
        try:
            self.mount.acquire(token)
            try:
                sent = self._correct(token, -times, px, reason, saved.cancel)
            finally:
                self.mount.release(token)
        except MountBusy as e:
            skipped = str(e)
            self.bus.log(f"guiding: no correction, {e}", "warning")
        self.bus.emit("guide.correction", source="sequence", index=run.index, time=time.time(), ra_ms=sent[0],
                      dec_ms=sent[1], reason=reason, skipped=skipped)
        if reason == "dither" and not skipped:
            self.mount.clock.wait(saved.cancel, st.settle_s)

    def _dither_offset(self):
        r, a = self.settings.dither_px * math.sqrt(self._rng.random()), self._rng.uniform(0, 2 * math.pi)
        return np.array([r * math.cos(a), r * math.sin(a)])

    # --- streams ---------------------------------------------------------------------------------------
    @property
    def guiding_stream(self):
        return self._roi is not None

    def start_roi(self, source="live"):
        """Guide on the frames published with `source` ("live" or "planetary") until that stream ends."""
        roi = self._roi
        if roi is not None:
            raise GuideError("a stream is already being guided")
        why = self.why_not()
        if why:
            raise GuideError(why)
        self._roi = roi = StreamGuide(self, source, f"{self.OWNER}:{next(_IDS)}")
        try:
            roi.start()
        except Exception:
            self._roi = None
            raise
        return roi

    def guide_stream(self, stream, on_frame=None):
        """Iterate a CameraDevice.open_stream() to its end, guiding on it; `on_frame(frame, image)`
        gets every frame. Returns how many frames there were."""
        roi, n = self.start_roi(source="stream"), 0
        try:
            for frame in stream:
                image = frame.array()
                roi.feed(frame, image)
                if on_frame is not None:
                    on_frame(frame, image)
                n += 1
        finally:
            roi.end("done", "")
            roi.wait(MAX_GUIDE_MS / 1000 + 1)
        return n

    def _on_camera_frame(self, topic, frame, image, source, **_):
        roi = self._roi
        if roi is not None and roi.source == source:
            roi.feed(frame, image)

    def _on_live(self, topic, running, **_):
        roi = self._roi
        if not running and roi is not None and roi.source == "live":
            roi.end("done", "live view ended")

    def _on_record(self, topic, state, **_):
        roi = self._roi
        if state != "running":
            if roi is not None and roi.source == "planetary":
                roi.end("done", "the recording ended")
        elif self.settings.roi_enabled:
            try:
                self.start_roi("planetary")
            except GuideError as e:
                self._state("roi", "failed", f"{e}; the recording runs unguided")
            except MountBusy as e:
                self._state("roi", "failed", f"{e}; the recording runs unguided")


class StreamGuide:
    """Keeps a target at its place in a stream of frames (see Guider). `feed` only leaves the newest
    frame for the guiding thread, so it never holds the stream up. Frames whose exposure began
    before the last correction ended are skipped."""
    STALL_S = 15.0                # no frame for this long: the stream is dead

    def __init__(self, guider: Guider, source, token):
        self.guider, self.source, self.token = guider, source, token
        self.measurer = CentroidMeasurer(guider.settings.roi_target)
        self.watch = Watchdog(guider.settings.max_error_px)
        self.stats = Stats()
        self.lock_position = None           # unbinned sensor pixels
        self.corrections = 0
        self.result = None                  # (state, message) once it is over
        self._cond = threading.Condition()
        self._newest = None
        self._halt = threading.Event()      # cuts a correction short
        self._samples = []
        self._moved_at = 0.0                # time.time() when the last correction ended
        self._last_ok = self._last_step = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="mosaic-guide", daemon=True)

    def start(self):
        self.guider.mount.acquire(self.token)
        self.guider._state("roi", "running", f"guiding on the {self.measurer.kind} ({self.source} frames)")
        self._thread.start()

    def feed(self, frame, image):
        with self._cond:
            self._newest = (frame, image)
            self._cond.notify()

    def end(self, state="stopped", message=""):
        """Finish; returns at once (wait() for the thread)."""
        with self._cond:
            if self.result is None:
                self.result = (state, message)
            self._halt.set()
            self._cond.notify()

    def wait(self, timeout=None):
        if self._thread is not threading.current_thread() and self._thread.ident is not None:
            self._thread.join(timeout)
        return not self._thread.is_alive()

    def _loop(self):
        try:
            while self.result is None:
                with self._cond:
                    ready = self._cond.wait_for(lambda: self._newest or self.result, timeout=self.STALL_S)
                    item, self._newest = self._newest, None
                if self.result is not None:
                    break
                if not ready:
                    self.end("lost", "no frames are coming")
                elif item[0].start_time >= self._moved_at:
                    self._frame(*item)
        except MountBusy as e:
            self.end("stopped", str(e))
        except Exception as e:     # noqa: BLE001 - reported; the stream itself is not affected
            self.end("failed", f"{type(e).__name__}: {e}")
        finally:
            g = self.guider
            g.mount.release(self.token)
            g._roi = None
            g._state("roi", *self.result)

    def _frame(self, frame, image):
        g, now = self.guider, time.monotonic()
        if self.lock_position is None:
            why = g.why_not(frame.settings.bin)
            if why:
                return self.end("failed", why)
        try:
            self._samples.append(self.measurer.position(image, frame))
            self._last_ok = now
        except LostTarget as e:
            self._samples.clear()
            if now - self._last_ok >= g.settings.lost_s:
                g._publish_lost("roi", self.corrections, str(e))
                self.end("lost", f"{e} for {g.settings.lost_s:g} s")
            return
        if self.lock_position is None or now - self._last_step >= g.settings.roi_interval_s:
            self._step(frame, np.median(self._samples, axis=0))
            self._samples.clear()
            self._last_step = time.monotonic()

    def _step(self, frame, position):
        g = self.guider
        if self.lock_position is None:
            geom = frame.geom
            centre = np.array([geom.x + (geom.w - 1) / 2, geom.y + (geom.h - 1) / 2])
            self.lock_position = centre if g.settings.roi_lock == "centre" else position
            self.watch.max_px = max(self.watch.max_px, 1.5 * float(np.linalg.norm(position - self.lock_position)))
        error = position - self.lock_position
        times, px = g.calibration.split(error, g._declination())
        g._publish("roi", self.corrections, error, px, self.stats)
        why = self.watch.check(float(np.linalg.norm(error)))
        if why:
            return self.end("lost", why)
        ra, dec = g._correct(self.token, -times, px, "roi", self._halt)
        if ra or dec:
            self.corrections += 1
            self._moved_at = time.time()
            g.bus.emit("guide.correction", source="roi", index=self.corrections, time=time.time(), ra_ms=ra, dec_ms=dec,
                       reason="roi", skipped="")
