"""Capture sequences: an ordered list of steps run by a worker thread."""
from __future__ import annotations

import dataclasses
import itertools
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .storage import FRAME_TYPES

_RUN_IDS = itertools.count(1)        # camera owner tokens are unique in the process


@dataclass
class Step:
    frame_type: str = "LIGHT"
    count: int = 10
    exposure_s: float = 1.0
    gain: int = 30
    offset: int = 0
    bits: int = 16
    bin: int = 1
    roi: Optional[Tuple[int, int, int, int]] = None
    target: str = ""                  # empty: the sequence's target
    delay_s: float = 0.0              # pause between frames of this step
    enabled: bool = True

    def validate(self):
        if self.frame_type not in FRAME_TYPES:
            raise ValueError(f"frame type must be one of {', '.join(FRAME_TYPES)}")
        if self.count < 1:
            raise ValueError("count must be >= 1")
        if self.exposure_s <= 0 and self.frame_type != "BIAS":
            raise ValueError("exposure must be > 0")
        if self.delay_s < 0:
            raise ValueError("delay must be >= 0")
        if self.roi is not None:
            self.roi = tuple(int(v) for v in self.roi)
        self.camera_settings()  # lets qhy178 reject bad gain/offset/bits/bin/ROI now
        return self

    def camera_settings(self) -> dict:
        from qhy178 import Settings
        exposure_s = min(self.exposure_s, 0.0001) if self.frame_type == "BIAS" else self.exposure_s
        s = dict(bits=self.bits, gain=int(self.gain), offset=int(self.offset),
                 exposure_us=max(exposure_s * 1e6, 1.0), bin=int(self.bin), roi=self.roi)
        Settings(**s).validate()
        return s


@dataclass
class Sequence:
    name: str = "sequence"
    target: str = ""
    steps: List[Step] = field(default_factory=list)
    headers: Dict[str, object] = field(default_factory=dict)   # extra FITS keywords for every frame

    @property
    def frames_total(self):
        return sum(s.count for s in self.steps if s.enabled)

    def validate(self):
        if not any(s.enabled for s in self.steps):
            raise ValueError("the sequence has no enabled steps")
        for i, s in enumerate(self.steps, 1):
            try:
                s.validate()
            except ValueError as e:
                raise ValueError(f"step {i}: {e}") from None
            if s.frame_type in ("LIGHT", "FLAT") and not (s.target or self.target):
                raise ValueError(f"step {i}: {s.frame_type} frames need a target name")
        return self

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Sequence":
        raw = json.loads(text)
        known = {f.name for f in dataclasses.fields(Step)}
        steps = [Step(**{k: v for k, v in s.items() if k in known}) for s in raw.get("steps", [])]
        return cls(name=raw.get("name", "sequence"), target=raw.get("target", ""), steps=steps,
                   headers={k: tuple(v) if isinstance(v, list) else v       # (value, comment) pairs
                            for k, v in (raw.get("headers") or {}).items()})

    def save(self, path):
        Path(path).write_text(self.to_json())

    @classmethod
    def load(cls, path) -> "Sequence":
        return cls.from_json(Path(path).read_text())


@dataclass
class SavedFrame:
    """What a frame hook gets: the frame just saved and where the run stands."""
    run: str                          # the run's camera owner token: one per run
    sequence: Sequence
    step: Step
    frame: object                     # qhy178.Frame
    image: object                     # ndarray
    path: Path
    more: bool                        # another frame of the run follows
    cancel: threading.Event           # set when the run is aborted: return at once


class SequenceBusy(RuntimeError):
    """The sequencer is running something, or its run belongs to another controller."""


class Sequencer:
    """Runs a Sequence on a CameraDevice, saving each frame through Storage.

    States: idle -> running <-> paused -> (stopping) -> idle. Pause takes effect between frames;
    abort interrupts the current exposure; stop ends the run after the current frame.

    `start` is atomic: of two concurrent calls exactly one succeeds. Each run holds the camera
    under its own owner token ("sequence:<n>"), so a run that ends can never release the camera
    for another. A run started with a `controller` (MosaicRunner passes "mosaic") can only be
    paused, resumed, stopped or aborted by a caller naming the same controller; anyone else gets
    SequenceBusy.

    `add_frame_hook(fn)`: fn(SavedFrame) is called on the run's thread after every saved frame
    (after `sequence.saved`); the next exposure starts when it returns, so whatever it does (the
    guider's correction, a dither and its settling) happens between exposures. A hook never touches
    the camera, returns promptly once `cancel` is set, and cannot fail the run: its exceptions are
    logged.
    """
    OWNER = "sequence"

    def __init__(self, bus, device, storage):
        self.bus, self.device, self.storage = bus, device, storage
        self.state = "idle"
        self.sequence = None
        self.controller = None              # who may pause/stop/abort the current run (None: anyone)
        self.owner = None                   # the camera owner token of the current run
        self._thread = None
        self._start_lock = threading.Lock()
        self._abort = threading.Event()
        self._stop = threading.Event()
        self._resume = threading.Event()
        self._resume.set()
        self._frame_hooks = []

    def add_frame_hook(self, fn):
        """Returns a function that removes the hook."""
        self._frame_hooks.append(fn)
        return lambda: self._frame_hooks.remove(fn) if fn in self._frame_hooks else None

    def _run_frame_hooks(self, saved: SavedFrame):
        for fn in list(self._frame_hooks):
            if self._abort.is_set():
                return
            try:
                fn(saved)
            except Exception as e:     # noqa: BLE001 - guiding trouble must not end the run
                self.bus.log(f"frame hook failed: {type(e).__name__}: {e}", "error")

    def _set_state(self, state, sequence=None):
        self.state = state
        self.bus.emit("sequence.state", state=state, sequence=sequence if sequence is not None else self.sequence)

    def start(self, sequence: Sequence, controller=None):
        """Validate and start `sequence` on a worker thread. Raises SequenceBusy if a run is in
        progress, CameraBusy if the camera is held by someone else, ValueError for a bad sequence."""
        with self._start_lock:
            if self._thread is not None:
                raise SequenceBusy("a sequence is already running")
            sequence.validate()
            token = f"{self.OWNER}:{next(_RUN_IDS)}"
            self.device.acquire(token)       # stops live view if it was running
            self.sequence, self.controller, self.owner = sequence, controller, token
            self._abort.clear()
            self._stop.clear()
            self._resume.set()
            self._thread = threading.Thread(target=self._run, args=(sequence, token), name="mosaic-sequence",
                                            daemon=True)
            self._set_state("running")
            self._thread.start()
        return token

    def _check_controller(self, controller):
        if self.controller is not None and controller != self.controller:
            raise SequenceBusy(f"this sequence is run by the {self.controller}; use its controls")

    # pause/resume/stop/abort hold the start lock: they act on the run in progress, never on one
    # that has just ended (whose "idle" they would overwrite) or on the next one
    def pause(self, controller=None):
        with self._start_lock:
            if self._thread is None or self.state != "running":
                return
            self._check_controller(controller)
            self._resume.clear()
            self._set_state("paused")

    def resume(self, controller=None):
        with self._start_lock:
            if self._thread is None or self.state != "paused":
                return
            self._check_controller(controller)
            self._resume.set()
            self._set_state("running")

    def stop(self, controller=None):
        """End the run once the current frame is saved (a paused run ends at once)."""
        with self._start_lock:
            if self._thread is None:
                return
            self._check_controller(controller)
            self._stop.set()
            self._resume.set()
            self._set_state("stopping")

    def abort(self, controller=None):
        """Interrupt the exposure and end the run (frames already saved stay)."""
        with self._start_lock:
            if self._thread is None:
                return
            self._check_controller(controller)
            self._abort.set()
            self._resume.set()
            self._set_state("stopping")
            owner = self.owner
        self.device.abort(owner)

    def wait(self, timeout=None):
        t = self._thread
        if t is not None:
            t.join(timeout)
        return self._thread is None

    def _run(self, seq, token):
        steps = [s for s in seq.steps if s.enabled]
        total, done = seq.frames_total, 0
        completed, message, error = False, "", None
        t_start = time.monotonic()
        try:
            for si, step in enumerate(steps):
                target = step.target or seq.target or step.frame_type.lower()
                settings = step.camera_settings()
                for fi in range(step.count):
                    self._resume.wait()
                    if self._abort.is_set() or self._stop.is_set():
                        raise InterruptedError
                    if fi > 0 and step.delay_s:
                        if self._abort.wait(step.delay_s):
                            raise InterruptedError
                    frame = self.device.expose(token, **(settings if fi == 0 else {}))
                    image = frame.array()
                    path = self.storage.save(frame, image, step.frame_type, target, extra=seq.headers or None)
                    done += 1
                    stats = {"min": int(image.min()), "max": int(image.max()), "mean": float(image.mean()),
                             "median": float(_median_sample(image))}
                    self.bus.emit("camera.frame", frame=frame, image=image, source="sequence")
                    self.bus.emit("sequence.saved", path=str(path), frame_type=step.frame_type, stats=stats,
                                  sequence=seq)
                    elapsed = time.monotonic() - t_start
                    self.bus.emit("sequence.progress", step_index=si, frame_index=fi, step_count=len(steps),
                                  frames_done=done, frames_total=total,
                                  eta_s=elapsed / done * (total - done))
                    self._run_frame_hooks(SavedFrame(token, seq, step, frame, image, path,
                                                     done < total and not self._stop.is_set(), self._abort))
            completed, message = True, f"sequence finished: {done} frames"
        except Exception as e:
            if isinstance(e, InterruptedError) or self._abort.is_set() or self._stop.is_set():
                # abort interrupts the exposure
                how = "aborted" if self._abort.is_set() or not self._stop.is_set() else "stopped"
                message = f"sequence {how} after {done} of {total} frames"
            else:
                error = e
                message = f"sequence failed after {done} of {total} frames: {type(e).__name__}: {e}"
        finally:
            aborted = not completed and error is None
            self.device.release(token)
            with self._start_lock:
                self._thread = None
                self.controller = self.owner = None
                # "idle" under the lock and before "finished": the next run's "running" (a start
                # waits for this lock; the mosaic starts on `sequence.finished`) comes after it
                self._set_state("idle", seq)
            self.bus.log(message, "info" if completed or aborted else "error")
            self.bus.emit("sequence.finished", completed=completed, aborted=aborted, message=message, error=error,
                          sequence=seq)


def _median_sample(image):
    import numpy as np
    return np.median(image[::8, ::8])
