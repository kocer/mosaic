"""Capture sequences: an ordered list of steps run by a worker thread."""
from __future__ import annotations

import dataclasses
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .storage import FRAME_TYPES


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


class Sequencer:
    """Runs a Sequence on a CameraDevice, saving each frame through Storage.

    States: idle -> running <-> paused -> (stopping) -> idle. Pause takes effect between frames;
    abort interrupts the current exposure.
    """
    OWNER = "sequence"

    def __init__(self, bus, device, storage):
        self.bus, self.device, self.storage = bus, device, storage
        self.state = "idle"
        self.sequence = None
        self._thread = None
        self._abort = threading.Event()
        self._resume = threading.Event()
        self._resume.set()

    def _set_state(self, state):
        self.state = state
        self.bus.emit("sequence.state", state=state, sequence=self.sequence)

    def start(self, sequence: Sequence):
        if self._thread is not None:
            raise RuntimeError("a sequence is already running")
        sequence.validate()
        self.device.acquire(self.OWNER)       # stops live view if it was running
        self.sequence = sequence
        self._abort.clear()
        self._resume.set()
        self._set_state("running")
        self._thread = threading.Thread(target=self._run, name="mosaic-sequence", daemon=True)
        self._thread.start()

    def pause(self):
        if self.state == "running":
            self._resume.clear()
            self._set_state("paused")

    def resume(self):
        if self.state == "paused":
            self._resume.set()
            self._set_state("running")

    def abort(self):
        if self._thread is None:
            return
        self._abort.set()
        self._resume.set()
        self._set_state("stopping")
        self.device.abort()

    def wait(self, timeout=None):
        t = self._thread
        if t is not None:
            t.join(timeout)
        return self._thread is None

    def _run(self):
        seq = self.sequence
        steps = [s for s in seq.steps if s.enabled]
        total, done = seq.frames_total, 0
        completed, message = False, ""
        t_start = time.monotonic()
        try:
            for si, step in enumerate(steps):
                target = step.target or seq.target or step.frame_type.lower()
                settings = step.camera_settings()
                for fi in range(step.count):
                    self._resume.wait()
                    if self._abort.is_set():
                        raise InterruptedError
                    if fi > 0 and step.delay_s:
                        if self._abort.wait(step.delay_s):
                            raise InterruptedError
                    frame = self.device.expose(self.OWNER, **(settings if fi == 0 else {}))
                    image = frame.array()
                    path = self.storage.save(frame, image, step.frame_type, target, extra=seq.headers or None)
                    done += 1
                    stats = {"min": int(image.min()), "max": int(image.max()), "mean": float(image.mean()),
                             "median": float(_median_sample(image))}
                    self.bus.emit("camera.frame", frame=frame, image=image, source="sequence")
                    self.bus.emit("sequence.saved", path=str(path), frame_type=step.frame_type, stats=stats)
                    elapsed = time.monotonic() - t_start
                    self.bus.emit("sequence.progress", step_index=si, frame_index=fi, step_count=len(steps),
                                  frames_done=done, frames_total=total,
                                  eta_s=elapsed / done * (total - done))
            completed, message = True, f"sequence finished: {done} frames"
        except Exception as e:
            if isinstance(e, InterruptedError) or self._abort.is_set():   # abort interrupts the exposure
                message = f"sequence aborted after {done} of {total} frames"
            else:
                message = f"sequence failed after {done} of {total} frames: {type(e).__name__}: {e}"
        finally:
            self.device.release(self.OWNER)
            self._thread = None
            self.bus.log(message, "info" if completed or self._abort.is_set() else "error")
            self.bus.emit("sequence.finished", completed=completed, message=message)
            self._set_state("idle")


def _median_sample(image):
    import numpy as np
    return np.median(image[::8, ::8])
