"""Shooting a mosaic: centre on each panel, run its capture sequence, remember what is done.

`MosaicRunner` drives a `pointing.Pointing` and a `sequence.Sequencer` from its own thread. For
each panel in the plan's route that is still "planned": centre on the panel centre
(`Pointing.center`, retried once if it fails, then the panel is marked failed and the run moves
on), then run the panel's sequence: the template's enabled LIGHT steps, target
"<plan name>_P<row><col>", FITS keywords naming the plan and the panel (MOSPLAN, MOSPANEL, ...).

Progress is a JSON file next to the plan (`<plan>.progress.json`), written after every saved
frame: panel state (planned / done / failed / skipped), frames taken, files, the centring
result. A restarted run continues where the last one stopped (a partly shot panel is centred
again and only its missing frames are taken). The file is tied to the plan's geometry
(`MosaicPlan.fingerprint`); a plan whose panels moved refuses an old progress file until it is
reset.

Before each centring the camera gets back the ROI and binning it had when the run started (the
sequence may use a small ROI that would not solve); they are restored at the end.
"""
from __future__ import annotations

import datetime as _dt
import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .mosaicplan import PANEL_STATES, MosaicPlan, _wrap90, _write_json, remaining_steps
from .sequence import Sequence
from .storage import safe_name


def progress_path(plan_path):
    p = Path(plan_path)
    return p.with_name(p.stem + ".progress.json")


@dataclass
class PanelProgress:
    state: str = "planned"
    frames: int = 0                 # LIGHT frames saved for this panel
    attempts: int = 0               # centring runs
    message: str = ""
    files: list = field(default_factory=list)
    solved: dict | None = None      # ra, dec, rotation_deg, residual_arcsec of the last centring
    updated: str = ""


class Progress:
    """Per-panel progress of one plan, persisted as JSON (atomic writes)."""

    def __init__(self, path, fingerprint, panels):
        self.path = Path(path) if path else None
        self.fingerprint = fingerprint
        self.panels: dict[str, PanelProgress] = panels
        self._lock = threading.RLock()

    @classmethod
    def fresh(cls, plan: MosaicPlan, path=None):
        return cls(path, plan.fingerprint(), {p.id: PanelProgress() for p in plan.panels()})

    @classmethod
    def load(cls, path, plan: MosaicPlan):
        """The progress stored at `path`, or a fresh one if there is none. Raises ValueError if the
        file belongs to another layout (see `matches`)."""
        path = Path(path)
        if not path.exists():
            return cls.fresh(plan, path)
        raw = json.loads(path.read_text())
        known = set(PanelProgress.__dataclass_fields__)
        panels = {pid: PanelProgress(**{k: v for k, v in d.items() if k in known})
                  for pid, d in raw.get("panels", {}).items()}
        prog = cls(path, raw.get("fingerprint", ""), panels)
        if not prog.matches(plan):
            raise ValueError(f"{path.name} belongs to a different panel layout; reset the progress to start over")
        return prog

    def matches(self, plan):
        return self.fingerprint == plan.fingerprint() and set(self.panels) == {p.id for p in plan.panels()}

    def save(self):
        if self.path is None:
            return
        with self._lock:
            data = {"fingerprint": self.fingerprint, "saved": _now(),
                    "panels": {pid: asdict(pp) for pid, pp in self.panels.items()}}
            _write_json(self.path, data)

    def reset(self, plan: MosaicPlan):
        """Start over (files already saved stay where they are)."""
        with self._lock:
            self.fingerprint = plan.fingerprint()
            self.panels = {p.id: PanelProgress() for p in plan.panels()}
        self.save()

    def set_state(self, pid, state, message=""):
        if state not in PANEL_STATES:
            raise ValueError(f"state must be one of {', '.join(PANEL_STATES)}")
        with self._lock:
            pp = self.panels[pid]
            pp.state, pp.message, pp.updated = state, message, _now()
        self.save()

    def frames_done(self):
        return {pid: pp.frames for pid, pp in self.panels.items()}

    def count(self, state):
        return sum(1 for pp in self.panels.values() if pp.state == state)


class MosaicError(RuntimeError):
    pass


class MosaicRunner:
    """States: idle -> running <-> paused -> (stopping) -> idle. Pause takes effect inside a
    panel's sequence (between frames) or, while centring, once the centring is over."""

    def __init__(self, bus, pointing, sequencer, tolerance_arcsec=60.0, max_iterations=5, solve_exposure_s=2.0,
                 center_attempts=2, rotation_warn_deg=5.0, center_method="sync"):
        self.bus, self.pointing, self.sequencer = bus, pointing, sequencer
        self.tolerance_arcsec = tolerance_arcsec
        self.max_iterations = max_iterations
        self.solve_exposure_s = solve_exposure_s
        self.center_attempts = center_attempts
        self.rotation_warn_deg = rotation_warn_deg
        self.center_method = center_method
        self.state = "idle"
        self.plan: MosaicPlan | None = None
        self.progress: Progress | None = None
        self.current = None                 # panel id being centred or shot
        self.stage = None                   # "centring" / "capturing"
        self._steps = []
        self._thread = None
        self._lock = threading.RLock()
        self._abort = threading.Event()
        self._skip = threading.Event()
        self._resume = threading.Event()
        self._resume.set()
        self._seq_done = threading.Event()
        self._seq_result = (False, "")
        self._capturing = None              # Sequence object of the panel being shot
        bus.subscribe("sequence.saved", self._on_saved)
        bus.subscribe("sequence.finished", self._on_finished)

    @property
    def running(self):
        return self._thread is not None

    # --- control ---------------------------------------------------------------------------------
    def start(self, plan: MosaicPlan, plan_path=None, template: Sequence | None = None, progress: Progress | None = None):
        """Shoot the plan's remaining panels. `plan_path` locates the progress file (none: progress
        is kept in memory only)."""
        if self._thread is not None:
            raise MosaicError("a mosaic is already running")
        plan.validate()
        template = template or plan.template_sequence()
        steps = [s for s in (template.steps if template else []) if s.enabled and s.frame_type == "LIGHT"]
        if not steps:
            raise MosaicError("the capture template has no enabled LIGHT steps")
        for s in steps:
            s.validate()
        if self.pointing.busy:
            raise MosaicError("plate solving is busy")
        if self.sequencer.state != "idle":
            raise MosaicError("a sequence is running")
        self.pointing.mount.require()
        self.pointing.device.require()
        if progress is None:
            progress = Progress.load(progress_path(plan_path), plan) if plan_path else Progress.fresh(plan)
        elif not progress.matches(plan):
            raise MosaicError("the progress belongs to a different panel layout")
        self.plan, self.progress, self._steps = plan, progress, steps
        self._abort.clear()
        self._skip.clear()
        self._resume.set()
        self._set_state("running")
        self._thread = threading.Thread(target=self._run, name="mosaic-runner", daemon=True)
        self._thread.start()

    def pause(self):
        with self._lock:
            if self.state != "running":
                return
            self._resume.clear()
            if self._capturing is not None:
                self.sequencer.pause()
            self._set_state("paused")

    def resume(self):
        with self._lock:
            if self.state != "paused":
                return
            self._resume.set()
            if self.sequencer.state == "paused":
                self.sequencer.resume()
            self._set_state("running")

    def abort(self):
        """Stop now: the centring, the exposure and the sequence are interrupted. Frames already
        saved count; the current panel stays planned and is continued by the next run."""
        with self._lock:
            if self._thread is None:
                return
            self._abort.set()
            self._resume.set()
            self._set_state("stopping")
            self._interrupt()

    def skip(self, pid=None):
        """Skip a panel: the current one (pid None or its id) is interrupted and the run goes on
        with the next; another panel is marked skipped and left out."""
        with self._lock:
            if pid is None or pid == self.current:
                if self.current is None:
                    return
                self._skip.set()
                self._interrupt()
                return
            if self.progress is None:
                raise MosaicError("no plan loaded")
            self.progress.set_state(pid, "skipped", "skipped by the user")
            self._emit_panel(pid, "skipped")

    def redo(self, pid):
        """Shoot a panel again from scratch (its files stay on disk). During a run, the panel is
        taken up after the current one."""
        with self._lock:
            if self.progress is None:
                raise MosaicError("no plan loaded")
            if pid == self.current:
                raise MosaicError(f"{pid} is being shot")
            pp = self.progress.panels[pid]
            pp.frames, pp.files, pp.attempts, pp.solved = 0, [], 0, None
            self.progress.set_state(pid, "planned", "to be shot again")
            self._emit_panel(pid, "planned")

    def load(self, plan: MosaicPlan, plan_path=None):
        """Attach a plan (and its stored progress) without running it, so its panels can be
        skipped or redone; returns the Progress."""
        if self._thread is not None:
            raise MosaicError("a mosaic is running")
        self.plan = plan
        self.progress = Progress.load(progress_path(plan_path), plan) if plan_path else Progress.fresh(plan)
        return self.progress

    def wait(self, timeout=None):
        t = self._thread
        if t is not None:
            t.join(timeout)
        return self._thread is None

    def _interrupt(self):
        if self.stage == "centring":
            self.pointing.abort()
        elif self._capturing is not None:
            self.sequencer.abort()

    # --- the run ---------------------------------------------------------------------------------
    def _run(self):
        plan, prog = self.plan, self.progress
        dev = self.pointing.device
        solve_settings = None
        message, completed = "", False
        try:
            s = dev.settings
            solve_settings = {"roi": s.roi, "bin": s.bin}
            if dev.live:
                dev.stop_live()
            self.bus.log(f"mosaic {plan.name}: {plan.rows}x{plan.cols} panels, "
                         f"{prog.count('done')} done already")
            while True:
                self._resume.wait()
                if self._abort.is_set():
                    break
                panel = next((p for p in plan.ordered_panels() if prog.panels[p.id].state == "planned"), None)
                if panel is None:
                    completed = True
                    break
                self._shoot(panel, solve_settings)
        except Exception as e:      # noqa: BLE001 - reported; the progress file keeps what was done
            message = f"mosaic {plan.name} stopped: {type(e).__name__}: {e}"
        finally:
            self.current = self.stage = None
            self._capturing = None
            if solve_settings is not None:
                self._restore(solve_settings)
            prog.save()
            done = [pid for pid, pp in prog.panels.items() if pp.state == "done"]
            failed = [pid for pid, pp in prog.panels.items() if pp.state == "failed"]
            skipped = [pid for pid, pp in prog.panels.items() if pp.state == "skipped"]
            aborted = self._abort.is_set()
            if not message:
                if aborted:
                    message = f"mosaic {plan.name} aborted: {len(done)} of {len(prog.panels)} panels done"
                else:
                    message = (f"mosaic {plan.name} finished: {len(done)} of {len(prog.panels)} panels done"
                               + (f", failed {', '.join(failed)}" if failed else "")
                               + (f", skipped {', '.join(skipped)}" if skipped else ""))
            completed = completed and not aborted
            self._thread = None
            self.bus.log(message, "info" if completed or aborted else "error")
            self.bus.emit("mosaic.finished", completed=completed, aborted=aborted, message=message,
                          done=done, failed=failed, skipped=skipped)
            self._set_state("idle")

    def _shoot(self, panel, solve_settings):
        plan, prog = self.plan, self.progress
        pp = prog.panels[panel.id]
        self._skip.clear()
        self.current = panel.id
        # --- centre ---
        result = None
        for attempt in range(1, max(1, self.center_attempts) + 1):
            if self._abort.is_set() or self._skip.is_set():
                break               # pressed between two operations: Pointing would not see it
            self.stage = "centring"
            self._emit_panel(panel.id, "centring", attempt=attempt)
            self._restore(solve_settings)
            result = self.pointing.center(panel.ra, panel.dec, tolerance_arcsec=self.tolerance_arcsec,
                                          max_iterations=self.max_iterations, exposure_s=self.solve_exposure_s,
                                          method=self.center_method)
            pp.attempts += 1
            if result.success or self._abort.is_set() or self._skip.is_set():
                break
            if attempt < self.center_attempts:
                self.bus.log(f"mosaic {panel.id}: {result.message}; trying again", "warning")
        self.stage = None
        if self._abort.is_set():
            self._emit_panel(panel.id, "planned", message="aborted")
            return
        if self._skip.is_set():
            prog.set_state(panel.id, "skipped", "skipped by the user")
            self._emit_panel(panel.id, "skipped")
            return
        if not result.success:
            prog.set_state(panel.id, "failed", result.message)
            self.bus.log(f"mosaic {panel.id} failed: {result.message}", "error")
            self._emit_panel(panel.id, "failed", message=result.message)
            return
        sol = result.solved
        pp.solved = {"ra": sol.ra, "dec": sol.dec, "rotation_deg": sol.solution.rotation_deg,
                     "flipped": sol.solution.flipped, "residual_arcsec": result.residual_arcsec,
                     "width_deg": sol.solution.width_deg, "height_deg": sol.solution.height_deg}
        prog.save()
        off = _wrap90(sol.solution.rotation_deg - plan.grid_pa_deg)
        if abs(off) > self.rotation_warn_deg:
            self.bus.log(f"mosaic {panel.id}: the camera is at {sol.solution.rotation_deg:.1f}°, the plan at "
                         f"{plan.grid_pa_deg:.1f}° ({off:+.1f}°): the overlaps will differ from the plan", "warning")
        # --- shoot ---
        self._resume.wait()                 # a pause pressed while centring holds here
        if self._abort.is_set() or self._skip.is_set():
            if self._skip.is_set():
                prog.set_state(panel.id, "skipped", "skipped by the user")
                self._emit_panel(panel.id, "skipped")
            return
        steps = remaining_steps(self._steps, pp.frames)
        if not steps:
            prog.set_state(panel.id, "done", "all frames were already taken")
            self._emit_panel(panel.id, "done")
            return
        seq = Sequence(name=f"{plan.name} {panel.id}", target=f"{plan.name}_{panel.id}", steps=steps,
                       headers=panel_headers(plan, panel, result.residual_arcsec))
        self._seq_done.clear()
        with self._lock:
            self.stage = "capturing"
            self._capturing = seq
            self._emit_panel(panel.id, "capturing")
            try:
                self.sequencer.start(seq)
            except Exception as e:   # noqa: BLE001 - this panel fails, the run goes on
                self._capturing = None
                self.stage = None
                prog.set_state(panel.id, "failed", f"sequence: {e}")
                self._emit_panel(panel.id, "failed", message=f"sequence: {e}")
                return
            if not self._resume.is_set():
                self.sequencer.pause()
        self._seq_done.wait()
        with self._lock:
            self._capturing = None
            self.stage = None
        completed, msg = self._seq_result
        if completed:
            prog.set_state(panel.id, "done", msg)
            self._emit_panel(panel.id, "done")
        elif self._skip.is_set():
            prog.set_state(panel.id, "skipped", "skipped by the user")
            self._emit_panel(panel.id, "skipped")
        elif self._abort.is_set():
            self._emit_panel(panel.id, "planned", message="aborted")
        else:
            prog.set_state(panel.id, "failed", msg)
            self._emit_panel(panel.id, "failed", message=msg)

    def _restore(self, settings):
        dev = self.pointing.device
        try:
            if dev.connected and (dev.settings.roi != settings["roi"] or dev.settings.bin != settings["bin"]):
                dev.set(**settings)
        except Exception as e:     # noqa: BLE001 - centring reports what follows
            self.bus.log(f"could not restore the camera's ROI/binning: {e}", "warning")

    # --- events ----------------------------------------------------------------------------------
    def _on_saved(self, topic, path, frame_type, **_):
        seq = self._capturing
        if seq is None or frame_type != "LIGHT" or self.current is None:
            return
        pid = self.current
        pp = self.progress.panels[pid]
        with self.progress._lock:
            pp.frames += 1
            pp.files.append(str(path))
            pp.updated = _now()
        self.progress.save()
        self._emit_panel(pid, "capturing")

    def _on_finished(self, topic, completed, message, **_):
        if self._capturing is not None:
            self._seq_result = (completed, message)
            self._seq_done.set()

    def _set_state(self, state):
        self.state = state
        self.bus.emit("mosaic.state", state=state, plan=self.plan, panel=self.current)

    def frames_total(self):
        return sum(s.count for s in self._steps)

    def _emit_panel(self, pid, state, attempt=None, message=""):
        pp = self.progress.panels[pid]
        total = self.frames_total()
        self.bus.emit("mosaic.panel", panel=pid, state=state, frames_done=pp.frames, frames_total=total,
                      attempt=attempt, message=message or pp.message, solved=pp.solved)
        prog = self.progress
        self.bus.emit("mosaic.progress", panels_done=prog.count("done"), panels_total=len(prog.panels),
                      frames_done=sum(p.frames for p in prog.panels.values()),
                      frames_total=total * len(prog.panels), current=self.current)


def panel_headers(plan: MosaicPlan, panel, residual_arcsec=None):
    """FITS keywords recording which plan and panel a frame belongs to."""
    h = {"MOSPLAN": (safe_name(plan.name), "mosaic plan"), "MOSPANEL": (panel.id, "mosaic panel id (P<row><col>)"),
         "MOSROW": (panel.row + 1, "panel row, 1 = top"), "MOSCOL": (panel.col + 1, "panel column, 1 = left"),
         "MOSNROW": (plan.rows, "mosaic rows"), "MOSNCOL": (plan.cols, "mosaic columns"),
         "MOSOVLAP": (round(plan.overlap, 4), "planned overlap fraction"),
         "MOSPRA": (round(panel.ra, 6), "[deg] planned panel centre RA J2000"),
         "MOSPDEC": (round(panel.dec, 6), "[deg] planned panel centre Dec J2000"),
         "MOSCRA": (round(plan.ra, 6), "[deg] mosaic centre RA J2000"),
         "MOSCDEC": (round(plan.dec, 6), "[deg] mosaic centre Dec J2000"),
         "MOSROT": (round(plan.grid_pa_deg, 3), "[deg] planned PA of image +y"),
         "MOSFP": (plan.fingerprint(), "mosaic layout fingerprint")}
    if residual_arcsec is not None:
        h["MOSCRES"] = (round(residual_arcsec, 1), "[arcsec] centring residual")
    if plan.object:
        h["MOSOBJ"] = (safe_name(plan.object), "catalogue object of the plan")
    return h


def _now():
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
