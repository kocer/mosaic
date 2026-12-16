"""Shooting a mosaic: centre on each panel, run its capture sequence, remember what is done.

`MosaicRunner` drives a `pointing.Pointing` and a `sequence.Sequencer` from its own thread. For
each panel in the plan's route that is still "planned": centre on the panel centre
(`Pointing.center`, retried once if it fails, then the panel is marked failed and the run moves
on), then run the panel's sequence: the template's enabled LIGHT steps, target
"<plan name>_P<row><col>", FITS keywords naming the plan and the panel (MOSPLAN, MOSPANEL, ...).
A failure that is not the panel's (camera or mount gone, solver unavailable, USB stream error,
`max_consecutive_failures` panels failing in a row) stops the run instead and leaves the panels
planned; `retry_failed()` puts failed panels back to planned without forgetting their frames.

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

from qhy178.camera import StreamError

from .camera import CameraBusy
from .mosaicplan import PANEL_STATES, MosaicPlan, _wrap90, _write_json, remaining_steps
from .pointing import PointingBusy
from .sequence import Sequence, SequenceBusy
from .solver import SolverUnavailable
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
    panel's sequence (after the frame being exposed) or, while centring, once the centring is
    over; a paused panel is centred again on resume (the telescope may have drifted or been moved),
    and only its missing frames are taken.

    Failures that are not the panel's fault (camera or mount gone, the solver unavailable, a USB
    stream error, the camera or Pointing held by someone else, `max_consecutive_failures` panels
    failing in a row) stop the run; the panel being shot stays planned, so the next run continues
    there. The run's sequences are started with controller "mosaic": the Sequencer refuses pause,
    abort and stop from anyone else."""
    CONTROLLER = "mosaic"

    def __init__(self, bus, pointing, sequencer, tolerance_arcsec=60.0, max_iterations=5, solve_exposure_s=2.0,
                 center_attempts=2, rotation_warn_deg=5.0, center_method="sync", max_consecutive_failures=3):
        self.bus, self.pointing, self.sequencer = bus, pointing, sequencer
        self.tolerance_arcsec = tolerance_arcsec
        self.max_iterations = max_iterations
        self.solve_exposure_s = solve_exposure_s
        self.center_attempts = center_attempts
        self.rotation_warn_deg = rotation_warn_deg
        self.center_method = center_method
        self.max_consecutive_failures = max_consecutive_failures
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
        self._recentre = threading.Event()  # paused since the panel was centred: centre it again
        self._centre_cancel = threading.Event()     # the running centring's cancel event
        self._seq_done = threading.Event()
        self._seq_result = (False, False, "", None)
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
        self._recentre.clear()
        self._resume.set()
        self._set_state("running")
        self._thread = threading.Thread(target=self._run, name="mosaic-runner", daemon=True)
        self._thread.start()

    def pause(self):
        with self._lock:
            if self.state != "running":
                return
            self._resume.clear()
            self._recentre.set()
            if self._capturing is not None:
                self.sequencer.pause(self.CONTROLLER)
            self._set_state("paused")

    def resume(self):
        """Go on. A panel paused during its sequence ends that sequence (after the frame being
        exposed), is centred again and then gets its missing frames."""
        with self._lock:
            if self.state != "paused":
                return
            self._resume.set()
            if self._capturing is not None:
                self.sequencer.stop(self.CONTROLLER)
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

    def retry_failed(self):
        """Put every failed panel back to planned, keeping the frames it already has: the next
        run (or this one, if running) centres it again and takes only its missing frames. Returns
        the panel ids."""
        with self._lock:
            if self.progress is None:
                raise MosaicError("no plan loaded")
            pids = [pid for pid, pp in self.progress.panels.items() if pp.state == "failed"]
            for pid in pids:
                self.progress.panels[pid].attempts = 0
                self.progress.set_state(pid, "planned", "to be tried again")
                self._emit_panel(pid, "planned")
        return pids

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
        """Call with self._lock held, after setting _abort or _skip."""
        self._centre_cancel.set()           # also reaches a centring that has not begun yet
        if self.stage == "centring":
            self.pointing.abort()
        elif self._capturing is not None:
            self.sequencer.abort(self.CONTROLLER)

    def _aborted_elsewhere(self, what):
        """The centring or the sequence was aborted by someone else (Mount panel, shutdown):
        that is an abort of the run, not a failure of the panel."""
        with self._lock:
            if self._abort.is_set() or self._skip.is_set():
                return
            self.bus.log(f"mosaic: {what} was aborted outside the mosaic; stopping the run", "warning")
            self._abort.set()
            self._resume.set()
            self._set_state("stopping")

    # --- the run ---------------------------------------------------------------------------------
    def _run(self):
        plan, prog = self.plan, self.progress
        dev = self.pointing.device
        solve_settings = None
        message, completed, stopped = "", False, ""
        streak = []                         # panels failed in a row
        shooting = None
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
                stopped = self._devices_missing()
                if stopped:
                    break
                shooting = panel.id
                try:
                    outcome, why = self._shoot(panel, solve_settings)
                finally:
                    with self._lock:        # between panels there is nothing to skip
                        self.current = None
                shooting = None
                if outcome == "stop":
                    stopped = why
                    break
                if outcome == "failed":
                    streak.append(panel.id)
                    if self.max_consecutive_failures and len(streak) >= self.max_consecutive_failures:
                        stopped = self._systemic_streak(streak, why)
                        break
                elif outcome == "done":
                    streak = []
        except Exception as e:      # noqa: BLE001 - reported; the progress file keeps what was done
            message = f"mosaic {plan.name} stopped: {type(e).__name__}: {e}"
            if shooting is not None:
                self._emit_panel(shooting, "planned", message=message)
        finally:
            if self.sequencer.controller == self.CONTROLLER:     # never leave a sequence of ours behind
                self.sequencer.abort(self.CONTROLLER)
                self.sequencer.wait(30)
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
                elif stopped:
                    message = (f"mosaic {plan.name} stopped: {stopped}; {len(done)} of {len(prog.panels)} panels "
                               f"done, the rest stay planned for the next run")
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

    def _devices_missing(self):
        if not self.pointing.device.connected:
            return "the camera is not connected"
        if not self.pointing.mount.connected:
            return "the mount is not connected"
        return ""

    def _systemic(self, error):
        """Why `error` (raised while centring or shooting a panel) is not that panel's fault, so
        the run must stop; "" if it may be the panel's (clouds, a target below the horizon...)."""
        missing = self._devices_missing()
        if missing:
            return missing
        if error is None:
            return ""
        if isinstance(error, SolverUnavailable):
            return f"plate solving is unavailable: {error}"
        if isinstance(error, (CameraBusy, SequenceBusy, PointingBusy)):
            return f"{error}"
        if isinstance(error, (StreamError, OSError)):     # USB stream, timeouts, a full disk
            return f"{type(error).__name__}: {error}"
        return ""

    def _systemic_streak(self, streak, why):
        """`streak` panels failed in a row: put them back to planned (the cause is most likely
        not the panels) and return the reason to stop."""
        for pid in streak:
            self.progress.set_state(pid, "planned", f"reset: {len(streak)} panels failed in a row")
            self._emit_panel(pid, "planned")
        return f"{len(streak)} panels failed in a row (last: {why})"

    def _shoot(self, panel, solve_settings):
        """Centre and shoot one panel; returns (outcome, message), outcome "done", "failed",
        "skipped", "aborted" or "stop" (a systemic failure: the panel stays planned)."""
        plan, prog = self.plan, self.progress
        pp = prog.panels[panel.id]
        with self._lock:                    # a skip from now on is for this panel
            self._skip.clear()
            self.current = panel.id
        while True:
            self._recentre.clear()
            # --- centre ---
            result, why = self._centre(panel, solve_settings)
            if self._abort.is_set():
                self._emit_panel(panel.id, "planned", message="aborted")
                return "aborted", ""
            if self._skip.is_set():
                prog.set_state(panel.id, "skipped", "skipped by the user")
                self._emit_panel(panel.id, "skipped")
                return "skipped", ""
            if why:
                self._emit_panel(panel.id, "planned", message=why)
                return "stop", why
            if not result.success:
                prog.set_state(panel.id, "failed", result.message)
                self.bus.log(f"mosaic {panel.id} failed: {result.message}", "error")
                self._emit_panel(panel.id, "failed", message=result.message)
                return "failed", result.message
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
            steps = remaining_steps(self._steps, pp.frames)
            if not steps:
                prog.set_state(panel.id, "done", "all frames were already taken")
                self._emit_panel(panel.id, "done")
                return "done", ""
            seq = Sequence(name=f"{plan.name} {panel.id}", target=f"{plan.name}_{panel.id}", steps=steps,
                           headers=panel_headers(plan, panel, result.residual_arcsec))
            self._seq_done.clear()
            error = None
            with self._lock:                # abort, skip and pause take this lock: no gap before the start
                go = not (self._abort.is_set() or self._skip.is_set() or self._recentre.is_set())
                if go:
                    self.stage = "capturing"
                    self._capturing = seq
                    try:
                        self.sequencer.start(seq, controller=self.CONTROLLER)
                    except Exception as e:   # noqa: BLE001 - nothing can be shot: the run stops
                        self._capturing = None
                        self.stage = None
                        error = e
            if error is not None:
                why = self._systemic(error) or f"the panel's sequence did not start: {type(error).__name__}: {error}"
                self._emit_panel(panel.id, "planned", message=why)
                return "stop", why
            if go:
                self._emit_panel(panel.id, "capturing")
                self._seq_done.wait()
                with self._lock:
                    self._capturing = None
                    self.stage = None
                completed, seq_aborted, msg, error = self._seq_result
                if completed:
                    prog.set_state(panel.id, "done", msg)
                    self._emit_panel(panel.id, "done")
                    return "done", ""
            if self._skip.is_set():
                prog.set_state(panel.id, "skipped", "skipped by the user")
                self._emit_panel(panel.id, "skipped")
                return "skipped", ""
            if self._abort.is_set():
                self._emit_panel(panel.id, "planned", message="aborted")
                return "aborted", ""
            if not go or (seq_aborted and self._recentre.is_set()):
                # paused since the centring: hold, then centre again before the (missing) frames
                self._emit_panel(panel.id, "planned", message="paused; it is centred again on resume")
                self._resume.wait()
                continue
            if seq_aborted:
                self._aborted_elsewhere("the panel's sequence")
                self._emit_panel(panel.id, "planned", message="aborted")
                return "aborted", ""
            why = self._systemic(error)
            if why:
                self._emit_panel(panel.id, "planned", message=why)
                return "stop", why
            prog.set_state(panel.id, "failed", msg)
            self._emit_panel(panel.id, "failed", message=msg)
            return "failed", msg

    def _centre(self, panel, solve_settings):
        """Centre on the panel (retried up to `center_attempts` times). Returns (CenterResult or
        None, the reason to stop the run or "")."""
        pp = self.progress.panels[panel.id]
        result = None
        for attempt in range(1, max(1, self.center_attempts) + 1):
            with self._lock:
                if self._abort.is_set() or self._skip.is_set():
                    break
                self._centre_cancel = threading.Event()     # abort/skip set it from now on
                cancel = self._centre_cancel
                self.stage = "centring"
            self._emit_panel(panel.id, "centring", attempt=attempt)
            self._restore(solve_settings)
            try:
                result = self.pointing.center(panel.ra, panel.dec, tolerance_arcsec=self.tolerance_arcsec,
                                              max_iterations=self.max_iterations, exposure_s=self.solve_exposure_s,
                                              method=self.center_method, cancel=cancel)
            except PointingBusy as e:
                self.stage = None
                return None, f"plate solving is busy: {e}"
            finally:
                self.stage = None
            pp.attempts += 1
            if result.success or self._abort.is_set() or self._skip.is_set():
                break
            if result.aborted:
                self._aborted_elsewhere("the centring")
                break
            why = self._systemic(getattr(result, "error", None))
            if why:
                return result, why
            if attempt < self.center_attempts:
                self.bus.log(f"mosaic {panel.id}: {result.message}; trying again", "warning")
        return result, ""

    def _restore(self, settings):
        dev = self.pointing.device
        try:
            if dev.connected and (dev.settings.roi != settings["roi"] or dev.settings.bin != settings["bin"]):
                dev.set(**settings)
        except Exception as e:     # noqa: BLE001 - centring reports what follows
            self.bus.log(f"could not restore the camera's ROI/binning: {e}", "warning")

    # --- events ----------------------------------------------------------------------------------
    def _on_saved(self, topic, path, frame_type, sequence=None, **_):
        seq = self._capturing
        if seq is None or sequence is not seq or frame_type != "LIGHT" or self.current is None:
            return
        pid = self.current
        pp = self.progress.panels[pid]
        with self.progress._lock:
            pp.frames += 1
            pp.files.append(str(path))
            pp.updated = _now()
        self.progress.save()
        self._emit_panel(pid, "capturing")

    def _on_finished(self, topic, completed, message, aborted=False, error=None, sequence=None, **_):
        if self._capturing is not None and sequence is self._capturing:
            self._seq_result = (completed, aborted, message, error)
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
