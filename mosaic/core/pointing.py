"""Pointing by plate solving: solve what the camera sees, sync the mount to it, centre a target.

`Pointing` combines a CameraDevice, a MountDevice and a solver (solver.AstrometryNet,
quadsolve.QuadSolver, solver.ChainSolver, the app's solver.SelectableSolver, or anything with the
same `solve()`). Its operations block the calling thread (run them off the GUI thread)
and can be aborted from any other thread with `abort()`; only one runs at a time.

The camera is used like the Sequencer does: `acquire(OWNER)` (which stops live view), exposures
through `expose(OWNER, ...)`, `release` at the end. The exposure set for solving is put back
afterwards, and live view is restarted if it was running.

Where the telescope points is taken as the sky position of the SENSOR centre, so a solve of an
off-centre ROI or of a binned frame still describes the optical axis. All coordinates are J2000
(MountDevice converts to the controller's JNow).
"""
from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass

from . import astro
from .solver import Solution, SolveError, SolverUnavailable

IMG_W, IMG_H = 3056, 2048          # qhy178.protocol: the sensor's effective image


class PointingError(RuntimeError):
    pass


class PointingBusy(PointingError):
    pass


class PointingAborted(PointingError):
    pass


@dataclass
class Solved:
    """A solution and what it says about the telescope."""
    solution: Solution
    ra: float                      # J2000 of the sensor centre (= the solution centre for a full frame)
    dec: float
    binning: int | None            # None: an image of unknown binning
    source: str                    # "camera" or "image"
    mount_ra: float | None = None  # where the mount reported to point when the frame was taken
    mount_dec: float | None = None
    time: float = 0.0              # time.time() of the solve

    @property
    def mount_offset_arcsec(self):
        if self.mount_ra is None:
            return None
        return astro.separation_deg(self.ra, self.dec, self.mount_ra, self.mount_dec) * 3600


@dataclass
class CenterResult:
    success: bool
    iterations: int
    residual_arcsec: float | None
    message: str
    solved: Solved | None = None
    aborted: bool = False
    error: BaseException | None = None      # the exception that ended a failed run (None: aborted or off target)


def sensor_centre_pixel(settings, shape):
    """0-based pixel of the sensor centre in an image of `shape` taken with `settings` (ROI and
    software binning as in qhy178: bin b keeps the first w // b * b columns). An image whose
    shape does not fit the settings gets its own centre."""
    b = max(1, int(getattr(settings, "bin", 1) or 1))
    x0, y0, w0, h0 = getattr(settings, "roi", None) or (0, 0, IMG_W, IMG_H)
    h, w = shape
    if (w, h) != (w0 // b, h0 // b):
        return (w - 1) / 2, (h - 1) / 2
    cx, cy = (IMG_W - 1) / 2 - x0, (IMG_H - 1) / 2 - y0
    return (cx - (b - 1) / 2) / b, (cy - (b - 1) / 2) / b


class Pointing:
    OWNER = "pointing"

    def __init__(self, bus, camera_device, mount_device, solver, profile, settle_s=1.0, solve_timeout_s=60.0,
                 hint_radius_deg=5.0, slew_timeout_s=300.0):
        self.bus, self.device, self.mount, self.solver, self.profile = bus, camera_device, mount_device, solver, profile
        self.settle_s = settle_s
        self.solve_timeout_s = solve_timeout_s
        self.hint_radius_deg = hint_radius_deg
        self.slew_timeout_s = slew_timeout_s
        self.last: Solved | None = None              # the newest solution of any source
        self.last_camera: Solved | None = None       # the newest solution of a frame taken here
        self.operation = None
        self._lock = threading.Lock()
        self._abort = threading.Event()
        self._slewing = False

    @property
    def busy(self):
        return self.operation is not None

    def abort(self):
        """Stop the running operation: cancels the exposure, the solve and a slew it started. The
        camera is only interrupted if this operation owns it (a solve of an image does not; the
        camera may be exposing for someone else)."""
        if self.operation is None:
            return
        self._abort.set()
        self.device.abort(self.OWNER)
        if self._slewing and self.mount.connected:
            try:
                self.mount.stop()
            except Exception as e:     # noqa: BLE001 - reported, the abort goes on
                self.bus.log(f"could not stop the slew: {e}", "error")

    def wait_idle(self, timeout=None):
        """Wait until no operation runs; True if idle."""
        if not self._lock.acquire(timeout=-1 if timeout is None else timeout):
            return False
        self._lock.release()
        return True

    # --- operations ------------------------------------------------------------------------------
    def solve_image(self, image, binning=1, settings=None, use_mount_hint=True) -> Solved:
        """Solve an image that is already here (e.g. the one in the viewer). `settings` (the
        qhy178.Settings it was taken with, if known) locates the sensor centre in it. `binning`
        None means unknown: no scale hint from the profile, and no focal length is suggested."""
        with self._operation("solve"):
            try:
                pos = self._mount_position() if use_mount_hint else None
                solved = self._solve(image, binning, settings, pos, "image")
            except Exception as e:
                self._finish("solve", False, self._fail_message(e))
                raise
            self._finish("solve", True, f"solved: {solved.solution.describe()}", solved=solved)
            return solved

    def solve_current(self, exposure_s=2.0, retries=2, max_exposure_s=30.0) -> Solved:
        """Take a frame, solve it (hints: the profile's scale and the mount position) and publish
        `pointing.solved`. A failed solve is retried `retries` times with twice the exposure (up to
        max_exposure_s). Raises SolveError if nothing solved, PointingAborted on abort."""
        with self._operation("solve"):
            try:
                with self._camera():
                    solved = self._take_and_solve(exposure_s, retries, max_exposure_s, "solve")
            except Exception as e:
                self._finish("solve", False, self._fail_message(e))
                raise
            self._finish("solve", True, f"solved: {solved.solution.describe()}", solved=solved)
            return solved

    def sync_to_solution(self, solved: Solved | None = None):
        """Sync the mount to a solution (default: the newest one taken through the camera).
        Returns the correction in arcsec (how far the mount was off)."""
        solved = solved or self.last_camera
        if solved is None:
            raise PointingError("nothing solved yet")
        return self._sync(solved)

    def solve_and_sync(self, exposure_s=2.0, retries=2, max_exposure_s=30.0) -> Solved:
        with self._operation("sync"):
            try:
                with self._camera():
                    solved = self._take_and_solve(exposure_s, retries, max_exposure_s, "sync")
                self._check_abort()
                off = self._sync(solved)
            except Exception as e:
                self._finish("sync", False, self._fail_message(e))
                raise
            self._finish("sync", True, f"synced; the mount was off by {_fmt_arcsec(off)}", solved=solved)
            return solved

    def center(self, ra, dec, tolerance_arcsec=30.0, max_iterations=5, exposure_s=2.0, retries=2,
               max_exposure_s=30.0, method="sync", cancel: threading.Event | None = None) -> CenterResult:
        """Bring J2000 (ra, dec) to the sensor centre: goto -> expose -> solve; while the residual
        is above the tolerance, correct and go again. method "sync" syncs the mount to each
        solution (the next goto then uses the corrected model); "offset" leaves the mount's model
        alone and aims the goto off by the measured error. Never raises for a failed run: the
        result (and `pointing.finished`) says what happened. `cancel` (optional) is the caller's
        abort event: set before the call or at any time during it, it aborts the centring like
        `abort()` does (a caller can cancel a centring that has not begun yet)."""
        if method not in ("sync", "offset"):
            raise ValueError("method is 'sync' or 'offset'")
        with self._operation("center", cancel):
            aim = (ra % 360.0, dec)
            residual, solved, it = None, None, 0
            try:
                self.mount.require()
                with self._camera():
                    for it in range(1, max_iterations + 1):
                        self._progress("center", it, max_iterations, "slewing", ra, dec, residual, solved)
                        self._goto(*aim)
                        if self.settle_s:
                            self._progress("center", it, max_iterations, "settling", ra, dec, residual, solved)
                            if self._abort.wait(self.settle_s):
                                raise PointingAborted("aborted")
                        solved = self._take_and_solve(exposure_s, retries, max_exposure_s, "center", it, max_iterations,
                                                      (ra, dec))
                        residual = astro.separation_deg(solved.ra, solved.dec, ra, dec) * 3600
                        self._progress("center", it, max_iterations, "solved", ra, dec, residual, solved)
                        self.bus.log(f"centring {it}/{max_iterations}: {_fmt_arcsec(residual)} off target, "
                                     f"field rotation {solved.solution.rotation_deg:.1f}°")
                        if residual <= tolerance_arcsec:
                            result = CenterResult(True, it, residual,
                                                  f"centred within {_fmt_arcsec(residual)} after {it} "
                                                  f"iteration{'s' if it > 1 else ''}", solved)
                            break
                        if it == max_iterations:
                            result = CenterResult(False, it, residual,
                                                  f"still {_fmt_arcsec(residual)} off after {it} iterations "
                                                  f"(tolerance {tolerance_arcsec:g}\")", solved)
                            break
                        self._check_abort()
                        if method == "sync":
                            self._progress("center", it, max_iterations, "syncing", ra, dec, residual, solved)
                            self._sync(solved)
                        else:
                            d_ra = ((ra - solved.ra + 180.0) % 360.0) - 180.0
                            aim = ((aim[0] + d_ra) % 360.0, max(-90.0, min(90.0, aim[1] + dec - solved.dec)))
            except PointingAborted:
                result = CenterResult(False, it, residual, "centring aborted", solved, aborted=True)
            except Exception as e:     # noqa: BLE001 - every failure ends the run cleanly and is reported
                aborted = self._abort.is_set()
                result = CenterResult(False, it, residual, f"centring failed: {self._fail_message(e)}", solved,
                                      aborted=aborted, error=None if aborted else e)
            self._finish("center", result.success, result.message, solved=result.solved, iterations=result.iterations,
                         residual_arcsec=result.residual_arcsec, aborted=result.aborted)
            return result

    # --- pieces ----------------------------------------------------------------------------------
    @contextlib.contextmanager
    def _operation(self, name, cancel=None):
        if not self._lock.acquire(blocking=False):
            raise PointingBusy(f"pointing busy ({self.operation})")
        # a fresh event per operation (or the caller's): an abort meant for this operation that
        # arrives before it starts is kept, and one for a finished operation cannot leak into it
        self._abort = cancel if cancel is not None else threading.Event()
        self.operation = name
        self.bus.emit("pointing.state", busy=True, operation=name)
        try:
            yield
        finally:
            self.operation = None
            self._slewing = False
            self._lock.release()
            self.bus.emit("pointing.state", busy=False, operation=name)

    @contextlib.contextmanager
    def _camera(self):
        dev = self.device
        dev.require()
        was_live = dev.live
        dev.acquire(self.OWNER)                    # stops live view
        saved_exposure = dev.settings.exposure_us
        try:
            yield
        finally:
            try:
                if dev.connected and dev.settings.exposure_us != saved_exposure:
                    dev.set(self.OWNER, exposure_us=saved_exposure)
            except Exception as e:     # noqa: BLE001
                self.bus.log(f"could not restore the exposure: {e}", "warning")
            dev.release(self.OWNER)
            if was_live and dev.connected:
                try:
                    dev.start_live()
                except Exception as e:     # noqa: BLE001
                    self.bus.log(f"could not restart live view: {e}", "warning")

    def _check_abort(self):
        if self._abort.is_set():
            raise PointingAborted("aborted")

    def _mount_position(self):
        if not self.mount.connected:
            return None
        try:
            return self.mount.read_position()
        except Exception as e:     # noqa: BLE001 - a hint only
            self.bus.log(f"no position hint from the mount: {e}", "warning")
            return None

    def _goto(self, ra, dec):
        self._check_abort()
        self._slewing = True
        try:
            self.mount.goto(ra, dec)
            deadline = time.monotonic() + self.slew_timeout_s
            while self.mount.require().slewing():
                if self._abort.wait(0.1):
                    self.mount.stop()
                    raise PointingAborted("aborted")
                if time.monotonic() > deadline:
                    self.mount.stop()
                    raise PointingError("slew did not finish in time; stopped")
        finally:
            self._slewing = False

    def _take_and_solve(self, exposure_s, retries, max_exposure_s, op, iteration=None, iterations=None, target=None):
        exp = float(exposure_s)
        tra, tdec = target if target else (None, None)
        for attempt in range(retries + 1):
            self._check_abort()
            self._progress(op, iteration, iterations, "exposing", tra, tdec, exposure_s=exp)
            pos = self._mount_position()
            try:
                frame = self.device.expose(self.OWNER, exposure_us=exp * 1e6)
            except Exception:
                if self._abort.is_set():
                    raise PointingAborted("aborted") from None
                raise
            image = frame.array()
            self.bus.emit("camera.frame", frame=frame, image=image, source="pointing")
            self._check_abort()
            self._progress(op, iteration, iterations, "solving", tra, tdec, exposure_s=exp)
            try:
                return self._solve(image, frame.settings.bin, frame.settings, pos, "camera")
            except SolveError as e:
                if self._abort.is_set():
                    raise PointingAborted("aborted") from None
                if isinstance(e, SolverUnavailable):
                    raise                           # a longer exposure will not install solve-field
                nxt = min(exp * 2, max_exposure_s) if attempt < retries and exp < max_exposure_s else None
                self.bus.emit("pointing.solve_failed", message=str(e), exposure_s=exp, retry_exposure_s=nxt,
                              attempt=attempt + 1)
                if nxt is None:
                    raise
                self.bus.log(f"no solution at {exp:g} s; trying {nxt:g} s", "warning")
                exp = nxt

    def _solve(self, image, binning, settings, pos, source) -> Solved:
        scale = self.profile.pixel_scale_arcsec(binning) if binning else None
        ra_h, dec_h = pos if pos else (None, None)
        sol = self._solve_ladder(image, scale, ra_h, dec_h)
        if settings is not None:
            ra, dec = sol.pixel_to_sky(*sensor_centre_pixel(settings, sol.shape))
        else:
            ra, dec = sol.ra, sol.dec
        solved = Solved(sol, ra % 360.0, dec, int(binning) if binning else None, source, ra_h, dec_h, time.time())
        self.last = solved
        if source == "camera":
            self.last_camera = solved
        off = solved.mount_offset_arcsec
        self.bus.emit("pointing.solved", solved=solved, solution=sol, ra=solved.ra, dec=solved.dec,
                      rotation_deg=sol.rotation_deg, flipped=sol.flipped, scale_arcsec=sol.scale_arcsec,
                      binning=solved.binning, source=source, mount_offset_arcsec=off,
                      image=image, solver=getattr(sol, "solver", ""))
        self.bus.log(f"solved: {sol.describe()}" + (f" ({sol.solver})" if getattr(sol, "solver", "") else "")
                     + (f"; mount off by {_fmt_arcsec(off)}" if off is not None else ""))
        if binning:
            self._suggest_focal_length(sol, binning)
        return solved

    def _solve_ladder(self, image, scale, ra_h, dec_h):
        """Hinted solve first; if that fails, the hints may be wrong (focal length in the profile,
        a mount that lost its alignment): retry without the scale, then blind. A truly empty or
        cloudy frame costs up to three solver timeouts before it is reported."""
        attempts = [(scale, ra_h)]
        if scale is not None and ra_h is not None:
            attempts.append((None, ra_h))
        if scale is not None or ra_h is not None:
            attempts.append((None, None))
        err = None
        for i, (sc, ra) in enumerate(attempts):
            if i:
                what = "without the scale hint" if ra is not None else "blind"
                self.bus.log(f"hinted solve failed ({err}); retrying {what}", "warning")
            try:
                return self.solver.solve(image, scale_arcsec=sc, ra=ra, dec=dec_h if ra is not None else None,
                                         radius_deg=self.hint_radius_deg, timeout_s=self.solve_timeout_s,
                                         cancel=self._abort)
            except SolveError as e:
                if self._abort.is_set() or isinstance(e, SolverUnavailable):
                    raise
                err = e
        raise err

    def _suggest_focal_length(self, sol, binning):
        p = self.profile
        fl = 206.264806 * p.pixel_um * binning / sol.scale_arcsec
        if p.focal_length_mm <= 0 or abs(fl / p.focal_length_mm - 1) > 0.02:
            self.bus.log(f"the solved scale means a focal length of {fl:.0f} mm (profile: "
                         f"{p.focal_length_mm:.0f} mm); Tools > Equipment and site can take it over", "warning")

    def _sync(self, solved: Solved):
        self.mount.require()
        before = self._mount_position()
        self.mount.sync(solved.ra, solved.dec)
        off = astro.separation_deg(solved.ra, solved.dec, *before) * 3600 if before else None
        self.bus.emit("pointing.synced", ra=solved.ra, dec=solved.dec, correction_arcsec=off,
                      rotation_deg=solved.solution.rotation_deg)
        return off

    def _progress(self, op, iteration, iterations, stage, target_ra=None, target_dec=None, residual=None,
                  solved=None, exposure_s=None):
        self.bus.emit("pointing.progress", operation=op, iteration=iteration, max_iterations=iterations, stage=stage,
                      target_ra=target_ra, target_dec=target_dec, residual_arcsec=residual,
                      rotation_deg=solved.solution.rotation_deg if solved else None, exposure_s=exposure_s)

    def _finish(self, op, success, message, solved=None, iterations=None, residual_arcsec=None, aborted=None):
        if aborted is None:
            aborted = self._abort.is_set()
        sol = solved.solution if solved else None
        self.bus.emit("pointing.finished", operation=op, success=success, aborted=aborted, message=message,
                      iterations=iterations, residual_arcsec=residual_arcsec, solved=solved,
                      rotation_deg=sol.rotation_deg if sol else None)
        if not (success and op == "solve"):          # a solve was logged when it was published
            self.bus.log(message, "info" if success or aborted else "error")

    def _fail_message(self, e):
        if isinstance(e, PointingAborted) or self._abort.is_set():
            return "aborted"
        return str(e) or type(e).__name__


def _fmt_arcsec(v):
    if v is None:
        return "?"
    if v >= 3600:
        return f"{v / 3600:.2f}°"
    if v >= 60:
        return f"{v / 60:.1f}'"
    return f"{v:.1f}\""
