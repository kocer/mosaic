"""Plate solving through a local astrometry.net (`solve-field`) installation, the choice between
it and the built-in solver (core/quadsolve.py; `BACKENDS`, `make_solver`, `ChainSolver`,
`SelectableSolver`), and the `Solution` both return.

A solution is the frame's World Coordinate System (TAN projection, J2000): from it come the
centre, the pixel scale, the field rotation and whether the image is mirrored. The rotation is
the position angle, measured from north through east, of the image's +y axis (increasing row
index; "up" in FITS viewers, "down" in the numpy row order the viewer draws). It is computed
numerically from the WCS so that no CD-matrix sign convention can creep in.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import astro
from .profile import config_dir


def default_index_dir() -> Path:
    """$MOSAIC_INDEX_DIR, else <data dir>/mosaic/astrometry."""
    if os.environ.get("MOSAIC_INDEX_DIR"):
        return Path(os.environ["MOSAIC_INDEX_DIR"])
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or base
    return Path(base) / "mosaic" / "astrometry"


@dataclass
class Solution:
    ra: float                  # field centre, J2000 deg
    dec: float
    scale_arcsec: float        # arcsec per pixel (geometric mean of the two axes)
    rotation_deg: float        # PA of the image +y axis, east of north, 0..360
    flipped: bool              # mirrored relative to the sky as seen from the ground
    width_deg: float
    height_deg: float
    shape: tuple               # (h, w) of the solved image
    header: dict = field(default_factory=dict)   # WCS keywords (CRVAL, CRPIX, CD, ...)
    elapsed_s: float = 0.0
    solver: str = ""           # the backend that solved it ("astrometry.net", "builtin")

    def wcs(self):
        import warnings
        from astropy.wcs import FITSFixedWarning, WCS
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            return WCS(self.header)

    def pixel_to_sky(self, x, y):
        """0-based pixel coordinates -> J2000 (ra, dec)."""
        ra, dec = self.wcs().all_pix2world([[x, y]], 0)[0]
        return float(ra), float(dec)

    def sky_to_pixel(self, ra, dec):
        x, y = self.wcs().all_world2pix([[ra, dec]], 0)[0]
        return float(x), float(y)

    def describe(self):
        return (f"{astro.hms(self.ra)} {astro.dms(self.dec)}  {self.scale_arcsec:.3f}\"/px  "
                f"rot {self.rotation_deg:.2f}°{' (mirrored)' if self.flipped else ''}  "
                f"{self.width_deg * 60:.1f}'x{self.height_deg * 60:.1f}'  in {self.elapsed_s:.1f} s")


def solution_from_header(header: dict, shape) -> Solution:
    import warnings
    from astropy.wcs import FITSFixedWarning, WCS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)   # a bare .wcs header has NAXIS = 0
        w = WCS(header)
    h, wd = shape
    cx, cy = (wd - 1) / 2, (h - 1) / 2
    (ra, dec), (ra_up, dec_up), (ra_r, dec_r) = w.all_pix2world([[cx, cy], [cx, cy + 1], [cx + 1, cy]], 0)
    scale_y = astro.separation_deg(ra, dec, ra_up, dec_up) * 3600
    scale_x = astro.separation_deg(ra, dec, ra_r, dec_r) * 3600

    def pa(r2, d2):
        d1, d2r, dra = math.radians(dec), math.radians(d2), math.radians(r2 - ra)
        return math.degrees(math.atan2(math.sin(dra) * math.cos(d2r),
                                       math.cos(d1) * math.sin(d2r) - math.sin(d1) * math.cos(d2r) * math.cos(dra))) % 360
    pa_up, pa_right = pa(ra_up, dec_up), pa(ra_r, dec_r)
    # as seen from the ground (not mirrored), +x is 90 deg clockwise from +y on the sky: PA(+x) = PA(+y) - 90
    flipped = ((pa_right - pa_up) % 360) < 180
    return Solution(ra=float(ra) % 360, dec=float(dec), scale_arcsec=math.sqrt(scale_x * scale_y),
                    rotation_deg=pa_up, flipped=flipped, width_deg=scale_x * wd / 3600,
                    height_deg=scale_y * h / 3600, shape=(h, wd), header=dict(header))


class SolveError(RuntimeError):
    pass


class SolverUnavailable(SolveError):
    """solve-field or the index files are missing: no image can be solved until that is fixed."""


TIMEOUT_GRACE_S = 10.0          # solve-field's own cpulimit ends it; this is the backstop after it
# Windows only (subprocess has it there): solve-field gets its own process group, so the whole tree
# can be ended with `taskkill /T` without reaching this process
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)


def _windows() -> bool:
    """True on Windows (a function so that tests can emulate it)."""
    return os.name == "nt"


def popen_group_options(windows=None) -> dict:
    """Popen arguments that put solve-field and the processes it starts (astrometry-engine) in a
    group of their own: a new session (POSIX; its process group id is solve-field's pid) or a new
    process group (Windows). `kill_process_tree` ends that group."""
    windows = _windows() if windows is None else windows
    return {"creationflags": CREATE_NEW_PROCESS_GROUP} if windows else {"start_new_session": True}


def kill_process_tree(proc, windows=None, grace_s=2.0):
    """End `proc` (started with `popen_group_options`) and every process it started. POSIX:
    SIGTERM to the process group, SIGKILL to what is left after `grace_s`. Windows: `taskkill /T
    /F` (the tree by parent pid), then `proc.kill()` if that did not end it."""
    windows = _windows() if windows is None else windows
    if windows:
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10)
        except (OSError, subprocess.SubprocessError):
            pass
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            pass
        return
    import signal
    try:
        os.killpg(proc.pid, signal.SIGTERM)     # pgid == pid: start_new_session made it the leader
    except (ProcessLookupError, PermissionError):
        pass
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and _group_alive(proc.pid):
        proc.poll()                             # reap the leader; the group lives on while a child does
        time.sleep(0.02)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        pass


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


class AstrometryNet:
    name = "astrometry.net"

    def __init__(self, index_dir=None, solve_field=None):
        self.index_dir = Path(index_dir or default_index_dir())
        self.solve_field = solve_field or shutil.which("solve-field")

    def available(self):
        return bool(self.solve_field) and any(self.index_dir.glob("index-*.fits"))

    def why_unavailable(self):
        if not self.solve_field:
            return "solve-field not found (Debian: apt install astrometry.net)"
        if not any(self.index_dir.glob("index-*.fits")):
            return f"no astrometry.net index files in {self.index_dir}"
        return ""

    def solve(self, image, scale_arcsec=None, scale_tolerance=0.2, ra=None, dec=None, radius_deg=5.0,
              downsample=2, timeout_s=60.0, cancel: threading.Event | None = None) -> Solution:
        """Solve an image (2-D array, or a FITS path). Raises SolveError if it cannot be solved."""
        if not self.available():
            raise SolverUnavailable(self.why_unavailable())
        from qhy178.io import write_fits
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="mosaic-solve-") as tmp:
            tmp = Path(tmp)
            if isinstance(image, (str, Path)):
                src = Path(image)
                from .fitsio import read_fits_header
                hdr, _, _ = read_fits_header(src)
                shape = (int(hdr["NAXIS2"]), int(hdr["NAXIS1"]))
            else:
                img = np.asarray(image)
                if img.dtype.kind == "f":
                    img = img.astype(np.float32)
                src = tmp / "frame.fits"
                write_fits(src, img)
                shape = img.shape
            cfg = tmp / "astrometry.cfg"
            cfg.write_text(f"add_path {self.index_dir}\nautoindex\ninparallel\ncpulimit {int(timeout_s)}\n")
            cmd = [self.solve_field, "--config", str(cfg), "--dir", str(tmp), "--temp-dir", str(tmp),
                   "--no-plots", "--overwrite", "--no-verify", "--new-fits", "none", "--rdls", "none",
                   "--match", "none", "--corr", "none", "--index-xyls", "none",
                   # absolute: solve-field resolves these against its cwd, not --dir
                   "--solved", str(tmp / "solved"), "--wcs", str(tmp / "out.wcs"), "--downsample", str(int(downsample)), "--cpulimit", str(int(timeout_s)),
                   "--crpix-center", "--tweak-order", "2"]
            if scale_arcsec:
                cmd += ["--scale-units", "arcsecperpix", "--scale-low", f"{scale_arcsec * (1 - scale_tolerance):.4f}",
                        "--scale-high", f"{scale_arcsec * (1 + scale_tolerance):.4f}"]
            else:
                # blind: 2.4 um pixels behind 80-1650 mm of focal length, binned 1x-2x
                cmd += ["--scale-units", "arcsecperpix", "--scale-low", "0.3", "--scale-high", "12"]
            if ra is not None and dec is not None:
                cmd += ["--ra", f"{ra:.6f}", "--dec", f"{dec:.6f}", "--radius", f"{radius_deg:.3f}"]
            cmd.append(str(src))
            log_path = tmp / "solve-field.log"
            # output goes to a file: a pipe that is only read at the end fills up (the index scan
            # alone prints ~2 lines per index file) and blocks solve-field forever
            with open(log_path, "w") as log_file:
                proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, cwd=tmp,
                                        **popen_group_options())
                deadline = time.monotonic() + timeout_s + TIMEOUT_GRACE_S
                try:
                    while proc.poll() is None:
                        if cancel is not None and cancel.is_set():
                            raise SolveError("cancelled")
                        if time.monotonic() > deadline:
                            raise SolveError(f"no solution within {timeout_s:.0f} s")
                        time.sleep(0.05)
                finally:
                    if proc.poll() is None:     # cancelled or timed out: astrometry-engine too
                        kill_process_tree(proc)
            log = log_path.read_text(errors="replace")
            if not (tmp / "solved").exists():
                hint = "with hints" if ra is not None or scale_arcsec else "blind"
                raise SolveError(f"no solution ({hint}); solve-field said: {_last_lines(log)}")
            from astropy.io import fits
            header = dict(fits.getheader(tmp / "out.wcs"))
        sol = solution_from_header({k: v for k, v in header.items() if k and k not in ("COMMENT", "HISTORY")}, shape)
        sol.elapsed_s = time.monotonic() - t0
        sol.solver = self.name
        return sol


def _last_lines(text, n=3):
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return " | ".join(lines[-n:]) if lines else "(no output)"


def settings_path():
    return config_dir() / "solver.json"


# --- backend choice ----------------------------------------------------------------------------------
BACKENDS = ("astrometry.net", "builtin", "builtin then astrometry.net")
DEFAULT_BACKEND = "astrometry.net"
CHAIN_FIRST_SHARE = 0.5         # "builtin then astrometry.net": the built-in solver's share of the timeout


def load_backend(path=None) -> str:
    """The saved backend choice (solver.json in the config dir), DEFAULT_BACKEND if none."""
    import json
    try:
        name = json.loads(Path(path or settings_path()).read_text()).get("backend")
    except (OSError, ValueError, AttributeError):
        return DEFAULT_BACKEND
    return name if name in BACKENDS else DEFAULT_BACKEND


def save_backend(name, path=None):
    import json
    if name not in BACKENDS:
        raise ValueError(f"unknown solver backend {name!r} (one of {', '.join(BACKENDS)})")
    p = Path(path or settings_path())
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(p.read_text())
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    data["backend"] = name
    p.write_text(json.dumps(data, indent=1))


class ChainSolver:
    """Solvers tried in order: the next one runs when one cannot solve the image (or is not
    installed). Every solver but the last gets CHAIN_FIRST_SHARE of the time that is left."""

    def __init__(self, solvers):
        self.solvers = list(solvers)
        self.name = " then ".join(s.name for s in self.solvers)
        self.index_dir = self.solvers[-1].index_dir

    def available(self):
        return any(s.available() for s in self.solvers)

    def why_unavailable(self):
        if self.available():
            return ""
        return "; ".join(s.why_unavailable() for s in self.solvers)

    def solve(self, image, timeout_s=60.0, cancel: threading.Event | None = None, **kw) -> Solution:
        t0 = time.monotonic()
        errors = []
        usable = [s for s in self.solvers if s.available()]
        if not usable:
            raise SolverUnavailable(self.why_unavailable())
        for i, s in enumerate(usable):
            left = timeout_s - (time.monotonic() - t0)
            last = i == len(usable) - 1
            budget = left if last else max(1.0, left * CHAIN_FIRST_SHARE)
            try:
                return s.solve(image, timeout_s=budget, cancel=cancel, **kw)
            except SolverUnavailable as e:
                errors.append(f"{s.name}: {e}")
            except SolveError as e:
                if cancel is not None and cancel.is_set():
                    raise
                errors.append(f"{s.name}: {e}")
        raise SolveError("; ".join(errors))


def make_solver(backend, index_dir=None, quadindex_dir=None):
    """A solver for a backend name of BACKENDS. index_dir: the astrometry.net index files;
    quadindex_dir: the built-in solver's index."""
    from .quadsolve import QuadSolver
    if backend == "astrometry.net":
        return AstrometryNet(index_dir)
    if backend == "builtin":
        return QuadSolver(quadindex_dir, index_dir)
    if backend == "builtin then astrometry.net":
        return ChainSolver([QuadSolver(quadindex_dir, index_dir), AstrometryNet(index_dir)])
    raise ValueError(f"unknown solver backend {backend!r} (one of {', '.join(BACKENDS)})")


class SelectableSolver:
    """The application's solver: delegates to the backend chosen at run time (`set_backend`),
    so Pointing and the assembly keep one solver object while the user switches backends."""

    def __init__(self, backend=None, index_dir=None, quadindex_dir=None):
        self._index_dir, self._quadindex_dir = index_dir, quadindex_dir
        self._lock = threading.Lock()
        self.backend = None
        self.current = None
        self.set_backend(backend or DEFAULT_BACKEND)

    def set_backend(self, backend):
        solver = make_solver(backend, self._index_dir, self._quadindex_dir)
        with self._lock:
            self.backend, self.current = backend, solver

    @property
    def name(self):
        return self.current.name

    @property
    def index_dir(self):
        """The astrometry.net index files (also the built-in solver's star source)."""
        return self.current.index_dir

    def available(self):
        return self.current.available()

    def why_unavailable(self):
        return self.current.why_unavailable()

    def solve(self, image, **kw) -> Solution:
        with self._lock:
            solver = self.current
        return solver.solve(image, **kw)
