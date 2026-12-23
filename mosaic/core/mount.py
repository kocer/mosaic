"""Meade LX200 protocol (Autostar / AudioStar) and the MountDevice wrapper.

Protocol facts used here were measured on a Meade AudioStar (firmware A4S4) on an LXD55 German
equatorial mount, 9600 8N1:
  * ACK (0x06) answers the alignment mode: 'P' polar (equatorial), 'A' alt-az, 'L' land.
  * :S commands answer a single '1' (accepted) or '0'; :SC additionally sends two '#'-terminated
    status strings while it updates planetary data (can take seconds).
  * Coordinates are JNow; the degree sign is 0xDF; longitude is WEST positive; the UTC-offset
    sign is inverted (UTC = local + offset).
  * :GS (sidereal time) does not follow :SL/:SC changes on this firmware: never trust it.
  * The controller had Daylight Saving switched on: :GG reads back one hour off. Turn DST off on
    the hand box in a country without DST.
Commands whose behaviour is taken from the LX200 specification but not yet confirmed on this
hand box are marked "spec".

Guide corrections (`MountDevice.guide`) can be sent in two ways, chosen by `guide_method`:
  * "pulse" (default): `:Mg<dir>DDDD#`, the controller times the move itself. In the LX200
    specification, NOT confirmed on the AudioStar A4S4. A controller that does not know the
    command ignores it silently (LX200 never answers it), so it cannot be detected here;
    calibration notices, because the stars do not move.
  * "timed": `:RG#` (guide rate), `:M<dir>#`, and `:Q<dir>#` when the time is up, all of them basic
    LX200 commands. The host does the timing. A 4-byte command takes 4.2 ms at 9600 baud, the same
    for start and stop, so it cancels; what remains is the scatter of the USB-serial adapter
    (~1 ms), of the host's scheduler (~1 ms, more under load) and of the hand box's command loop
    (not measured, 10 ms assumed). Expect about +-15 ms per move: 0.1" at 0.5x sidereal. Position
    polling is held off during a move, or the stop command could wait behind a reply.
    `:RG#` stays in force afterwards: the hand box's arrow keys then move at the guide rate.
"""
from __future__ import annotations

import datetime as _dt
import math
import random
import threading
import time

from . import astro

ACK = b"\x06"
SIDEREAL_ARCSEC_S = 15.041
GUIDE_METHODS = ("pulse", "timed")
MAX_GUIDE_MS = 9999                  # the four digits of :Mg


class MountError(RuntimeError):
    pass


class MountBusy(MountError):
    """A guide move was refused: the mount is slewing, or the caller does not hold it."""


def parse_ra(text: str) -> float:
    """'HH:MM:SS' or 'HH:MM.T' -> degrees."""
    t = text.strip().rstrip("#")
    hh, mm, *rest = t.split(":")
    if rest:
        h = int(hh) + int(mm) / 60 + float(rest[0]) / 3600
    else:
        h = int(hh) + float(mm) / 60
    return (h * 15.0) % 360.0


def parse_dec(text: str) -> float:
    """'sDD*MM:SS', 'sDD*MM'SS', 'sDD\\xdfMM' ... -> degrees."""
    t = text.strip().rstrip("#").replace("\xdf", ":").replace("*", ":").replace("'", ":")
    sign = -1.0 if t.startswith("-") else 1.0
    parts = [p for p in t.lstrip("+-").split(":") if p]
    val = sum(float(p) / 60 ** i for i, p in enumerate(parts))
    return sign * val


def fmt_ra(ra_deg: float) -> str:
    s = int(round((ra_deg % 360.0) / 15.0 * 3600)) % 86400
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def fmt_dec(dec_deg: float) -> str:
    sign = "-" if dec_deg < 0 else "+"
    s = int(round(abs(dec_deg) * 3600))
    return f"{sign}{s // 3600:02d}*{s % 3600 // 60:02d}:{s % 60:02d}"


def _direction(d: str) -> str:
    if len(d) != 1 or d not in "nsew":
        raise ValueError("direction is one of n, s, e, w")
    return d


class LX200:
    """Command layer over a byte port with write(bytes), read(n) and read_until(b'#')."""

    def __init__(self, port, timeout=2.0):
        self.port = port
        self.timeout = timeout
        self._lock = threading.Lock()

    def _query(self, cmd: str, timeout=None) -> str:
        with self._lock:
            self.port.timeout = timeout or self.timeout
            self.port.write(cmd.encode("latin-1"))
            r = self.port.read_until(b"#")
        if not r.endswith(b"#"):
            raise MountError(f"no reply to {cmd}")
        return r[:-1].decode("latin-1")

    def _set(self, cmd: str) -> bool:
        with self._lock:
            self.port.timeout = self.timeout
            self.port.write(cmd.encode("latin-1"))
            r = self.port.read(1)
        if r not in (b"0", b"1"):
            raise MountError(f"unexpected reply {r!r} to {cmd}")
        return r == b"1"

    def _send(self, cmd: str):
        with self._lock:
            self.port.write(cmd.encode("latin-1"))

    # --- identification / state --------------------------------------------------------------
    def alignment_mode(self) -> str:
        with self._lock:
            self.port.timeout = self.timeout
            self.port.write(ACK)
            r = self.port.read(1)
        if r not in (b"P", b"A", b"L"):
            raise MountError(f"no LX200 controller answering (ACK -> {r!r})")
        return {"P": "polar", "A": "altaz", "L": "land"}[r.decode()]

    def product(self):
        return self._query(":GVP#")

    def firmware(self):
        return self._query(":GVN#")

    def ensure_high_precision(self):
        """Switch to HH:MM:SS / sDD*MM:SS replies (:U toggles; spec)."""
        if "." in self._query(":GR#"):
            self._send(":U#")
            if "." in self._query(":GR#"):
                raise MountError("controller stays in low-precision mode")

    def radec(self):
        """Current JNow position (degrees)."""
        return parse_ra(self._query(":GR#")), parse_dec(self._query(":GD#"))

    def slewing(self) -> bool:
        """:D answers bar characters while slewing and '#' alone when done (spec)."""
        return self._query(":D#") != ""

    def site(self):
        lat = parse_dec(self._query(":Gt#"))
        lon_west = parse_dec(self._query(":Gg#"))
        lon_east = (-lon_west + 180.0) % 360.0 - 180.0
        return lat, lon_east

    # --- motion ------------------------------------------------------------------------------
    def set_target(self, ra_deg, dec_deg):
        if not self._set(f":Sr {fmt_ra(ra_deg)}#"):
            raise MountError("target RA rejected")
        if not self._set(f":Sd {fmt_dec(dec_deg)}#"):
            raise MountError("target Dec rejected")

    def goto(self, ra_deg, dec_deg):
        self.set_target(ra_deg, dec_deg)
        with self._lock:
            self.port.timeout = self.timeout
            self.port.write(b":MS#")
            r = self.port.read(1)
            if r in (b"1", b"2"):
                msg = self.port.read_until(b"#").decode("latin-1").rstrip("#")
                raise MountError(f"slew refused: {msg or ('below horizon' if r == b'1' else 'below limit')}")
        if r != b"0":
            raise MountError(f"unexpected reply {r!r} to :MS#")

    def sync(self, ra_deg, dec_deg):
        self.set_target(ra_deg, dec_deg)
        return self._query(":CM#")

    def stop(self):
        self._send(":Q#")

    def pulse_guide(self, direction: str, ms: int):
        """Timed guide pulse at the guide rate (:Mg; spec, not confirmed on the AudioStar)."""
        self._send(f":Mg{_direction(direction)}{max(0, min(MAX_GUIDE_MS, int(ms))):04d}#")

    def guide_rate(self):
        """Select the guide rate for the moves that follow (:RG)."""
        self._send(":RG#")

    def move(self, direction: str):
        """Start moving at the selected rate (:Mn/:Ms/:Me/:Mw) until halt()."""
        self._send(f":M{_direction(direction)}#")

    def halt(self, direction: str):
        """Stop a move started with move() (:Qn/:Qs/:Qe/:Qw)."""
        self._send(f":Q{_direction(direction)}#")

    # --- time and site -----------------------------------------------------------------------
    def set_time(self, now: _dt.datetime | None = None):
        """Upload local time, date and UTC offset (on the second boundary)."""
        now = now or _dt.datetime.now().astimezone()
        off = now.utcoffset().total_seconds() / 3600
        if not self._set(f":SG{-off:+05.1f}#"):
            raise MountError("UTC offset rejected")
        if not self._set(now.strftime(":SL%H:%M:%S#")):
            raise MountError("local time rejected")
        if not self._set(now.strftime(":SC%m/%d/%y#")):
            raise MountError("date rejected")
        with self._lock:
            self.port.timeout = 15
            self.port.read_until(b"#")
            self.port.read_until(b"#")

    def set_site(self, lat_deg, lon_east_deg):
        lat = fmt_dec(lat_deg)[:6]
        lw = (-lon_east_deg) % 360.0
        d, m = int(lw), int(round((lw - int(lw)) * 60))
        if m == 60:
            d, m = d + 1, 0
        if not self._set(f":St{lat}#"):
            raise MountError("latitude rejected")
        if not self._set(f":Sg{d % 360:03d}*{m:02d}#"):
            raise MountError("longitude rejected")


class SerialPort:
    """pyserial port with the interface LX200 expects."""

    def __init__(self, device, baud=9600):
        import serial
        self.s = serial.Serial(device, baud, timeout=2)
        self.s.reset_input_buffer()

    @property
    def timeout(self):
        return self.s.timeout

    @timeout.setter
    def timeout(self, v):
        self.s.timeout = v

    def write(self, b):
        return self.s.write(b)

    def read(self, n):
        return self.s.read(n)

    def read_until(self, term):
        return self.s.read_until(term)

    def close(self):
        self.s.close()


class _Move:
    """One axis turning at `rate` deg/s from `done` (moved on by SimLX200Port._advance) to `end`."""

    def __init__(self, axis, rate, start, end):
        self.axis, self.rate, self.done, self.end = axis, rate, start, end


class SimLX200Port:
    """A simulated Autostar for tests and --sim: slews at a finite rate, keeps a sync offset.

    It also models where the telescope REALLY points (`true_radec()`, JNow), which a sky
    simulator renders. Reported and true positions differ by:
      * `pointing_error_deg` (ra, dec): a fixed error of the mount's pointing model, in axis
        coordinates (an index error of each axis; the RA part is degrees of RA, not of sky);
      * per-slew noise: a fresh normal error of `slew_noise_arcsec` (on the sky, each axis)
        drawn at every goto;
      * tracking drift: `drift_arcsec_min` (ra on the sky, dec) accumulating from the end of the
        last slew or sync (a goto re-points with the model, so drift does not carry over).
    A sync (:CM) makes the mount believe the true position IS the given one: the model error
    becomes true - synced, noise and drift start over. With all three at zero (the default) the
    true position equals the reported one.

    Guide moves (:Mg pulses, and :M/:Q moves at the rate chosen by :RG, :RC, :RM or :RS) turn the
    axes over their real duration, so they change both positions; in RA at
    `guide_rate` x sidereal along the axis, i.e. times cos(dec) on the sky. Mechanical errors, all
    off by default, that only the true position shows:
      * `dec_backlash_arcsec`: play in the Dec gears, taken up after every reversal before the
        telescope follows (RA has none: tracking keeps its gears loaded);
      * periodic error in RA: `pe_arcsec` x sin(2 pi t / `pe_period_s` + `pe_phase_deg`), on the sky.
    Guide moves are ignored during a slew and counted in `moves_during_slew`. `latency_jitter_s`
    (standard deviation) scatters the moment a :M or :Q takes effect: the timing error of
    host-timed moves over a serial line. `ignore_pulses` models a firmware without :Mg.
    `clock` replaces time.monotonic (tests run hours of tracking in seconds).
    """
    RATES = {"G": None, "C": 8.0, "M": 64.0, "S": None}      # x sidereal; G and S: see _rate_deg_s

    def __init__(self, slew_deg_s=3.0, lat=41.03, lon_east=28.95, pointing_error_deg=(0.0, 0.0),
                 slew_noise_arcsec=0.0, drift_arcsec_min=(0.0, 0.0), seed=None, guide_rate=0.5,
                 dec_backlash_arcsec=0.0, pe_arcsec=0.0, pe_period_s=480.0, pe_phase_deg=0.0,
                 latency_jitter_s=0.0, ignore_pulses=False, clock=time.monotonic):
        self.timeout = 2
        self.clock = clock
        self.guide_rate = guide_rate
        self.dec_backlash_arcsec = dec_backlash_arcsec
        self.pe_arcsec, self.pe_period_s, self.pe_phase_deg = pe_arcsec, pe_period_s, pe_phase_deg
        self.latency_jitter_s = latency_jitter_s
        self.ignore_pulses = ignore_pulses
        self.rate = "M"                              # what :M moves at, until an :R command
        self.moves_during_slew = 0
        self._moves = []                             # axis moves in progress (_Move)
        self._gap = 0.0                              # how far the Dec axis lags its motor, 0..backlash (deg)
        self._t0 = clock()                           # phase origin of the periodic error
        self.ra, self.dec = 0.0, 90.0                # JNow, parked at the pole
        self.target = (0.0, 0.0)
        self.slew_deg_s = slew_deg_s
        self.lat, self.lon_east = lat, lon_east
        self.model_error = [float(pointing_error_deg[0]), float(pointing_error_deg[1])]
        self.slew_noise_arcsec = slew_noise_arcsec
        self.drift_arcsec_min = tuple(drift_arcsec_min)
        self._rng = random.Random(seed)
        self._noise = (0.0, 0.0)                     # (ra on sky, dec) degrees, drawn per slew
        self._settled = clock()                      # drift accumulates from here
        self._slew = None                            # (start, from, to, duration)
        self._out = bytearray()
        self._lock = threading.RLock()               # the camera simulator reads true_radec()
        self.pulses = []
        self.high_precision = False
        self.log = []

    def _pos(self):
        """Reported position now; brings slews and axis moves up to date."""
        now = self.clock()
        self._advance(now)
        if self._slew:
            t0, (r0, d0), (r1, d1), dur = self._slew
            f = min(1.0, (now - t0) / dur) if dur > 0 else 1.0
            dra = ((r1 - r0 + 180) % 360) - 180
            self.ra, self.dec = (r0 + dra * f) % 360, d0 + (d1 - d0) * f
            if f >= 1.0:
                self._slew = None
        return self.ra, self.dec

    def _advance(self, now):
        """Turn the axes by what the moves in progress did since the last call."""
        for m in self._moves:
            d = m.rate * max(0.0, min(now, m.end) - m.done)
            m.done = max(m.done, min(now, m.end))
            if m.axis == "ra":
                self.ra = (self.ra + d) % 360
            else:
                self.dec += d
                self._gap = min(self.dec_backlash_arcsec / 3600.0, max(0.0, self._gap + d))
        self._moves = [m for m in self._moves if m.end > now]

    @property
    def moving(self):
        """An axis is turning (guide pulses and :M moves; not slews or tracking)."""
        with self._lock:
            self._advance(self.clock())
            return bool(self._moves)

    def _rate_deg_s(self, rate):
        if rate == "S":
            return self.slew_deg_s
        return (self.guide_rate if rate == "G" else self.RATES[rate]) * SIDEREAL_ARCSEC_S / 3600.0

    def _latency(self):
        return abs(self._rng.gauss(0, self.latency_jitter_s)) if self.latency_jitter_s else 0.0

    def _start_move(self, direction, rate, start, end=math.inf):
        self._pos()
        if self._slew:
            self.moves_during_slew += 1
            return
        axis = "dec" if direction in "ns" else "ra"
        for m in self._moves:                        # a new move on an axis replaces the old one
            if m.axis == axis:
                m.end = min(m.end, start)
        sign = 1 if direction in "ne" else -1
        self._moves.append(_Move(axis, sign * self._rate_deg_s(rate), start, end))

    def _halt(self, direction, when):
        sign = 1 if direction in "ne" else -1
        for m in self._moves:
            if m.axis == ("dec" if direction in "ns" else "ra") and m.rate * sign > 0:
                m.end = min(m.end, when)

    def _sky_errors(self):
        """(RA on the sky, Dec) degrees off the pointing model now: noise, drift, periodic error."""
        now = self.clock()
        drift_min = 0.0 if self._slew else max(0.0, now - self._settled) / 60.0
        pe = self.pe_arcsec * math.sin(2 * math.pi * (now - self._t0) / self.pe_period_s
                                       + math.radians(self.pe_phase_deg))
        return (self._noise[0] + (self.drift_arcsec_min[0] * drift_min + pe) / 3600.0,
                self._noise[1] + self.drift_arcsec_min[1] / 3600.0 * drift_min)

    def true_radec(self):
        """Where the telescope really points now (JNow degrees)."""
        with self._lock:
            ra, dec = self._pos()
            d_sky_ra, d_dec = self._sky_errors()
            return _offset(ra, dec, self.model_error[0], self.model_error[1] + d_dec - self._gap, d_sky_ra)

    def write(self, b):
        with self._lock:
            self._write(b)

    def _write(self, b):
        cmd = b.decode("latin-1")
        self.log.append(cmd)
        out = self._out
        if b == ACK:
            out += b"P"
        elif cmd == ":GVP#":
            out += b"Autostar#"
        elif cmd == ":GVN#":
            out += b"SIM1#"
        elif cmd == ":U#":
            self.high_precision = not self.high_precision
        elif cmd == ":GR#":
            ra, _ = self._pos()
            if self.high_precision:
                out += (fmt_ra(ra) + "#").encode()
            else:
                h = ra / 15
                out += f"{int(h):02d}:{(h - int(h)) * 60:04.1f}#".encode()
        elif cmd == ":GD#":
            _, dec = self._pos()
            out += (fmt_dec(dec).replace("*", "\xdf").replace(":", "'") + "#").encode("latin-1")
        elif cmd == ":D#":
            self._pos()
            out += b"\x7f\x7f#" if self._slew else b"#"
        elif cmd == ":Gt#":
            out += (fmt_dec(self.lat)[:6].replace("*", "\xdf") + "#").encode("latin-1")
        elif cmd == ":Gg#":
            lw = (-self.lon_east) % 360
            out += f"{int(lw):03d}\xdf{int(round((lw % 1) * 60)):02d}#".encode("latin-1")
        elif cmd.startswith(":Sr "):
            self.target = (parse_ra(cmd[4:]), self.target[1])
            out += b"1"
        elif cmd.startswith(":Sd "):
            self.target = (self.target[0], parse_dec(cmd[4:]))
            out += b"1"
        elif cmd == ":MS#":
            if self.target[1] < -90 + self.lat:     # never rises at this latitude
                out += b"1Object below horizon#"
            else:
                cur = self._pos()
                dist = astro.separation_deg(cur[0], cur[1], *self.target)
                dur = dist / self.slew_deg_s
                self._moves = []
                self._gap = self.dec_backlash_arcsec / 3600.0 if self.target[1] > cur[1] else 0.0
                self._slew = (self.clock(), cur, self.target, dur)
                sigma = self.slew_noise_arcsec / 3600.0
                self._noise = (self._rng.gauss(0, sigma), self._rng.gauss(0, sigma)) if sigma > 0 else (0.0, 0.0)
                self._settled = self.clock() + dur
                out += b"0"
        elif cmd == ":CM#":
            true_ra, true_dec = self.true_radec()
            self._slew = None
            self.ra, self.dec = self.target
            self._noise = (0.0, 0.0)
            self._settled = self.clock()
            pe_ra, _ = self._sky_errors()            # goes on; so does the backlash gap
            c = max(math.cos(math.radians(true_dec)), 1e-6)
            self.model_error = [((true_ra - pe_ra / c - self.ra + 180) % 360) - 180,
                                true_dec + self._gap - self.dec]
            out += b"Coordinates     matched.        #"
        elif cmd == ":Q#":
            self._pos()
            self._moves = []
            if self._slew:
                self._slew = None
                self._settled = self.clock()
        elif cmd in (":RG#", ":RC#", ":RM#", ":RS#"):
            self.rate = cmd[2]
        elif cmd.startswith(":Mg"):
            d, ms = cmd[3], int(cmd[4:8])
            self.pulses.append((d, ms))
            if not self.ignore_pulses:
                now = self.clock()
                self._start_move(d, "G", now, now + ms / 1000)
        elif cmd in (":Mn#", ":Ms#", ":Me#", ":Mw#"):
            self._start_move(cmd[2], self.rate, self.clock() + self._latency())
        elif cmd in (":Qn#", ":Qs#", ":Qe#", ":Qw#"):
            self._pos()
            self._halt(cmd[2], self.clock() + self._latency())
        elif cmd.startswith((":SG", ":SL", ":St", ":Sg")):
            out += b"1"
        elif cmd.startswith(":SC"):
            out += b"1Updating Planetary Data#                              #"
        else:
            pass   # unknown commands are ignored, like the hand box does

    def read(self, n):
        with self._lock:
            r, self._out[:] = bytes(self._out[:n]), self._out[n:]
            return r

    def read_until(self, term):
        with self._lock:
            i = self._out.find(term)
            if i < 0:
                r = bytes(self._out)
                self._out.clear()
                return r
            r = bytes(self._out[:i + 1])
            del self._out[:i + 1]
            return r

    def close(self):
        pass


class Clock:
    """Time as the guide moves see it (tests substitute a simulated one)."""

    @staticmethod
    def now():
        return time.monotonic()

    @staticmethod
    def wait(event, seconds):
        """Wait `seconds` or until `event` is set; True if it is."""
        return event.wait(seconds)


def _offset(ra, dec, d_ra_axis, d_dec, d_ra_sky):
    """(ra, dec) moved by an RA-axis offset (degrees of RA), a Dec offset and an RA offset on
    the sky (degrees of great circle at the resulting declination); past a pole the position
    is folded back over it."""
    dec2 = dec + d_dec
    ra2 = ra + d_ra_axis
    if dec2 > 90.0:
        dec2, ra2 = 180.0 - dec2, ra2 + 180.0
    elif dec2 < -90.0:
        dec2, ra2 = -180.0 - dec2, ra2 + 180.0
    c = math.cos(math.radians(dec2))
    if c > 1e-6:
        ra2 += d_ra_sky / c
    return ra2 % 360.0, dec2


class MountDevice:
    """Connects an LX200 controller to the event bus. Positions are published in J2000 (the
    frame of catalogues and plate solutions); conversion to JNow happens here, only.

    Who may move it: guide moves need the mount held (`acquire(owner)`), slews do not. The holder
    is to the mount what live view is to the camera: `goto` and `stop` by anyone end its move in
    progress and take the mount away from it (`mount.owner`), and its next `guide` raises
    MountBusy. `guide` also refuses while the mount slews. So a correction can never be mixed into
    a slew, and the user's commands always win."""

    GOTO_QUIET_S = 1.0       # after a goto, count as slewing at least this long (:D may lag)

    def __init__(self, bus, poll_s=1.0, sim_port_factory=None, clock=None):
        self.bus = bus
        self.poll_s = poll_s
        self.sim_port_factory = sim_port_factory or SimLX200Port   # what connect(sim=True) talks to
        self.lx = None
        self.port = None
        self.info = {}
        self._stop = threading.Event()
        self._thread = None
        self.position = None             # (ra_j2000, dec_j2000, slewing)
        self.clock = clock or Clock()    # times guide moves
        self.guide_method = "pulse"      # GUIDE_METHODS
        self._owner = None
        self._state_lock = threading.RLock()     # owner, abort flag, pending gotos
        self._motion_lock = threading.Lock()     # one of: a guide move, a goto, a position poll
        self._guide_abort = threading.Event()
        self._gotos = 0                  # gotos waiting for the motion lock or being sent
        self._last_goto = None

    @property
    def connected(self):
        return self.lx is not None

    def connect(self, device=None, sim=False):
        if self.lx is not None:
            return
        port = self.sim_port_factory() if sim else SerialPort(device)
        lx = LX200(port)
        try:
            mode = lx.alignment_mode()
            product, fw = lx.product(), lx.firmware()
            lx.ensure_high_precision()
            lat, lon = lx.site()
        except Exception:
            port.close()
            raise
        self.lx, self.port = lx, port
        self.info = {"product": product, "firmware": fw, "mode": mode, "site_lat": lat, "site_lon_east": lon,
                     "sim": sim}
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, name="mosaic-mount", daemon=True)
        self._thread.start()
        self.bus.emit("mount.connected", info=self.info)
        self.bus.log(f"mount connected: {product} {fw}, {mode} mode, site {lat:.3f} {lon:.3f}")

    def disconnect(self):
        if self.lx is None:
            return
        self._stop.set()
        self._take_away()
        if self._thread:
            self._thread.join(timeout=5)
        with self._motion_lock:                   # a guide move has sent its stop command
            port, self.lx, self.port, self.position = self.port, None, None, None
        try:
            port.close()
        finally:
            self.bus.emit("mount.disconnected")
            self.bus.log("mount disconnected")

    def require(self):
        if self.lx is None:
            raise MountError("mount not connected")
        return self.lx

    def _poll(self):
        while not self._stop.wait(self.poll_s):
            if not self._motion_lock.acquire(blocking=False):
                continue                          # a guide move is being timed; poll again later
            try:
                ra, dec = self.lx.radec()
                slewing = self.lx.slewing()
            except Exception as e:
                self.bus.emit("mount.error", message=f"mount poll failed: {e}")
                continue
            finally:
                self._motion_lock.release()
            try:
                now = _dt.datetime.now(_dt.timezone.utc)
                ra2k, dec2k = astro.jnow_to_j2000(ra, dec, now)
                self.position = (ra2k, dec2k, slewing)
                self.bus.emit("mount.position", ra=ra2k, dec=dec2k, ra_jnow=ra, dec_jnow=dec, slewing=slewing)
            except Exception as e:
                self.bus.emit("mount.error", message=f"mount poll failed: {e}")

    def read_position(self):
        """Fresh (ra, dec) J2000 from the controller (the polled `position` may be a second old)."""
        ra, dec = self.require().radec()
        return astro.jnow_to_j2000(ra, dec, _dt.datetime.now(_dt.timezone.utc))

    # J2000 in, JNow to the controller
    def goto(self, ra_j2000, dec_j2000):
        ra, dec = astro.j2000_to_jnow(ra_j2000, dec_j2000, _dt.datetime.now(_dt.timezone.utc))
        with self._state_lock:
            self._gotos += 1
            self._take_away()
        try:
            with self._motion_lock:               # the guide move in progress (if any) has ended
                self._last_goto = self.clock.now()
                self.require().goto(ra, dec)
        finally:
            with self._state_lock:
                self._gotos -= 1
        self.bus.emit("mount.goto", ra=ra_j2000, dec=dec_j2000)   # polling can miss a short slew
        self.bus.log(f"slewing to {astro.hms(ra_j2000)} {astro.dms(dec_j2000)} (J2000)")

    def sync(self, ra_j2000, dec_j2000):
        ra, dec = astro.j2000_to_jnow(ra_j2000, dec_j2000, _dt.datetime.now(_dt.timezone.utc))
        reply = self.require().sync(ra, dec)
        self.bus.log(f"synced to {astro.hms(ra_j2000)} {astro.dms(dec_j2000)} (J2000): {reply.strip()}")

    def wait_slew(self, timeout=300.0, poll=0.5):
        deadline = time.monotonic() + timeout
        while self.require().slewing():
            if time.monotonic() > deadline:
                self.stop()
                raise MountError("slew did not finish in time; stopped")
            time.sleep(poll)

    def stop(self):
        with self._state_lock:
            self._take_away()
            self.require().stop()
        self.bus.emit("mount.stop")
        self.bus.log("mount stopped")

    # --- guiding -----------------------------------------------------------------------------
    @property
    def owner(self):
        return self._owner

    def acquire(self, owner):
        """Hold the mount for guide moves. MountBusy if someone else holds it or a goto is on its way."""
        if owner is None:
            raise ValueError("owner must not be None")
        with self._state_lock:
            self.require()
            if self._gotos:
                raise MountBusy("the mount is slewing")
            if self._owner not in (None, owner):
                raise MountBusy(f"the mount is in use by {self._owner}")
            self._set_owner(owner)

    def release(self, owner):
        with self._state_lock:
            if owner is not None and self._owner == owner:
                self._set_owner(None)

    def _set_owner(self, owner):
        """Call with the state lock held; `mount.owner` is emitted under it, so in order."""
        previous, self._owner = self._owner, owner
        if owner != previous:
            self.bus.emit("mount.owner", owner=owner, previous=previous)

    def _take_away(self):
        with self._state_lock:
            self._set_owner(None)
            self._guide_abort.set()

    def is_slewing(self):
        """Asks the controller; also True just after a goto, before the controller may say so."""
        if self._gotos:
            return True
        recent = self._last_goto is not None and self.clock.now() - self._last_goto < self.GOTO_QUIET_S
        return recent or self.require().slewing()

    def guide(self, owner, ra_ms=0, dec_ms=0, cancel=None):
        """Turn the axes at the guide rate: `ra_ms` > 0 east, `dec_ms` > 0 north, both at once.
        Blocks until the move is over. Returns True, or False if it was cut short (goto,
        stop, disconnect, or the `cancel` event). MountBusy: slewing, or `owner` does not hold the mount."""
        axes = []
        for ms, plus, minus in ((ra_ms, "e", "w"), (dec_ms, "n", "s")):
            n = int(round(abs(ms)))
            if n > MAX_GUIDE_MS:
                raise ValueError(f"a guide move is at most {MAX_GUIDE_MS} ms")
            if n:
                axes.append((n, plus if ms > 0 else minus))
        axes.sort()
        method = self.guide_method
        if method not in GUIDE_METHODS:
            raise ValueError(f"the guide method is one of {', '.join(GUIDE_METHODS)}")
        with self._motion_lock:
            with self._state_lock:
                if owner is None or self._owner != owner:
                    raise MountBusy(f"{owner} does not hold the mount")
                self._guide_abort.clear()         # one move at a time: this one's flag
            if self.is_slewing():
                raise MountBusy("the mount is slewing")
            done = self._guide_axes(axes, method, cancel)
        self.bus.emit("mount.guide", ra_ms=int(round(ra_ms)), dec_ms=int(round(dec_ms)), method=method, owner=owner,
                      completed=done)
        return done

    def _guide_axes(self, axes, method, cancel):
        """Run the moves [(ms, direction)], shortest first; every one started is stopped, whatever
        happens (a pulse ends by itself, but is stopped too when it is cut short)."""
        lx, running, done = self.require(), {}, False
        try:
            if method == "timed" and axes:
                lx.guide_rate()
            for ms, d in axes:
                with self._state_lock:            # a stop() either sees this move or prevents it
                    if self._guide_abort.is_set():
                        return False
                    running[d] = self.clock.now() + ms / 1000.0
                    if method == "timed":
                        lx.move(d)
                    else:
                        lx.pulse_guide(d, ms)
            for _, d in axes:
                if self._guide_wait(running[d], cancel):
                    return False
                if method == "timed":
                    lx.halt(d)
                del running[d]
            done = True
        finally:
            if running:
                self._halt_all(lx, running)
        return done

    def _guide_wait(self, until, cancel):
        """Wait for the clock to reach `until`; True if aborted first."""
        while True:
            if self._guide_abort.is_set() or (cancel is not None and cancel.is_set()):
                return True
            left = until - self.clock.now()
            if left <= 0:
                return False
            self.clock.wait(self._guide_abort, min(left, 0.05))

    def _halt_all(self, lx, directions):
        for d in directions:
            for attempt in range(3):
                try:
                    lx.halt(d)
                    break
                except Exception as e:     # noqa: BLE001 - the other axis must be stopped too
                    if attempt == 2:
                        self.bus.log(f"could not stop the mount's {d} move: {e}; use the hand box", "error")

    def set_time_and_site(self, lat=None, lon_east=None):
        lx = self.require()
        lx.set_time()
        if lat is not None and lon_east is not None:
            lx.set_site(lat, lon_east)
        self.bus.log("mount time and date set from this computer")
