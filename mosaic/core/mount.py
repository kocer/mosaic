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
"""
from __future__ import annotations

import datetime as _dt
import math
import random
import threading
import time

from . import astro

ACK = b"\x06"


class MountError(RuntimeError):
    pass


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
        if direction not in "nsew" or len(direction) != 1:
            raise ValueError("direction is one of n, s, e, w")
        self._send(f":Mg{direction}{max(0, min(9999, int(ms))):04d}#")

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
    """

    def __init__(self, slew_deg_s=3.0, lat=41.03, lon_east=28.95, pointing_error_deg=(0.0, 0.0),
                 slew_noise_arcsec=0.0, drift_arcsec_min=(0.0, 0.0), seed=None):
        self.timeout = 2
        self.ra, self.dec = 0.0, 90.0                # JNow, parked at the pole
        self.target = (0.0, 0.0)
        self.slew_deg_s = slew_deg_s
        self.lat, self.lon_east = lat, lon_east
        self.model_error = [float(pointing_error_deg[0]), float(pointing_error_deg[1])]
        self.slew_noise_arcsec = slew_noise_arcsec
        self.drift_arcsec_min = tuple(drift_arcsec_min)
        self._rng = random.Random(seed)
        self._noise = (0.0, 0.0)                     # (ra on sky, dec) degrees, drawn per slew
        self._settled = time.monotonic()             # drift accumulates from here
        self._slew = None                            # (start, from, to, duration)
        self._out = bytearray()
        self._lock = threading.RLock()               # the camera simulator reads true_radec()
        self.pulses = []
        self.high_precision = False
        self.log = []

    def _pos(self):
        if self._slew:
            t0, (r0, d0), (r1, d1), dur = self._slew
            f = min(1.0, (time.monotonic() - t0) / dur) if dur > 0 else 1.0
            dra = ((r1 - r0 + 180) % 360) - 180
            self.ra, self.dec = (r0 + dra * f) % 360, d0 + (d1 - d0) * f
            if f >= 1.0:
                self._slew = None
        return self.ra, self.dec

    def true_radec(self):
        """Where the telescope really points now (JNow degrees)."""
        with self._lock:
            ra, dec = self._pos()
            now = time.monotonic()
            drift_min = 0.0 if self._slew else max(0.0, now - self._settled) / 60.0
            d_sky_ra = self._noise[0] + self.drift_arcsec_min[0] / 3600.0 * drift_min
            d_dec = self._noise[1] + self.drift_arcsec_min[1] / 3600.0 * drift_min
            return _offset(ra, dec, self.model_error[0], self.model_error[1] + d_dec, d_sky_ra)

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
                self._slew = (time.monotonic(), cur, self.target, dur)
                sigma = self.slew_noise_arcsec / 3600.0
                self._noise = (self._rng.gauss(0, sigma), self._rng.gauss(0, sigma)) if sigma > 0 else (0.0, 0.0)
                self._settled = time.monotonic() + dur
                out += b"0"
        elif cmd == ":CM#":
            true_ra, true_dec = self.true_radec()
            self._slew = None
            self.ra, self.dec = self.target
            self.model_error = [((true_ra - self.ra + 180) % 360) - 180, true_dec - self.dec]
            self._noise = (0.0, 0.0)
            self._settled = time.monotonic()
            out += b"Coordinates     matched.        #"
        elif cmd == ":Q#":
            self._pos()
            if self._slew:
                self._slew = None
                self._settled = time.monotonic()
        elif cmd.startswith(":Mg"):
            d, ms = cmd[3], int(cmd[4:8])
            self.pulses.append((d, ms))
            step = ms / 1000 * 15 / 3600 * 0.5               # 0.5x sidereal guide rate
            if d in "ns":
                self.dec += step if d == "n" else -step
            else:
                self.ra = (self.ra + (step if d == "e" else -step)) % 360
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
    frame of catalogues and plate solutions); conversion to JNow happens here, only."""

    def __init__(self, bus, poll_s=1.0, sim_port_factory=None):
        self.bus = bus
        self.poll_s = poll_s
        self.sim_port_factory = sim_port_factory or SimLX200Port   # what connect(sim=True) talks to
        self.lx = None
        self.port = None
        self.info = {}
        self._stop = threading.Event()
        self._thread = None
        self.position = None             # (ra_j2000, dec_j2000, slewing)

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
        if self._thread:
            self._thread.join(timeout=5)
        try:
            self.port.close()
        finally:
            self.lx = self.port = None
            self.position = None
            self.bus.emit("mount.disconnected")
            self.bus.log("mount disconnected")

    def require(self):
        if self.lx is None:
            raise MountError("mount not connected")
        return self.lx

    def _poll(self):
        while not self._stop.wait(self.poll_s):
            try:
                ra, dec = self.lx.radec()
                slewing = self.lx.slewing()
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
        self.require().goto(ra, dec)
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
        self.require().stop()
        self.bus.log("mount stopped")

    def pulse_guide(self, direction, ms):
        self.require().pulse_guide(direction, ms)

    def set_time_and_site(self, lat=None, lon_east=None):
        lx = self.require()
        lx.set_time()
        if lat is not None and lon_east is not None:
            lx.set_site(lat, lon_east)
        self.bus.log("mount time and date set from this computer")
