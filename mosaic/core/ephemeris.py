"""Planet ephemeris for planetary imaging: where Jupiter, Saturn and Mars are, and how they are
oriented on the sky (north-pole position angle, sub-Earth latitude, central meridian).

Method (no tables to download, everything here):

* Time: UTC -> TT with the leap-second table (TT = TAI + 32.184 s); TDB is taken equal to TT
  (they differ by < 2 ms).
* Heliocentric positions from the JPL "Keplerian elements for approximate positions of the major
  planets" (E. M. Standish, Table 1, valid 1800-2050: elements and their rates per century
  relative to the J2000 ecliptic and equinox). Earth is the Earth-Moon barycentre of the same
  table (Earth itself is at most 4700 km from it: < 2" as seen at Mars' or Jupiter's distance).
* Geocentric astrometric J2000 RA/Dec with light-time: the planet's position at t - tau, tau
  iterated from the distance. No aberration (<= 20.5") or nutation (<= 17").
* Orientation from the IAU WGCCRE rotation elements (Archinal et al. 2011, "IAU 2009"): pole
  (alpha0, delta0) in ICRF and prime-meridian angle W(d), evaluated at t - tau. Then
  (Explanatory Supplement / Meeus ch. 42-43):
    sub-Earth (planetocentric) latitude  D_E = asin(-sin d0 sin d - cos d0 cos d cos(a0 - a))
    pole position angle                  P   = atan2(cos d0 sin(a0 - a),
                                                     sin d0 cos d - cos d0 sin d cos(a0 - a))
    central meridian (west longitude)    CM  = W - K,  K = atan2(sin d0 cos d cos(a0 - a)
                                                     - sin d cos d0, cos d sin(a0 - a))
  P is measured from J2000 north through east (the frame of plate solutions, see
  core/solver.py); `pole_pa_date_deg` is the same angle from the north of the mean equator of
  date (precession applied, nutation not: < 0.005 deg).

Accuracy (measured in tests/test_ephemeris.py against astropy's independent "builtin"
ephemeris, ERFA epv00 + plan94, for 44 dates 2020-2030): RA/Dec of Jupiter within 5.8', Saturn
5.3', Mars 1.6' (the Keplerian table leaves out the Jupiter-Saturn perturbations); P within
0.03 deg and D_E within 0.04 deg. Against the worked examples in Meeus (Astronomical Algorithms,
2nd ed., 42.a, 43.a, 45.a, 1992): P and D_E within 0.01 deg for Mars and Jupiter, 0.025 deg for
Saturn. Jupiter's System II central meridian differs from Meeus' example by 0.4 deg and Mars'
by 0.25 deg (cause not established; derotation uses only the rotation rate, not this offset).
Positions are good enough to find a planet with a camera field of 15' or more, not for
astrometry; outside 1800-2050 they degrade quickly.
"""
from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass

from . import astro

AU_KM = 149597870.7
LIGHT_DAYS_PER_AU = 499.004783836 / 86400.0
OBLIQUITY_J2000 = 23.43928                    # deg (IAU 1976; IAU 2006 gives 23.439279)

# TAI - UTC from 1972 on: (first day in force, seconds)
_LEAP = [((1972, 1, 1), 10), ((1972, 7, 1), 11), ((1973, 1, 1), 12), ((1974, 1, 1), 13), ((1975, 1, 1), 14),
         ((1976, 1, 1), 15), ((1977, 1, 1), 16), ((1978, 1, 1), 17), ((1979, 1, 1), 18), ((1980, 1, 1), 19),
         ((1981, 7, 1), 20), ((1982, 7, 1), 21), ((1983, 7, 1), 22), ((1985, 7, 1), 23), ((1988, 1, 1), 24),
         ((1990, 1, 1), 25), ((1991, 1, 1), 26), ((1992, 7, 1), 27), ((1993, 7, 1), 28), ((1994, 7, 1), 29),
         ((1996, 1, 1), 30), ((1997, 7, 1), 31), ((1999, 1, 1), 32), ((2006, 1, 1), 33), ((2009, 1, 1), 34),
         ((2012, 7, 1), 35), ((2015, 7, 1), 36), ((2017, 1, 1), 37)]

# JPL Table 1 (1800-2050): a [au], e, I [deg], L [deg], long. perihelion [deg], long. node [deg];
# each followed by its rate per Julian century
_ELEMENTS = {
    "earth": ((1.00000261, 0.00000562), (0.01671123, -0.00004392), (-0.00001531, -0.01294668),
              (100.46457166, 35999.37244981), (102.93768193, 0.32327364), (0.0, 0.0)),
    "mars": ((1.52371034, 0.00001847), (0.09339410, 0.00007882), (1.84969142, -0.00813131),
             (-4.55343205, 19140.30268499), (-23.94362959, 0.44441088), (49.55953891, -0.29257343)),
    "jupiter": ((5.20288700, -0.00011607), (0.04838624, -0.00013253), (1.30439695, -0.00183714),
                (34.39644051, 3034.74612775), (14.72847983, 0.21252668), (100.47390909, 0.20469106)),
    "saturn": ((9.53667594, -0.00125060), (0.05386179, -0.00050991), (2.48599187, 0.00193609),
               (49.95424423, 1222.49362201), (92.59887831, -0.41897216), (113.66242448, -0.28867794)),
}


@dataclass(frozen=True)
class Planet:
    name: str
    pole_ra: tuple            # alpha0 = c0 + c1 * T (T: Julian centuries TDB from J2000), deg
    pole_dec: tuple
    radius_eq_km: float
    radius_pol_km: float
    systems: dict             # rotation system -> (W0 deg, deg/day): W = W0 + rate * d (d: days from J2000)
    default_system: str
    period_note: str

    @property
    def flattening(self):
        return 1.0 - self.radius_pol_km / self.radius_eq_km

    def rate_deg_per_day(self, system=None):
        return self.systems[system or self.default_system][1]

    def period_hours(self, system=None):
        return 360.0 / self.rate_deg_per_day(system) * 24.0


# IAU 2009 (Archinal et al. 2011) poles and System III / Mars W; Jupiter Systems I and II are the
# historical IAU definitions (Davies et al. 1980: W = 67.1 + 877.900 d and 43.3 + 870.270 d).
# Jupiter's small periodic pole terms (< 0.001 deg) are left out.
PLANETS = {
    "jupiter": Planet("Jupiter", (268.056595, -0.006499), (64.495303, 0.002413), 71492.0, 66854.0,
                      {"I": (67.1, 877.900), "II": (43.3, 870.270), "III": (284.95, 870.5360000)}, "II",
                      "System II, 9h55m40.6s (the rotation of most of the disc away from the equator)"),
    "saturn": Planet("Saturn", (40.589, -0.036), (83.537, -0.004), 60268.0, 54364.0,
                     {"III": (38.90, 810.7939024),
                      "atmosphere": (0.0, 360.0 / (10.0 + 33.0 / 60 + 38.0 / 3600) * 24.0)},
                     "atmosphere",
                     "10h33m38s (Read et al. 2009, the rotation of the deep atmosphere; System III is 10h39m22s)"),
    "mars": Planet("Mars", (317.68143, -0.1061), (52.88650, -0.0609), 3396.19, 3376.20,
                   {"IAU": (176.630, 350.89198226)}, "IAU", "24h37m22.7s"),
}


def planet(name: str) -> Planet:
    try:
        return PLANETS[name.strip().lower()]
    except KeyError:
        raise ValueError(f"unknown planet {name!r} (known: {', '.join(p.name for p in PLANETS.values())})") from None


# --- time ---------------------------------------------------------------------------------------------
def tai_minus_utc(when: _dt.datetime) -> float:
    u = when.astimezone(_dt.timezone.utc)
    if u.year < 1972:
        return 10.0                   # before the leap-second era; ~ +-2 s, irrelevant here
    out = 10
    for (y, m, d), s in _LEAP:
        if (u.year, u.month, u.day) >= (y, m, d):
            out = s
    return float(out)


def jd_tt(when: _dt.datetime) -> float:
    """Julian date in TT (= TDB to 2 ms) of an aware datetime in any time zone."""
    return astro.julian_date(when) + (tai_minus_utc(when) + 32.184) / 86400.0


# --- positions ----------------------------------------------------------------------------------------
def _kepler(m, e):
    """Eccentric anomaly (rad) for mean anomaly m (rad), Newton iteration."""
    E = m + e * math.sin(m)
    for _ in range(30):
        d = (E - e * math.sin(E) - m) / (1.0 - e * math.cos(E))
        E -= d
        if abs(d) < 1e-14:
            break
    return E


def heliocentric(body: str, jd: float):
    """(x, y, z) in au, J2000 equatorial, of `body` ("earth" = Earth-Moon barycentre) at TDB jd."""
    T = (jd - astro.J2000) / 36525.0
    (a, e, inc, L, peri, node) = (c0 + c1 * T for c0, c1 in _ELEMENTS[body])
    w = math.radians(peri - node)
    M = math.radians((L - peri + 180.0) % 360.0 - 180.0)
    E = _kepler(M, e)
    xp, yp = a * (math.cos(E) - e), a * math.sqrt(1.0 - e * e) * math.sin(E)
    O, I = math.radians(node), math.radians(inc)
    cw, sw, cO, sO, cI, sI = math.cos(w), math.sin(w), math.cos(O), math.sin(O), math.cos(I), math.sin(I)
    x = (cw * cO - sw * sO * cI) * xp + (-sw * cO - cw * sO * cI) * yp
    y = (cw * sO + sw * cO * cI) * xp + (-sw * sO + cw * cO * cI) * yp
    z = (sw * sI) * xp + (cw * sI) * yp
    eps = math.radians(OBLIQUITY_J2000)
    return x, y * math.cos(eps) - z * math.sin(eps), y * math.sin(eps) + z * math.cos(eps)


def geocentric(body: str, jd: float):
    """(vector Earth->planet in au at the time the light left, light time in days), J2000."""
    ex, ey, ez = heliocentric("earth", jd)
    tau = 0.0
    for _ in range(5):
        px, py, pz = heliocentric(body, jd - tau)
        v = (px - ex, py - ey, pz - ez)
        tau_new = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) * LIGHT_DAYS_PER_AU
        if abs(tau_new - tau) < 1e-9:
            tau = tau_new
            break
        tau = tau_new
    return v, tau


@dataclass(frozen=True)
class Ephemeris:
    planet: str
    when: _dt.datetime
    jd_tt: float
    ra: float                    # J2000 astrometric, deg
    dec: float
    distance_au: float
    light_time_s: float
    sun_distance_au: float
    phase_angle_deg: float       # Sun-planet-Earth
    diameter_arcsec: float       # equatorial
    polar_diameter_arcsec: float  # apparent, foreshortened by D_E
    pole_pa_deg: float           # north pole PA, from J2000 north through east
    pole_pa_date_deg: float      # the same from the north of the mean equator of date
    sub_earth_lat_deg: float     # planetocentric D_E
    cm_deg: float                # central meridian, west longitude, in `system`
    system: str
    flattening: float

    def describe(self):
        return (f"{self.planet}: {astro.hms(self.ra)} {astro.dms(self.dec)} (J2000), "
                f"diameter {self.diameter_arcsec:.1f}\", P {self.pole_pa_deg:.2f} deg, "
                f"D_E {self.sub_earth_lat_deg:+.2f} deg, CM({self.system}) {self.cm_deg:.1f} deg")


def _position_angle(ra1, dec1, ra2, dec2):
    """PA (deg, north through east) of point 2 seen from point 1."""
    d1, d2, dra = math.radians(dec1), math.radians(dec2), math.radians(ra2 - ra1)
    return math.degrees(math.atan2(math.sin(dra) * math.cos(d2),
                                   math.cos(d1) * math.sin(d2) - math.sin(d1) * math.cos(d2) * math.cos(dra)))


def orientation(ra, dec, pole_ra, pole_dec, w_deg):
    """(P, D_E, CM) in deg for a body at astrometric (ra, dec) with pole (pole_ra, pole_dec) and
    prime-meridian angle W; formulas in the module docstring."""
    a, d, a0, d0 = map(math.radians, (ra, dec, pole_ra, pole_dec))
    de = math.degrees(math.asin(max(-1.0, min(1.0, -math.sin(d0) * math.sin(d)
                                              - math.cos(d0) * math.cos(d) * math.cos(a0 - a)))))
    p = math.degrees(math.atan2(math.cos(d0) * math.sin(a0 - a),
                                math.sin(d0) * math.cos(d) - math.cos(d0) * math.sin(d) * math.cos(a0 - a))) % 360.0
    k = math.degrees(math.atan2(math.sin(d0) * math.cos(d) * math.cos(a0 - a) - math.sin(d) * math.cos(d0),
                                math.cos(d) * math.sin(a0 - a)))
    return p, de, (w_deg - k) % 360.0


def ephemeris(name: str, when: _dt.datetime, system: str | None = None) -> Ephemeris:
    """Position and orientation of Jupiter, Saturn or Mars at `when` (aware datetime)."""
    pl = planet(name)
    key = name.strip().lower()
    system = system or pl.default_system
    if system not in pl.systems:
        raise ValueError(f"{pl.name} has no rotation system {system!r} ({', '.join(pl.systems)})")
    jd = jd_tt(when)
    v, tau = geocentric(key, jd)
    dist = math.sqrt(sum(c * c for c in v))
    ra = math.degrees(math.atan2(v[1], v[0])) % 360.0
    dec = math.degrees(math.asin(v[2] / dist))
    t_emit = jd - tau
    T = (t_emit - astro.J2000) / 36525.0
    a0 = pl.pole_ra[0] + pl.pole_ra[1] * T
    d0 = pl.pole_dec[0] + pl.pole_dec[1] * T
    w0, rate = pl.systems[system]
    p, de, cm = orientation(ra, dec, a0, d0, w0 + rate * (t_emit - astro.J2000))
    # the PA of J2000 north in the frame of date (precession rotates the sky around the pole of date)
    ra_n, dec_n = astro.precess(ra, min(dec + 0.01, 89.999), astro.J2000, jd)
    ra_d, dec_d = astro.precess(ra, dec, astro.J2000, jd)
    north_turn = _position_angle(ra_d, dec_d, ra_n, dec_n)
    sx, sy, sz = (c for c in heliocentric(key, t_emit))
    r_sun = math.sqrt(sx * sx + sy * sy + sz * sz)
    # phase angle: between planet->Sun (-s) and planet->Earth (-v)
    cos_ph = (sx * v[0] + sy * v[1] + sz * v[2]) / (r_sun * dist)
    diam = 2.0 * math.degrees(math.atan(pl.radius_eq_km / (dist * AU_KM))) * 3600.0
    k = math.sqrt((1.0 - pl.flattening) ** 2 * math.cos(math.radians(de)) ** 2 + math.sin(math.radians(de)) ** 2)
    return Ephemeris(pl.name, when, jd, ra, dec, dist, tau * 86400.0, r_sun,
                     math.degrees(math.acos(max(-1.0, min(1.0, cos_ph)))), diam, diam * k, p,
                     (p + north_turn) % 360.0, de, cm, system, pl.flattening)


def rotation_deg(name: str, seconds: float, system: str | None = None) -> float:
    """How far the planet turns (deg, CM longitude increase) in `seconds`."""
    return planet(name).rate_deg_per_day(system) * seconds / 86400.0


def disc_diameter_px(eph: Ephemeris, focal_length_mm: float, pixel_um: float = 2.4, binning: int = 1) -> float:
    scale = 206.264806 * pixel_um * binning / focal_length_mm
    return eph.diameter_arcsec / scale
