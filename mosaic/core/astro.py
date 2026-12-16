"""Small, dependency-free astronomy: Julian dates, sidereal time, precession, horizontal coordinates.

Accuracy targets are those of telescope pointing (arcseconds), not astrometry: precession uses
Meeus' rigorous method (Astronomical Algorithms, ch. 21, IAU 1976 constants); nutation and
annual aberration (up to ~20" each) are not applied. Mount controllers such as the Meade
Autostar/AudioStar work in "JNow" (equinox of date) coordinates, while catalogues and plate
solutions are J2000; converting between the two is mandatory: the difference is about 0.35 deg
in 2026, the size of the whole field of a long-focus setup.
"""
from __future__ import annotations

import datetime as _dt
import math

J2000 = 2451545.0


def julian_date(when: _dt.datetime) -> float:
    """Julian date (UTC treated as TT; the ~69 s difference does not matter here)."""
    if when.tzinfo is None:
        raise ValueError("use timezone-aware datetimes")
    u = when.astimezone(_dt.timezone.utc)
    y, m = u.year, u.month
    d = u.day + (u.hour + (u.minute + (u.second + u.microsecond / 1e6) / 60) / 60) / 24
    if m <= 2:
        y, m = y - 1, m + 12
    a = y // 100
    b = 2 - a + a // 4
    return math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1)) + d + b - 1524.5


def julian_epoch(jd: float) -> float:
    return 2000.0 + (jd - J2000) / 365.25


def gmst_deg(jd: float) -> float:
    """Greenwich mean sidereal time in degrees (Meeus 12.4)."""
    t = (jd - J2000) / 36525.0
    g = 280.46061837 + 360.98564736629 * (jd - J2000) + 0.000387933 * t * t - t ** 3 / 38710000.0
    return g % 360.0


def lst_hours(jd: float, lon_east_deg: float) -> float:
    return ((gmst_deg(jd) + lon_east_deg) % 360.0) / 15.0


def precess(ra_deg: float, dec_deg: float, jd_from: float, jd_to: float):
    """Rigorous precession of mean equatorial coordinates between two epochs (Meeus 21.2-21.4)."""
    T = (jd_from - J2000) / 36525.0
    t = (jd_to - jd_from) / 36525.0
    arc = 1 / 3600.0
    zeta = ((2306.2181 + 1.39656 * T - 0.000139 * T * T) * t + (0.30188 - 0.000344 * T) * t * t
            + 0.017998 * t ** 3) * arc
    z = ((2306.2181 + 1.39656 * T - 0.000139 * T * T) * t + (1.09468 + 0.000066 * T) * t * t
         + 0.018203 * t ** 3) * arc
    theta = ((2004.3109 - 0.85330 * T - 0.000217 * T * T) * t - (0.42665 + 0.000217 * T) * t * t
             - 0.041833 * t ** 3) * arc
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    zeta, z, theta = math.radians(zeta), math.radians(z), math.radians(theta)
    A = math.cos(dec) * math.sin(ra + zeta)
    B = math.cos(theta) * math.cos(dec) * math.cos(ra + zeta) - math.sin(theta) * math.sin(dec)
    C = math.sin(theta) * math.cos(dec) * math.cos(ra + zeta) + math.cos(theta) * math.sin(dec)
    ra2 = math.degrees(math.atan2(A, B) + z) % 360.0
    dec2 = math.degrees(math.asin(max(-1.0, min(1.0, C)))) if abs(C) < 0.99 else \
        math.copysign(math.degrees(math.acos(math.hypot(A, B))), C)
    return ra2, dec2


def j2000_to_jnow(ra_deg, dec_deg, when: _dt.datetime):
    return precess(ra_deg, dec_deg, J2000, julian_date(when))


def jnow_to_j2000(ra_deg, dec_deg, when: _dt.datetime):
    return precess(ra_deg, dec_deg, julian_date(when), J2000)


def altaz(ra_deg, dec_deg, when: _dt.datetime, lat_deg, lon_east_deg):
    """Altitude and azimuth (deg, azimuth from north through east) of JNow coordinates; no refraction."""
    ha = math.radians(lst_hours(julian_date(when), lon_east_deg) * 15.0 - ra_deg)
    dec, lat = math.radians(dec_deg), math.radians(lat_deg)
    alt = math.asin(math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha))
    az = math.atan2(-math.cos(dec) * math.sin(ha),
                    math.sin(dec) * math.cos(lat) - math.cos(dec) * math.sin(lat) * math.cos(ha))
    return math.degrees(alt), math.degrees(az) % 360.0


def separation_deg(ra1, dec1, ra2, dec2):
    """Great-circle distance (haversine, accurate at small angles)."""
    ra1, dec1, ra2, dec2 = map(math.radians, (ra1, dec1, ra2, dec2))
    h = math.sin((dec2 - dec1) / 2) ** 2 + math.cos(dec1) * math.cos(dec2) * math.sin((ra2 - ra1) / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(h))))


# --- sexagesimal formatting / parsing ------------------------------------------------------------
def hms(ra_deg, decimals=1):
    h = (ra_deg % 360.0) / 15.0
    s = round(h * 3600, decimals)
    hh, rem = divmod(s, 3600)
    mm, ss = divmod(rem, 60)
    return f"{int(hh) % 24:02d}h{int(mm):02d}m{ss:0{3 + decimals if decimals else 2}.{decimals}f}s"


def dms(dec_deg, decimals=0):
    sign = "-" if dec_deg < 0 else "+"
    s = round(abs(dec_deg) * 3600, decimals)
    dd, rem = divmod(s, 3600)
    mm, ss = divmod(rem, 60)
    return f"{sign}{int(dd):02d}°{int(mm):02d}'{ss:0{3 + decimals if decimals else 2}.{decimals}f}\""
