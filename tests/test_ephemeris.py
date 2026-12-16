"""Planet ephemeris: pole position angle P and sub-Earth latitude D_E checked two independent ways.

1. Worked examples of Meeus, Astronomical Algorithms (2nd ed.): 42.a (Mars, 1992 Nov 9 0h TD:
   D_E +12.44, P 347.64), 43.a (Jupiter, 1992 Dec 16 0h UT: D_E -2.48, P 24.80) and 45.a
   (Saturn's rings, 1992 Dec 16 0h TD: B +16.442 = Saturnicentric latitude of the Earth = D_E,
   P 6.741). Meeus' P is measured from the north of the true equator of date, so the test
   compares `pole_pa_date_deg`. His positions come from VSOP87, ours from the JPL Keplerian
   table: the tolerance (0.03 deg, Saturn 0.05 deg) covers our position error.
2. astropy's "builtin" ephemeris (ERFA epv00 for the Earth and plan94 for the planets, a
   theory independent of the JPL Keplerian table used here) gives the light-time corrected
   geocentric direction for 44 dates 2020-2030; P and D_E are then computed from it by vector
   projection of the IAU pole (not with the spherical formulas of core/ephemeris.py). This
   checks positions, light time and the formulas, not the IAU pole constants themselves
   (those are checked by 1., where Meeus used older, independent pole values).
"""
import datetime as dt
import math

import numpy as np
import pytest

from mosaic.core import astro, ephemeris as E

UTC = dt.timezone.utc


@pytest.mark.parametrize("name, when, de, p, tol", [
    ("mars", dt.datetime(1992, 11, 9, tzinfo=UTC) - dt.timedelta(seconds=59.184), 12.44, 347.64, 0.03),
    ("jupiter", dt.datetime(1992, 12, 16, tzinfo=UTC), -2.48, 24.80, 0.03),
    ("saturn", dt.datetime(1992, 12, 16, tzinfo=UTC) - dt.timedelta(seconds=59.184), 16.442, 6.741, 0.05),
])
def test_meeus_examples(name, when, de, p, tol):
    e = E.ephemeris(name, when)
    assert e.sub_earth_lat_deg == pytest.approx(de, abs=tol)
    assert e.pole_pa_date_deg == pytest.approx(p, abs=tol)


def test_time_scale():
    when = dt.datetime(2026, 12, 16, tzinfo=UTC)
    assert (E.jd_tt(when) - astro.julian_date(when)) * 86400 == pytest.approx(69.184, abs=1e-3)
    assert E.tai_minus_utc(dt.datetime(1992, 6, 30, tzinfo=UTC)) == 26
    assert E.tai_minus_utc(dt.datetime(1992, 7, 1, tzinfo=UTC)) == 27


def _astropy_reference(name, when):
    from astropy.utils import iers
    iers.conf.auto_download = False
    from astropy.coordinates import get_body, solar_system_ephemeris
    from astropy.time import Time
    import astropy.units as u
    with solar_system_ephemeris.set("builtin"):
        c = get_body(name, Time(when)).cartesian.xyz.to(u.au).value
    return c / np.linalg.norm(c)


@pytest.mark.filterwarnings("ignore:ERFA function", "ignore:leap-second file is expired")   # astropy's table ends
def test_against_astropy():
    worst = {}
    for name in ("jupiter", "saturn", "mars"):
        pl = E.planet(name)
        for year in range(2020, 2031):
            for month in (1, 4, 7, 10):
                when = dt.datetime(year, month, 15, 3, tzinfo=UTC)
                e = E.ephemeris(name, when)
                u = _astropy_reference(name, when)
                ra = math.degrees(math.atan2(u[1], u[0])) % 360
                dec = math.degrees(math.asin(u[2]))
                T = (e.jd_tt - e.light_time_s / 86400 - 2451545.0) / 36525
                a0 = math.radians(pl.pole_ra[0] + pl.pole_ra[1] * T)
                d0 = math.radians(pl.pole_dec[0] + pl.pole_dec[1] * T)
                pole = np.array([math.cos(d0) * math.cos(a0), math.cos(d0) * math.sin(a0), math.sin(d0)])
                de = -math.degrees(math.asin(pole @ u))
                z = np.array([0.0, 0.0, 1.0])
                north = z - (z @ u) * u
                north /= np.linalg.norm(north)
                east = np.cross(z, u)
                east /= np.linalg.norm(east)
                p = math.degrees(math.atan2(pole @ east, pole @ north)) % 360
                w = worst.setdefault(name, [0.0, 0.0, 0.0])
                w[0] = max(w[0], astro.separation_deg(ra, dec, e.ra, e.dec) * 60)
                w[1] = max(w[1], abs((p - e.pole_pa_deg + 180) % 360 - 180))
                w[2] = max(w[2], abs(de - e.sub_earth_lat_deg))
    # measured 2026-12: position 5.8' / 5.3' / 1.6', P 0.028 / 0.007 / 0.013 deg, D_E 0.004 / 0.041 / 0.005 deg
    assert worst["jupiter"][0] < 8 and worst["saturn"][0] < 8 and worst["mars"][0] < 2.5, worst
    for name, (_, dp, dde) in worst.items():
        assert dp < 0.05 and dde < 0.06, (name, worst[name])


def test_rotation_and_geometry_values():
    jup = E.planet("Jupiter")
    assert jup.period_hours() * 3600 == pytest.approx(9 * 3600 + 55 * 60 + 40.6, abs=0.1)      # System II
    assert E.planet("mars").period_hours() * 3600 == pytest.approx(24 * 3600 + 37 * 60 + 22.7, abs=0.1)
    assert E.planet("saturn").period_hours() == pytest.approx(10 + 33 / 60 + 38 / 3600, abs=1e-6)
    assert E.rotation_deg("jupiter", 600) == pytest.approx(6.0435, abs=1e-3)       # 10 minutes
    a = E.ephemeris("jupiter", dt.datetime(2026, 12, 16, tzinfo=UTC))
    b = E.ephemeris("jupiter", dt.datetime(2026, 12, 16, 0, 10, tzinfo=UTC))
    # the central meridian moves by the System II rate (light time changes by a fraction of a second)
    assert (b.cm_deg - a.cm_deg) % 360 == pytest.approx(6.0435, abs=0.01)
    assert 30 < a.diameter_arcsec < 50 and a.polar_diameter_arcsec < a.diameter_arcsec
    assert 0 <= a.phase_angle_deg < 12
    with pytest.raises(ValueError):
        E.ephemeris("pluto", dt.datetime(2026, 1, 1, tzinfo=UTC))
