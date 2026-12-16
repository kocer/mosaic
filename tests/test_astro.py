"""Astronomy helpers against worked examples from Meeus, Astronomical Algorithms (2nd ed.)."""
import datetime as dt
import math

from mosaic.core import astro


def test_julian_date_meeus_7a():
    # Example 7.a: 1957 Oct 4.81 -> JD 2436116.31
    when = dt.datetime(1957, 10, 4, tzinfo=dt.timezone.utc) + dt.timedelta(days=0.81)
    assert abs(astro.julian_date(when) - 2436116.31) < 1e-6


def test_gmst_meeus_12b():
    # Example 12.b: 1987 Apr 10, 19h21m00s UT -> GMST 8h34m57.0896s = 128.7378734 deg
    when = dt.datetime(1987, 4, 10, 19, 21, 0, tzinfo=dt.timezone.utc)
    assert abs(astro.gmst_deg(astro.julian_date(when)) - 128.7378734) < 1e-5


def test_precession_meeus_21b():
    # Example 21.b: theta Persei, J2000.0 RA 2h44m11.986s Dec +49d13'42.48" (proper motion applied
    # in the book: 2h44m12.975s +49d13'39.90" at the target epoch) -> 2028 Nov 13.19 TD:
    # RA 2h46m11.331s, Dec +49d20'54.54"
    ra0 = (2 + 44 / 60 + 12.975 / 3600) * 15
    dec0 = 49 + 13 / 60 + 39.90 / 3600
    jd = 2462088.69
    ra, dec = astro.precess(ra0, dec0, astro.J2000, jd)
    assert abs(ra - (2 + 46 / 60 + 11.331 / 3600) * 15) * 3600 < 0.15 * 15    # < 0.15 s of RA
    assert abs(dec - (49 + 20 / 60 + 54.54 / 3600)) * 3600 < 0.2
    back = astro.precess(ra, dec, jd, astro.J2000)
    assert astro.separation_deg(ra0, dec0, *back) * 3600 < 0.01


def test_jnow_shift_size_2026():
    when = dt.datetime(2026, 12, 16, tzinfo=dt.timezone.utc)
    ra, dec = astro.j2000_to_jnow(83.8221, -5.3911, when)     # M42
    sep = astro.separation_deg(83.8221, -5.3911, ra, dec)
    assert 0.3 < sep < 0.45            # why JNow vs J2000 matters for a 0.3-0.5 deg field


def test_altaz_polaris_altitude_equals_latitude():
    when = dt.datetime(2026, 12, 16, 20, tzinfo=dt.timezone.utc)
    ra, dec = astro.j2000_to_jnow(37.95, 89.264, when)
    alt, az = astro.altaz(ra, dec, when, 41.03, 28.95)
    assert abs(alt - 41.03) < 1.0 and (az < 2 or az > 358)


def test_formatting():
    assert astro.hms(83.8221) == "05h35m17.3s"
    assert astro.dms(-5.3911) == "-05°23'28\""
    assert math.isclose(astro.separation_deg(10, 10, 10, 10.5), 0.5, rel_tol=1e-9)
