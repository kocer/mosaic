"""LX200 protocol and MountDevice on the simulated controller."""
import datetime as dt
import time

import pytest

from mosaic.core import astro
from mosaic.core.events import Bus
from mosaic.core.mount import LX200, MountDevice, MountError, SimLX200Port, fmt_dec, fmt_ra, parse_dec, parse_ra


def test_parse_and_format():
    assert parse_ra("05:35:17#") == pytest.approx((5 + 35 / 60 + 17 / 3600) * 15)
    assert parse_ra("05:35.3") == pytest.approx((5 + 35.3 / 60) * 15)
    assert parse_dec("-05\xdf23'28#") == pytest.approx(-(5 + 23 / 60 + 28 / 3600))
    assert parse_dec("+41*02") == pytest.approx(41 + 2 / 60)
    assert fmt_ra(83.8221) == "05:35:17" and fmt_dec(-5.3911) == "-05*23:28"
    assert fmt_ra(359.9999) == "00:00:00"
    for v in (0.0, 12.3456, -89.99, 45.5):
        assert parse_dec(fmt_dec(v)) == pytest.approx(v, abs=1 / 3600)


def test_protocol_on_sim():
    port = SimLX200Port(slew_deg_s=200)
    lx = LX200(port)
    assert lx.alignment_mode() == "polar"
    lx.ensure_high_precision()
    assert ":U#" in port.log and port.high_precision
    lat, lon = lx.site()
    # the hand box reports the site to whole arcminutes
    assert lat == pytest.approx(41.03, abs=1 / 60) and lon == pytest.approx(28.95, abs=1 / 60)
    lx.goto(83.8, -5.4)
    while lx.slewing():
        time.sleep(0.01)
    ra, dec = lx.radec()
    assert astro.separation_deg(ra, dec, 83.8, -5.4) < 8 / 3600   # 1 s of RA = 15" resolution
    with pytest.raises(MountError):
        lx.goto(0, -80)                                      # never rises at 41 N
    lx.pulse_guide("n", 1000)
    assert port.pulses == [("n", 1000)]


def test_device_converts_j2000_to_jnow():
    bus = Bus()
    events = []
    bus.subscribe("mount.*", lambda t, **d: events.append((t, d)))
    m = MountDevice(bus, poll_s=0.05)
    m.connect(sim=True)
    try:
        m.port.slew_deg_s = 500
        m.goto(83.8221, -5.3911)                             # M42, J2000
        m.wait_slew(timeout=5, poll=0.01)
        jnow = m.lx.radec()
        want = astro.j2000_to_jnow(83.8221, -5.3911, dt.datetime.now(dt.timezone.utc))
        assert astro.separation_deg(*jnow, *want) < 8 / 3600         # the controller got JNow (1 s RA steps)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not (m.position and not m.position[2]):
            time.sleep(0.02)
        ra, dec, slewing = m.position
        assert not slewing and astro.separation_deg(ra, dec, 83.8221, -5.3911) < 8 / 3600   # reported J2000
        m.sync(83.9, -5.3)
        assert any(t == "mount.position" for t, _ in events)
    finally:
        m.disconnect()
    assert events[-1][0] == "mount.disconnected"
