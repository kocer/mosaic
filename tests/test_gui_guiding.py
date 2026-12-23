"""Offscreen GUI: the Guiding panel edits the guider's settings, shows its events in the theme's
colours, and calibrates the simulated mount through the simulated sky."""
import os
import time

import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtGui, QtTest, QtWidgets  # noqa: E402

from mosaic.core.guidecal import Calibration  # noqa: E402
from mosaic.core.skysim import StarCatalogue  # noqa: E402

from guidesim import FIELD, ROI, SimClock  # noqa: E402

_cat = StarCatalogue()
needs_index = pytest.mark.skipif(not _cat.available(), reason=_cat.why_unavailable())
_cat.close()


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path))
    from mosaic.gui.mainwindow import Context, MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ctx = Context(app)
    ctx.profile.storage_root = str(tmp_path / "frames")
    ctx.profile.focal_length_mm = 400.0
    ctx.sky_sim_options = {"time_scale": 0.02}
    win = MainWindow(ctx)
    win.show()
    yield win
    win.close()


def wait_for(cond, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QtTest.QTest.qWait(20)
        if cond():
            return True
    return False


def frame(t, ra, dec):
    return dict(source="sequence", index=1, time=t, ok=True, message="", dx=ra, dy=dec, ra=ra, dec=dec, unit="arcsec",
                rms_ra=0.5, rms_dec=0.25, rms_total=0.56)


def test_settings_events_and_theme(window):
    ctx, p = window.ctx, window.guiding_panel
    assert ctx.guider.settings.method == "pulse" and not p.cal_btn.isEnabled()
    p.method.setCurrentIndex(p.method.findData("timed"))
    p.aggr_ra.setValue(60)
    p.dither_every.setValue(3)
    p.seq_on.setChecked(True)
    s = ctx.guider.settings
    assert (s.method, ctx.mount.guide_method, s.dither_every, s.sequence_enabled) == ("timed", "timed", 3, True)
    assert s.aggressiveness_ra == pytest.approx(0.6)
    ctx.guider.update(dither_px=8.0)                      # changed elsewhere: the panel follows
    assert wait_for(lambda: p.dither_px.value() == 8.0)

    ctx.guider._set_calibration(Calibration((6.0, 0.0), (0.0, -6.0), backlash_s=0.5), "measured", "calibrated")
    assert wait_for(lambda: "6.00 px/s" in p.cal_values["ra"].text())
    assert "500 ms" in p.cal_values["backlash"].text() and p.cal_values["ortho"].text().startswith("0.0")

    for i in range(5):
        ctx.bus.emit("guide.frame", **frame(100.0 + i, 0.1 * i, -0.2 * i))
        ctx.bus.emit("guide.correction", source="sequence", index=i, time=100.0 + i, ra_ms=-50, dec_ms=0,
                     reason="drift", skipped="")
    assert wait_for(lambda: len(p._sent) == 5)
    x, y = p.ra_curve.getData()
    assert list(x) == [0, 1, 2, 3, 4] and y[-1] == pytest.approx(0.4)
    assert len(p.ra_sent.getData()[0]) == 10 and not p._sent[0][2]
    assert 'RA 0.50"' in p.rms.text() and 'total 0.56"' in p.rms.text()
    ctx.bus.emit("guide.state", source="sequence", state="lost", message="clouds")
    assert wait_for(lambda: "clouds" in p.state.text())

    def pen(curve):
        return QtGui.QColor(curve.opts["pen"].color()).name()
    assert pen(p.ra_curve) == ctx.colors["accent"]
    window.set_night(True)
    assert pen(p.ra_curve) == ctx.colors["accent"] and pen(p.dec_curve) == ctx.colors["dim"]
    assert p.plots.backgroundBrush().color().name() == ctx.colors["base"]
    window.set_night(False)


@needs_index
def test_calibrate_and_abort_from_the_panel(window):
    ctx, p = window.ctx, window.guiding_panel
    clock = SimClock()
    ctx.sim_mount_options.update(slew_deg_s=1000, clock=clock.now)
    ctx.mount.clock = clock
    ctx.mount.connect(sim=True)
    ctx.device.connect(transport_factory=ctx.make_sky_transport)
    ctx.device.set(roi=ROI, gain=30)
    ctx.mount.goto(*FIELD)
    clock.advance(5)
    p.cal_exposure.setValue(0.3)
    assert wait_for(p.cal_btn.isEnabled)
    p.cal_btn.click()
    assert wait_for(lambda: p.cal_progress.format().startswith("east"))
    p.cal_abort.click()
    assert wait_for(lambda: p.cal_progress.format() == "aborted")
    assert ctx.guider.calibration is None and ctx.device.owner is None and ctx.mount.owner is None
    assert wait_for(p.cal_btn.isEnabled)
    p.cal_btn.click()
    assert wait_for(lambda: p.cal_progress.format() == "done"), p.cal_info.text()
    assert p.cal_info.text().startswith("calibrated: RA")
    cal = ctx.guider.calibration
    assert abs(cal.implied_rotation() - 15.0) < 1.5                     # the simulated telescope's camera angle
    assert "camera at 1" in p.cal_values["made"].text() and '"/s' in p.cal_values["dec"].text()
