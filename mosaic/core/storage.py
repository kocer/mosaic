"""Where frames go and what their FITS headers say.

Layout: <root>/<night>/<target>/<TYPE>/<name>.fits, where <night> is the local date on which the
observing night started (frames after midnight but before `night_rollover_hour` belong to the
previous date), so one night never splits across two folders.
"""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

from qhy178.io import fits_header, write_fits

FRAME_TYPES = ("LIGHT", "DARK", "FLAT", "BIAS", "DARKFLAT")
IMAGETYP = {"LIGHT": "Light Frame", "DARK": "Dark Frame", "FLAT": "Flat Field", "BIAS": "Bias Frame",
            "DARKFLAT": "Dark Flat"}
_UNSAFE = re.compile(r"[^A-Za-z0-9._+-]+")


def safe_name(text: str, fallback: str = "untitled") -> str:
    """Target names become folder/file names: keep them portable (Windows too)."""
    s = _UNSAFE.sub("_", text.strip()).strip("._")
    return s[:64] or fallback


def observing_night(when: _dt.datetime, rollover_hour: int = 12) -> _dt.date:
    """The local date the night started on."""
    local = when.astimezone() if when.tzinfo else when
    return (local - _dt.timedelta(hours=rollover_hour)).date()


def format_exposure(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:g}s"
    return f"{seconds * 1000:g}ms"


class Storage:
    def __init__(self, profile):
        self.profile = profile
        self._counters = {}

    def folder(self, target: str, frame_type: str, when: _dt.datetime | None = None) -> Path:
        when = when or _dt.datetime.now().astimezone()
        night = observing_night(when, self.profile.night_rollover_hour)
        sub = safe_name(target) if frame_type in ("LIGHT", "FLAT") else "calibration"
        return Path(self.profile.storage_root).expanduser() / night.isoformat() / sub / frame_type

    def next_path(self, target: str, frame_type: str, settings, exposure_s: float,
                  when: _dt.datetime | None = None) -> Path:
        """A new, unused file name (the sequence number continues across restarts)."""
        if frame_type not in FRAME_TYPES:
            raise ValueError(f"unknown frame type {frame_type}")
        when = when or _dt.datetime.now().astimezone()
        folder = self.folder(target, frame_type, when)
        fields = dict(target=safe_name(target), type=frame_type, exposure=format_exposure(exposure_s),
                      gain=int(settings.gain), offset=int(settings.offset), bits=settings.bits,
                      bin=settings.bin, date=when.strftime("%Y-%m-%d"), time=when.strftime("%H%M%S"))
        key = (str(folder), frame_type)
        seq = self._counters.get(key)
        if seq is None:
            seq = self._highest_seq(folder) + 1
        while True:
            name = self.profile.name_template.format(seq=seq, **fields)
            path = folder / f"{safe_name(name)}.fits"
            if not path.exists():
                self._counters[key] = seq + 1
                return path
            seq += 1

    @staticmethod
    def _highest_seq(folder: Path) -> int:
        best = 0
        if folder.is_dir():
            for p in folder.glob("*.fits"):
                m = re.search(r"_(\d+)\.fits$", p.name)
                if m:
                    best = max(best, int(m.group(1)))
        return best

    def header(self, frame, frame_type: str, target: str, extra: dict | None = None) -> dict:
        p = self.profile
        h = fits_header(frame)
        h["IMAGETYP"] = IMAGETYP[frame_type]
        h["FRAMETYP"] = frame_type
        if frame_type in ("LIGHT", "FLAT"):
            h["OBJECT"] = target
        if p.telescope:
            h["TELESCOP"] = p.telescope
        if p.focal_length_mm > 0:
            h["FOCALLEN"] = (float(p.focal_length_mm), "[mm]")
        if p.aperture_mm > 0:
            h["APTDIA"] = (float(p.aperture_mm), "[mm]")
        if p.observer:
            h["OBSERVER"] = p.observer
        if p.site_lat_deg is not None:
            h["SITELAT"] = (float(p.site_lat_deg), "[deg] north positive")
        if p.site_lon_deg is not None:
            h["SITELONG"] = (float(p.site_lon_deg), "[deg] east positive")
        if p.site_elev_m is not None:
            h["SITEELEV"] = (float(p.site_elev_m), "[m]")
        h["SWCREATE"] = "mosaic (qhy178 open driver)"
        h.update(extra or {})
        return h

    def save(self, frame, image, frame_type: str, target: str, extra: dict | None = None) -> Path:
        when = _dt.datetime.fromtimestamp(frame.timestamp).astimezone()
        path = self.next_path(target, frame_type, frame.settings, frame.exposure_us / 1e6, when)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        write_fits(tmp, image, self.header(frame, frame_type, target, extra))
        tmp.replace(path)     # never leave a half-written .fits behind
        return path
