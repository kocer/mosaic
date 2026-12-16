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
MAX_NAME = 64                   # characters of a folder or file name (without ".fits")
MAX_SEQ_TRIES = 100000          # next_path gives up after this many names in use


def safe_name(text: str, fallback: str = "untitled", max_len: int | None = MAX_NAME) -> str:
    """Target names become folder/file names: keep them portable (Windows too)."""
    s = _UNSAFE.sub("_", text.strip()).strip("._")
    if max_len is not None:
        s = s[:max_len]
    return s or fallback


def _shorten(text: str, by: int) -> str:
    """`text` made `by` characters shorter (at least 1 left) by cutting out its middle."""
    keep = max(1, len(text) - by)
    if keep < 8:
        return text[:keep].rstrip("._") or text[:1]
    end = min(8, keep // 3)
    return text[:keep - end - 1].rstrip("._") + "_" + text[-end:].lstrip("._")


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
        for seq in range(seq, seq + MAX_SEQ_TRIES):
            path = folder / f"{self.file_name(fields, seq)}.fits"
            if not path.exists():
                self._counters[key] = seq + 1
                return path
        raise OSError(f"no free file name in {folder} after {MAX_SEQ_TRIES} tries (template "
                      f"{self.profile.name_template!r})")

    def file_name(self, fields: dict, seq: int) -> str:
        """The template filled in, at most MAX_NAME characters, always ending in a part that
        differs per `seq`: a long target is shortened first (in the middle: its end often tells
        panels apart, "..._P12"); if the name is still too long, or the template has no {seq},
        "_<seq>" is put at the end (what `_highest_seq` reads back)."""
        template = self.profile.name_template
        name = safe_name(template.format(seq=seq, **fields), max_len=None)
        over = len(name) - MAX_NAME
        if over > 0 and len(fields["target"]) > 1:
            name = safe_name(template.format(seq=seq, **dict(fields, target=_shorten(fields["target"], over))),
                             max_len=None)
        tail = f"_{seq:04d}"
        # a template whose text does not change with seq (no {seq} in it, or one formatted away,
        # e.g. "{seq!s:.0}") would give every frame the same name
        varies = template.format(seq=seq, **fields) != template.format(seq=seq + 1, **fields)
        if not varies:
            name = safe_name(name, max_len=MAX_NAME - len(tail)).rstrip("._") + tail
        elif len(name) > MAX_NAME:
            name = name[:MAX_NAME - len(tail)].rstrip("._") + tail
        return name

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
