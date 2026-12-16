"""SER video reader (memory-mapped): the planetary-video format qhy178.io.SerWriter writes.

Layout (SER v3, as written by FireCapture, SharpCap and qhy178.io.SerWriter):

* a 178-byte little-endian header: FileID "LUCAM-RECORDER" (14 bytes), LuID, ColorID,
  LittleEndian, ImageWidth, ImageHeight, PixelDepthPerPlane, FrameCount (int32 each),
  Observer, Instrume, Telescope (40 bytes each), DateTime and DateTime_UTC (int64, 100 ns
  ticks since 0001-01-01; DateTime is local time);
* FrameCount frames of ImageWidth x ImageHeight samples, row 0 first: 8-bit, or 16-bit
  stored little-endian (whatever the LittleEndian field says: SerWriter, FireCapture and
  SharpCap write little-endian samples with LittleEndian = 0, and Siril, PIPP and AutoStakkert
  read them so; `byteorder` overrides this);
* optionally a trailer of FrameCount int64 timestamps (UTC ticks, one per frame).

Only mono (ColorID 0) files are read; Bayer files (ColorID 8..19) are read as their raw
mono mosaic (`bayer` names the pattern), RGB/BGR files are refused.

A file cut short (a crashed capture) may hold more frames than its header counts, because
SerWriter refreshes the count only every `sync_every` frames: the reader then takes the
whole frames the file holds (`recovered` is set) and has no timestamps.
"""
from __future__ import annotations

import datetime as _dt
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<14siiiiiii40s40s40sqq")
HEADER_SIZE = HEADER.size              # 178
FILE_ID = b"LUCAM-RECORDER"
_EPOCH_TICKS = 621355968000000000      # ticks from 0001-01-01 to 1970-01-01 (UTC)
_TICKS_2200 = _EPOCH_TICKS + int(230 * 365.25 * 86400 * 10_000_000)
_BAYER = {8: "RGGB", 9: "GRBG", 10: "GBRG", 11: "BGGR", 16: "CYYM", 17: "YCMY", 18: "YMCY", 19: "MYYC"}


class SerError(ValueError):
    """Not a SER file, or one this reader cannot read."""


def ticks_to_unix(ticks):
    """SER ticks (100 ns since 0001-01-01 UTC) -> Unix seconds (float or float array)."""
    return (np.asarray(ticks, dtype=np.int64) - _EPOCH_TICKS) / 1e7


def unix_to_ticks(t):
    return int(round(t * 1e7)) + _EPOCH_TICKS


@dataclass(frozen=True)
class SerHeader:
    width: int
    height: int
    bits: int
    frame_count: int               # as stored in the header
    color_id: int
    little_endian_flag: int
    observer: str
    instrument: str
    telescope: str
    date_local_ticks: int
    date_utc_ticks: int


def _text(b: bytes) -> str:
    return b.split(b"\0", 1)[0].decode("latin-1").strip()


def read_header(path) -> SerHeader:
    with open(path, "rb") as f:
        raw = f.read(HEADER_SIZE)
    if len(raw) < HEADER_SIZE:
        raise SerError(f"{Path(path).name}: too short for a SER header")
    fid, _luid, color, le, w, h, bits, n, obs, inst, tel, dt_local, dt_utc = HEADER.unpack(raw)
    if fid != FILE_ID:
        raise SerError(f"{Path(path).name}: not a SER file (id {fid!r})")
    return SerHeader(w, h, bits, n, color, le, _text(obs), _text(inst), _text(tel), dt_local, dt_utc)


class SerReader:
    """Random access to the frames of a SER file through a read-only memory map.

    `reader[i]` / `reader.frame(i)` return a view into the map (uint8 or native uint16; copy it
    before changing it); `frames(i0, i1)` a (n, h, w) view. Nothing is read until used, so a
    6 GB file costs no memory beyond the pages touched. `timestamps` is a float64 array of Unix
    times (UTC) or None when the file has no (valid) trailer.
    """

    def __init__(self, path, byteorder="little"):
        self.path = Path(path)
        self.header = hdr = read_header(self.path)
        if hdr.color_id in (100, 101):
            raise SerError(f"{self.path.name}: colour SER (ColorID {hdr.color_id}) is not supported, only mono")
        if hdr.color_id != 0 and hdr.color_id not in _BAYER:
            raise SerError(f"{self.path.name}: unknown ColorID {hdr.color_id}")
        if hdr.bits < 1 or hdr.bits > 16:
            raise SerError(f"{self.path.name}: {hdr.bits} bits per pixel")
        if hdr.width < 1 or hdr.height < 1:
            raise SerError(f"{self.path.name}: empty frames ({hdr.width}x{hdr.height})")
        self.bayer = _BAYER.get(hdr.color_id)
        self.width, self.height = hdr.width, hdr.height
        self.bits = 8 if hdr.bits <= 8 else 16
        self.depth = hdr.bits                       # significant bits as stored in the header
        bo = "<" if byteorder == "little" else ">"
        self.dtype = np.dtype("u1") if self.bits == 8 else np.dtype(f"{bo}u2")
        self.frame_bytes = self.width * self.height * self.dtype.itemsize
        size = self.path.stat().st_size
        whole = (size - HEADER_SIZE) // self.frame_bytes
        n = hdr.frame_count
        self.recovered = False
        if n < 0 or n > whole:
            raise SerError(f"{self.path.name}: the header counts {n} frames, the file holds {whole}")
        trailer_at = HEADER_SIZE + n * self.frame_bytes
        self.timestamps = None
        if n > 0 and size - trailer_at >= 8 * n:
            ticks = np.fromfile(self.path, dtype="<i8", count=n, offset=trailer_at)
            # pixel data of a file cut short is not mistaken for a trailer: real timestamps lie
            # after 1970 and before 2200 and never go backwards
            if len(ticks) == n and (ticks > _EPOCH_TICKS).all() and (ticks < _TICKS_2200).all() \
                    and (np.diff(ticks) >= 0).all():
                self.timestamps = ticks_to_unix(ticks)
        if self.timestamps is None and whole > n:
            n, self.recovered = whole, True        # cut short before close(): take all whole frames
        self.count = n
        self._mm = np.memmap(self.path, dtype=self.dtype, mode="r", offset=HEADER_SIZE,
                             shape=(n, self.height, self.width)) if n else np.zeros((0, self.height, self.width),
                                                                                  self.dtype)

    def __len__(self):
        return self.count

    @property
    def shape(self):
        return self.height, self.width

    def frame(self, i) -> np.ndarray:
        if not -self.count <= i < self.count:
            raise IndexError(f"frame {i} of {self.count}")
        return self._mm[i]

    __getitem__ = frame

    def frames(self, i0, i1) -> np.ndarray:
        return self._mm[i0:i1]

    def time(self, i):
        """Unix time of frame i, or None."""
        return None if self.timestamps is None else float(self.timestamps[i])

    @property
    def start_utc(self) -> _dt.datetime | None:
        """The header's DateTime_UTC (when the capture started), or None if unset."""
        t = self.header.date_utc_ticks
        if t <= _EPOCH_TICKS:
            return None
        return _dt.datetime.fromtimestamp(float(ticks_to_unix(t)), _dt.timezone.utc)

    def close(self):
        """Drop the map (it is unmapped once no frame view refers to it any more)."""
        self._mm = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
