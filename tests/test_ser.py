"""SER reader: round trips with qhy178.io.SerWriter, timestamps, files cut short, bad input."""
import struct

import numpy as np
import pytest
from qhy178.io import SerWriter

from mosaic.core.ser import HEADER_SIZE, SerError, SerReader, ticks_to_unix, unix_to_ticks


def _write(path, frames, bits, t0=1.8e9, dt=0.01, **kw):
    with SerWriter(path, frames.shape[2], frames.shape[1], bits, **kw) as w:
        for i, f in enumerate(frames):
            w.write(f, t0 + i * dt)


@pytest.mark.parametrize("bits", [8, 16])
def test_round_trip(tmp_path, bits):
    rng = np.random.default_rng(bits)
    dtype = np.uint8 if bits == 8 else np.uint16
    frames = rng.integers(0, 255 if bits == 8 else 65535, (7, 13, 21)).astype(dtype)
    p = tmp_path / "v.ser"
    _write(p, frames, bits, observer="obs", telescope="scope")
    r = SerReader(p)
    assert (len(r), r.width, r.height, r.bits) == (7, 21, 13, bits)
    assert r.header.observer == "obs" and r.header.telescope == "scope" and r.header.instrument == "QHY5III178M"
    assert np.array_equal(np.asarray(r.frames(0, 7)), frames)
    assert np.array_equal(r[3], frames[3]) and np.array_equal(r[-1], frames[-1])
    assert r[0].dtype.itemsize * 8 == bits and not r.recovered
    np.testing.assert_allclose(r.timestamps, 1.8e9 + np.arange(7) * 0.01, atol=1e-6)    # 100 ns ticks
    assert abs(r.start_utc.timestamp() - 1.8e9) < 1e-5
    with pytest.raises(IndexError):
        r.frame(7)
    r.close()


def test_tick_conversion():
    assert ticks_to_unix(unix_to_ticks(1.0e9 + 0.25)) == pytest.approx(1.0e9 + 0.25, abs=1e-7)
    assert ticks_to_unix(621355968000000000) == 0.0          # 1970-01-01 in SER ticks


def test_file_cut_short_is_recovered(tmp_path):
    """A capture that crashed before close(): the header counts only the frames up to the last
    sync and there is no trailer; the reader takes every whole frame and has no timestamps."""
    p = tmp_path / "crash.ser"
    frames = np.arange(5 * 4 * 32, dtype=np.uint16).reshape(5, 4, 32)
    w = SerWriter(p, 32, 4, 16, sync_every=2)
    for i, f in enumerate(frames):
        w.write(f, 1.8e9 + i)
    w.f.flush()                    # never closed: header says 4 frames (last sync), file holds 5
    r = SerReader(p)
    assert r.header.frame_count == 4 and len(r) == 5 and r.recovered and r.timestamps is None
    assert np.array_equal(r[4], frames[4])
    w.f.close()


def test_without_trailer(tmp_path):
    p = tmp_path / "nots.ser"
    frames = np.ones((3, 8, 32), np.uint8)
    _write(p, frames, 8)
    size = HEADER_SIZE + frames.nbytes
    with open(p, "r+b") as f:
        f.truncate(size)
    r = SerReader(p)
    assert len(r) == 3 and r.timestamps is None and not r.recovered


def test_bad_files(tmp_path):
    p = tmp_path / "x.ser"
    p.write_bytes(b"not a ser" * 40)
    with pytest.raises(SerError, match="not a SER"):
        SerReader(p)
    p.write_bytes(b"LUCAM")
    with pytest.raises(SerError, match="too short"):
        SerReader(p)
    hdr = struct.pack("<14siiiiiii40s40s40sqq", b"LUCAM-RECORDER", 0, 100, 0, 8, 8, 8, 1, b"", b"", b"", 0, 0)
    p.write_bytes(hdr + bytes(192))
    with pytest.raises(SerError, match="colour"):
        SerReader(p)
    hdr = struct.pack("<14siiiiiii40s40s40sqq", b"LUCAM-RECORDER", 0, 0, 0, 8, 8, 8, 5, b"", b"", b"", 0, 0)
    p.write_bytes(hdr + bytes(64))
    with pytest.raises(SerError, match="counts 5 frames"):
        SerReader(p)
