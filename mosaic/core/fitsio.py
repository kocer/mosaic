"""Minimal FITS reader (primary HDU, 2-D images) so the app works without astropy."""
from __future__ import annotations

from pathlib import Path

import numpy as np

_DTYPES = {8: "u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}


def _parse_value(v: str):
    v = v.strip()
    if v.startswith("'"):
        out, i = [], 1
        while i < len(v):
            if v[i] == "'" and v[i + 1:i + 2] == "'":
                out.append("'")
                i += 2
            elif v[i] == "'":
                break
            else:
                out.append(v[i])
                i += 1
        return "".join(out).rstrip()
    v = v.split("/")[0].strip()
    if v in ("T", "F"):
        return v == "T"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v.replace("D", "E"))
        except ValueError:
            return v


def read_header(data: bytes):
    hdr, pos = {}, 0
    while True:
        if pos + 2880 > len(data):
            raise ValueError("truncated FITS header")
        block = data[pos:pos + 2880]
        pos += 2880
        for i in range(0, 2880, 80):
            card = block[i:i + 80].decode("latin-1")
            key = card[:8].strip()
            if key == "END":
                return hdr, pos
            if card[8:10] == "= ":
                hdr[key] = _parse_value(card[10:])


def read_fits(path):
    """Return (image, header). Integer data with BZERO 2^(n-1) comes back unsigned (e.g. uint16)."""
    data = Path(path).read_bytes()
    hdr, off = read_header(data)
    if hdr.get("SIMPLE") is not True:
        raise ValueError("not a FITS file")
    if hdr.get("NAXIS") != 2:
        raise ValueError(f"only 2-D images are supported (NAXIS={hdr.get('NAXIS')})")
    bitpix = hdr["BITPIX"]
    if bitpix not in _DTYPES:
        raise ValueError(f"unsupported BITPIX {bitpix}")
    w, h = hdr["NAXIS1"], hdr["NAXIS2"]
    n = w * h * abs(bitpix) // 8
    if off + n > len(data):
        raise ValueError("truncated FITS data")
    raw = np.frombuffer(data, _DTYPES[bitpix], w * h, off).reshape(h, w)
    bzero, bscale = hdr.get("BZERO", 0), hdr.get("BSCALE", 1)
    if bitpix > 8 and bscale == 1 and bzero == 1 << (bitpix - 1):
        u = f"u{bitpix // 8}"   # signed + BZERO 2^(n-1) -> unsigned, by flipping the top bit
        img = raw.astype(raw.dtype.newbyteorder("=")).view(u) ^ np.array(bzero, u)
    elif bzero or bscale != 1:
        img = raw.astype(np.float64) * bscale + bzero
    else:
        img = raw.astype(raw.dtype.newbyteorder("="))
    return img, hdr
