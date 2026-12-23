"""The index of the built-in plate solver (core/quadsolve.py): a star catalogue and
geometric-hash quads, both built here.

Catalogue
---------
Star POSITIONS come from the astrometry.net index files the app already uses (the 5203-5206
LITE series, Gaia-based, and the 4107-4119 Tycho-2 series), read from their star tables
(`kdtree_data_stars`: unit vectors quantised to 32-bit integers; `kdtree_range_stars`: the
quantisation). Nothing else of those files is used: not their quads, codes or k-d trees. The
files are only read (memory-mapped, read-only).

Those files carry no usable magnitudes (the LITE ones none at all), but each was made by
"uniformisation": the sky is cut into HEALPix cells and stars are taken in S sweeps, the
brightest remaining star of every cell per sweep. A `sweep` byte per star orders the file's
stars in that order, quantised to 0..255 (checked: uniform over 0..255; Spearman 0.83 with the
Tycho magnitude inside a 2 deg patch). So a star with byte b has about
    rho = (b + 0.5) / 256 * S / A_cell
brighter stars per square degree around it (A_cell: cut-cell area). We call rho the star's
"rank density" (stars / deg^2): a LOCAL brightness rank that is comparable between files of
different densities. Every star with rho < D, taken together, covers the sky uniformly with
about D stars per square degree, the locally brightest ones. A star found in several files
keeps its smallest rho. Two stars closer than 2" are merged into one with the smaller rho: a
Tycho star that Gaia has too keeps Gaia's position (epoch 2015.5 against Tycho's J2000, so
nearer today); any other pair is one no image of ours resolves.

Storage: stars sorted by sky tile (`SkyTiles`, ~2 deg) and, within a tile, by rho; positions
as float32 unit vectors (better than 0.02"; read straight from the memory map, nothing to
decode), rho as float16.

Quads
-----
Per scale band (quad diameter |AB| between d_lo and d_hi = d_lo * sqrt 2), from the stars with
rho < STARS_PER_CELL / d_lo^2:
* every pair (A, B) of those stars with d_lo <= |AB| < d_hi is a candidate; C and D are the two
  locally brightest other stars inside the circle with diameter AB (so AB is the widest pair);
* candidates are taken greedily, brightest first (score: the faintest of the four stars), at most
  QUADS_PER_CELL (3; 6 in the two smallest bands) per cell of size d_lo (cells by the midpoint
  of AB) and at most MAX_USES quads per star, so that quads cover the sky evenly and do not all
  hang on one bright star;
* the code of a quad (`quad_codes`) is computed in the tangent plane at its centre.
Quads are stored per band, sorted by the sky tile of their centre ("owner" tile): four star
numbers (uint32, into the catalogue) and the 4-number code (float16).
"""
from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

FORMAT_VERSION = 2
SKY_AREA_DEG2 = 4.0 * math.pi * (180.0 / math.pi) ** 2      # 41252.96
GAIA_LEVELS = ("5203", "5204", "5205", "5206")
TYCHO_LEVELS = tuple(str(i) for i in range(4107, 4120))
TILE_DEG = 2.0                     # catalogue and quad tiles
DEFAULT_MAX_DENSITY = 600.0        # catalogue stars per square degree (the 5204 level's density)
STARS_PER_CELL = 4.0               # quad stars per d_lo^2
QUADS_PER_CELL = 3                 # quads per d_lo^2 cell
# the smallest bands serve the smallest fields, where few of their quads fit inside the frame and
# no smaller band can stand in: they get more quads per cell
SMALL_BAND_QUADS_PER_CELL = {0: 6, 1: 6}
MAX_USES = 8                       # quads per star, per band
NEAR_DUPLICATE_ARCSEC = 2.0


@dataclass(frozen=True)
class Band:
    """Quads whose widest pair spans d_lo..d_hi arcmin."""
    index: int
    d_lo: float
    d_hi: float

    @property
    def quads_per_cell(self):
        return SMALL_BAND_QUADS_PER_CELL.get(self.index, QUADS_PER_CELL)

    @property
    def star_density(self):
        """Stars per square degree that quads of this band are made of."""
        return STARS_PER_CELL / (self.d_lo / 60.0) ** 2


BANDS = tuple(Band(i, 4.0 * math.sqrt(2) ** i, 4.0 * math.sqrt(2) ** (i + 1)) for i in range(11))
DEFAULT_BANDS = tuple(range(1, 11))          # 5.7' .. 181': fields of ~12' to ~5 deg


def default_quadindex_dir() -> Path:
    """$MOSAIC_QUADINDEX_DIR, else <data dir>/mosaic/quadindex (next to the astrometry folder)."""
    if os.environ.get("MOSAIC_QUADINDEX_DIR"):
        return Path(os.environ["MOSAIC_QUADINDEX_DIR"])
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or base
    return Path(base) / "mosaic" / "quadindex"


# --- spherical geometry ------------------------------------------------------------------------------
def radec_to_xyz(ra, dec):
    """J2000 (ra, dec) in degrees (scalars or arrays) -> unit vectors (..., 3)."""
    r, d = np.radians(ra), np.radians(dec)
    cd = np.cos(d)
    return np.stack([cd * np.cos(r), cd * np.sin(r), np.sin(d)], axis=-1)


def xyz_to_radec(xyz):
    """Unit vectors (..., 3) -> (ra 0..360, dec) in degrees."""
    xyz = np.asarray(xyz, np.float64)
    ra = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(xyz[..., 2] / np.linalg.norm(xyz, axis=-1), -1.0, 1.0)))
    return ra, dec


def chord(angle_deg):
    """Chord length on the unit sphere of an angle in degrees."""
    return 2.0 * np.sin(np.radians(angle_deg) / 2.0)


def chord_to_deg(c):
    return np.degrees(2.0 * np.arcsin(np.clip(np.asarray(c) / 2.0, 0.0, 1.0)))


def tangent_basis(centre):
    """East and north unit vectors at unit vector(s) `centre` (..., 3). At a pole, east is +y."""
    c = np.asarray(centre, np.float64)
    if c.ndim == 1:                                       # the common single-centre case, fast
        x, y, z = float(c[0]), float(c[1]), float(c[2])
        r = math.hypot(x, y)
        east = np.array([-y / r, x / r, 0.0]) if r > 1e-12 else np.array([0.0, 1.0, 0.0])
        return east, np.array([y * east[2] - z * east[1], z * east[0] - x * east[2], x * east[1] - y * east[0]])
    east = np.stack([-c[..., 1], c[..., 0], np.zeros_like(c[..., 0])], axis=-1)
    norm = np.linalg.norm(east, axis=-1, keepdims=True)
    east = np.where(norm > 1e-12, east / np.where(norm > 1e-12, norm, 1.0), np.array([0.0, 1.0, 0.0]))
    north = np.cross(c, east)
    return east, north


def gnomonic(xyz, centre):
    """Gnomonic projection of unit vectors `xyz` (..., 3) about `centre` (broadcastable (..., 3)):
    (xi east, eta north) in degrees. Points 90 deg or more away get NaN."""
    east, north = tangent_basis(centre)
    c = np.asarray(centre, np.float64)
    den = np.sum(xyz * c, axis=-1)
    den = np.where(den > 1e-9, den, np.nan)
    return (np.degrees(np.sum(xyz * east, axis=-1) / den), np.degrees(np.sum(xyz * north, axis=-1) / den))


def gnomonic_inverse(xi, eta, centre):
    """(xi, eta) degrees about unit vector `centre` -> unit vectors."""
    east, north = tangent_basis(centre)
    x, y = np.radians(xi), np.radians(eta)
    v = np.asarray(centre, np.float64) + x[..., None] * east + y[..., None] * north
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# --- quad codes --------------------------------------------------------------------------------------
def quad_codes(xy):
    """Codes of quads given as points (m, 4, 2) whose first two are the widest pair (A, B).

    In the frame where A = (0, 0) and B = (1, 1), C and D have coordinates (cx, cy), (dx, dy):
    the code (cx, cy, dx, dy) does not change under translation, rotation and scale. Two
    symmetries are removed: swapping A and B maps the code to 1 - code, so A and B are ordered
    such that cx + dx <= 1; swapping C and D swaps them, so cx <= dx. A mirror image is NOT
    removed (its code is a different one: callers try the mirrored points as well).
    Returns (codes (m, 4), order (m, 4)): order[i] lists the input points in code order A, B, C, D.
    """
    z = xy[..., 0] + 1j * xy[..., 1]
    ab = z[:, 1] - z[:, 0]
    ab = np.where(ab == 0, 1e-300, ab)
    w = (z - z[:, :1]) / ab[:, None] * (1 + 1j)
    order = np.tile(np.arange(4), (len(z), 1))
    swap_ab = (w[:, 2].real + w[:, 3].real) > 1.0
    w = np.where(swap_ab[:, None], (1 + 1j) - w, w)
    order[swap_ab, 0], order[swap_ab, 1] = 1, 0
    swap_cd = w[:, 2].real > w[:, 3].real
    w2, w3 = np.where(swap_cd, w[:, 3], w[:, 2]), np.where(swap_cd, w[:, 2], w[:, 3])
    order[swap_cd, 2], order[swap_cd, 3] = 3, 2
    codes = np.stack([w2.real, w2.imag, w3.real, w3.imag], axis=1)
    return codes, order


# --- sky tiles ---------------------------------------------------------------------------------------
class SkyTiles:
    """Bands of declination `size` deg high, each cut into RA cells at most `size` deg wide (at
    the band's edge nearest the equator; one cell around a pole). Tiles are numbered band by
    band from the south pole."""

    def __init__(self, size_deg=TILE_DEG):
        self.n_bands = max(1, int(math.ceil(180.0 / size_deg)))
        self.height = 180.0 / self.n_bands
        lo = -90.0 + self.height * np.arange(self.n_bands)
        hi = lo + self.height
        widest = np.where((lo < 0) & (hi > 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
        self.n_ra = np.maximum(1, np.ceil(360.0 * np.cos(np.radians(widest)) / size_deg)).astype(np.int64)
        self.offset = np.concatenate([[0], np.cumsum(self.n_ra)])
        self.count = int(self.offset[-1])

    def band_of(self, dec):
        return np.clip(np.floor((np.asarray(dec) + 90.0) / self.height).astype(np.int64), 0, self.n_bands - 1)

    def tile_of(self, ra, dec):
        """Tile numbers of (ra, dec) (scalars or arrays, degrees)."""
        b = self.band_of(dec)
        n = self.n_ra[b]
        k = np.minimum(np.floor((np.asarray(ra) % 360.0) / (360.0 / n)).astype(np.int64), n - 1)
        return self.offset[b] + k

    def tile_of_xyz(self, xyz):
        return self.tile_of(*xyz_to_radec(xyz))

    def bounds(self, tile):
        """(ra0, ra1, dec0, dec1) of a tile."""
        b = int(np.searchsorted(self.offset, tile, side="right") - 1)
        k = tile - self.offset[b]
        w = 360.0 / self.n_ra[b]
        d0 = -90.0 + b * self.height
        return k * w, (k + 1) * w, d0, d0 + self.height

    def cone(self, tile):
        """(centre unit vector, radius deg) of a cone containing the tile."""
        ra0, ra1, d0, d1 = self.bounds(tile)
        ras = np.linspace(ra0, ra1, 9)
        decs = np.linspace(d0, d1, 9)
        edge = np.concatenate([radec_to_xyz(ras, np.full(9, d0)), radec_to_xyz(ras, np.full(9, d1)),
                               radec_to_xyz(np.full(9, ra0), decs), radec_to_xyz(np.full(9, ra1), decs)])
        if d1 >= 90.0 - 1e-9 and ra1 - ra0 >= 360.0 - 1e-9:
            c = np.array([0.0, 0.0, 1.0])
        elif d0 <= -90.0 + 1e-9 and ra1 - ra0 >= 360.0 - 1e-9:
            c = np.array([0.0, 0.0, -1.0])
        else:
            c = edge.mean(axis=0)
            c /= np.linalg.norm(c)
        radius = float(np.degrees(np.arccos(np.clip(edge @ c, -1, 1))).max())
        return c, radius

    def near(self, ra, dec, radius):
        """Tiles that may hold points within `radius` deg of (ra, dec)."""
        b0 = int(self.band_of(dec - radius))
        b1 = int(self.band_of(dec + radius))
        over_pole = dec + radius >= 90.0 or dec - radius <= -90.0
        half = 180.0 if over_pole else math.degrees(math.asin(min(1.0, math.sin(math.radians(radius))
                                                                     / math.cos(math.radians(dec)))))
        out = []
        for b in range(b0, b1 + 1):
            n = int(self.n_ra[b])
            if half >= 180.0 or n == 1:
                out.extend(range(self.offset[b], self.offset[b] + n))
                continue
            w = 360.0 / n
            k0, k1 = int(math.floor((ra - half) / w)), int(math.floor((ra + half) / w))
            ks = sorted({k % n for k in range(k0, k1 + 1)})
            out.extend(int(self.offset[b]) + k for k in ks)
        return np.array(out, np.int64)

    def near_xyz(self, centre, radius):
        ra, dec = xyz_to_radec(centre)
        return self.near(float(ra), float(dec), radius)


# --- reading the astrometry.net star tables ----------------------------------------------------------
def index_files(astrometry_dir):
    """{level: [paths]} of the astrometry.net index files used as the star source."""
    d = Path(astrometry_dir)
    out = {}
    for lvl in GAIA_LEVELS:
        out[lvl] = sorted(d.glob(f"index-{lvl}-*.fits"))
    for lvl in TYCHO_LEVELS:
        out[lvl] = sorted(d.glob(f"index-{lvl}.fits"))
    return {k: v for k, v in out.items() if v}


def _tables(hdul):
    return {hdu.header.get("TTYPE1", "").strip(): hdu for hdu in hdul[1:]}


def _column(path, hdu, dtype, shape):
    """A table column as a read-only memory map (the raw bytes of a one-column binary table)."""
    return np.memmap(path, dtype=dtype, mode="r", offset=hdu.fileinfo()["datLoc"], shape=shape)


def read_index_stars(path, stride=1):
    """Stars of an astrometry.net index file: (xyz float64 (n, 3), rho float32 (n,)), every
    `stride`-th star. rho is the rank density described in the module docstring."""
    from astropy.io import fits
    with fits.open(path, memmap=True, mode="readonly") as h:
        endian = "<" if str(h[0].header.get("ENDIAN", "04:03:02:01")).startswith("04") else ">"
        t = _tables(h)
        hdr = t["kdtree_header_stars"].header
        n = int(t["kdtree_data_stars"].header["NAXIS2"])
        rng = np.array(_column(path, t["kdtree_range_stars"], endian + "f8", (7,)))
        data = _column(path, t["kdtree_data_stars"], endian + "u4", (n, 3))[::stride]
        sweep = np.array(_column(path, t["sweep"], "u1", (n,))[::stride]) if "sweep" in t else None
        nside, n_sweeps = int(hdr["CUTNSIDE"]), int(hdr.get("CUTNSWEP", 10))
    xyz = rng[:3] + np.asarray(data, np.float64) / rng[6]
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    density = n_sweeps * 12 * nside ** 2 / SKY_AREA_DEG2
    if sweep is None:                                     # not seen in practice: file order
        frac = (np.arange(len(xyz)) * stride + 0.5) / n
    else:
        frac = (sweep.astype(np.float64) + 0.5) / 256.0
    return xyz, (frac * density).astype(np.float32)


def file_footprint(path):
    """(centre unit vector, radius deg) of a cone holding the stars of an index file, from a
    sample of them plus a margin."""
    xyz, _ = read_index_stars(path, stride=max(1, 997))
    if len(xyz) == 0:
        return np.array([0.0, 0.0, 1.0]), 0.0
    c = xyz.mean(axis=0)
    if np.linalg.norm(c) < 0.3:                            # all-sky file
        return np.array([0.0, 0.0, 1.0]), 180.0
    c /= np.linalg.norm(c)
    return c, float(np.degrees(np.arccos(np.clip(xyz @ c, -1, 1))).max()) + 3.0


# --- regions -----------------------------------------------------------------------------------------
def region_mask(xyz, regions):
    """Points inside any of the cones `regions` [(ra, dec, radius deg)]; all if regions is None."""
    if not regions:
        return np.ones(len(xyz), bool)
    m = np.zeros(len(xyz), bool)
    for ra, dec, r in regions:
        m |= xyz @ radec_to_xyz(ra, dec) >= math.cos(math.radians(min(r, 180.0)))
    return m


def cone_intersects_regions(centre, radius, regions):
    if not regions:
        return True
    for ra, dec, r in regions:
        sep = math.degrees(math.acos(float(np.clip(centre @ radec_to_xyz(ra, dec), -1, 1))))
        if sep <= radius + r:
            return True
    return False


# --- building the catalogue --------------------------------------------------------------------------
def _gather_level_group(paths, max_density, regions):
    """Stars of a group of files (the same sky in several levels): xyz float32, rho float32,
    exact duplicates (the same catalogue star in several files) merged with their smallest rho."""
    parts_xyz, parts_rho = [], []
    for p in paths:
        c, r = file_footprint(p)
        if not cone_intersects_regions(c, r, regions):
            continue
        xyz, rho = read_index_stars(p)
        keep = (rho < max_density) & region_mask(xyz, regions)
        parts_xyz.append(xyz[keep].astype(np.float32))
        parts_rho.append(rho[keep])
    if not parts_xyz:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    xyz, rho = np.concatenate(parts_xyz), np.concatenate(parts_rho)
    order = np.argsort(rho, kind="stable")
    xyz, rho = xyz[order], rho[order]
    _, first = np.unique(xyz.view(np.dtype((np.void, 12))), return_index=True)
    first.sort()
    return xyz[first], rho[first]


def _merge_near_duplicates(xyz, rho, tile, tycho, radius_arcsec=NEAR_DUPLICATE_ARCSEC, chunk=2_000_000):
    """Merge stars closer than radius_arcsec: (mask of stars to keep, rho with the merged values).
    Of a Gaia/Tycho pair the Gaia star stays (its epoch, 2015.5, is nearer today than Tycho's
    J2000 positions), otherwise the one with the smaller rho; the survivor keeps the smaller rho
    of the two. Works on chunks of whole tiles (input sorted by tile), so a pair split by a chunk
    boundary is kept (rare and harmless)."""
    keep = np.ones(len(xyz), bool)
    rho = rho.copy()
    r = float(chord(radius_arcsec / 3600.0))
    start = 0
    while start < len(xyz):
        stop = min(len(xyz), start + chunk)
        if stop < len(xyz):
            boundary = int(np.searchsorted(tile, tile[stop], side="left"))
            stop = boundary if boundary > start else stop
        pairs = cKDTree(xyz[start:stop].astype(np.float64)).query_pairs(r, output_type="ndarray")
        if len(pairs):
            i, j = pairs[:, 0] + start, pairs[:, 1] + start
            drop_i = np.where(tycho[i] != tycho[j], tycho[i], rho[i] > rho[j])
            gone, stays = np.where(drop_i, i, j), np.where(drop_i, j, i)
            np.minimum.at(rho, stays, rho[gone])
            keep[gone] = False
        start = stop
    return keep, rho


def build_catalogue(astrometry_dir, max_density=DEFAULT_MAX_DENSITY, regions=None, tiles=None, log=print):
    """Read the star tables and return the catalogue arrays: (xyz float32 (n, 3), rho float16,
    tile_start int64 (n_tiles + 1)), stars sorted by tile and rho."""
    tiles = tiles or SkyTiles()
    files = index_files(astrometry_dir)
    if not files:
        raise FileNotFoundError(f"no astrometry.net index files (5203-5206, 4107-4119) in {astrometry_dir}")
    xyz_parts, rho_parts = [], []
    gaia_groups = {}
    for lvl in GAIA_LEVELS:
        for p in files.get(lvl, []):
            gaia_groups.setdefault(p.stem.split("-")[-1], []).append(p)
    for hp, paths in sorted(gaia_groups.items()):
        xyz, rho = _gather_level_group(paths, max_density, regions)
        xyz_parts.append(xyz)
        rho_parts.append(rho)
    n_gaia = sum(len(x) for x in xyz_parts)
    log(f"Gaia (5203-5206): {n_gaia} stars")
    tycho = [p for lvl in TYCHO_LEVELS for p in files.get(lvl, [])]
    if tycho:
        xyz, rho = _gather_level_group(tycho, max_density, regions)
        log(f"Tycho-2 (4107-4119): {len(xyz)} stars")
        xyz_parts.append(xyz)
        rho_parts.append(rho)
    xyz, rho = np.concatenate(xyz_parts), np.concatenate(rho_parts)
    xyz_parts = rho_parts = None
    is_tycho = np.arange(len(xyz)) >= n_gaia
    xyz, rho, tile, is_tycho = _sort_by_tile(xyz, rho, tiles, is_tycho)
    keep, rho = _merge_near_duplicates(xyz, rho, tile, is_tycho)
    log(f"near duplicates (< {NEAR_DUPLICATE_ARCSEC:g}\") merged: {int((~keep).sum())}")
    xyz, rho, tile, _ = _sort_by_tile(xyz[keep], rho[keep], tiles)       # merged rho may reorder a tile
    return _pack(xyz, rho, tile, tiles)


def _sort_by_tile(xyz, rho, tiles: SkyTiles, extra=None, chunk=2_000_000):
    """(xyz float32, rho, tile, extra) sorted by tile and rho (`extra`: an optional per-star
    array carried along). Tiles are computed in chunks so that the float64 temporaries stay small
    (the whole sky has ~30 M stars)."""
    tile = np.empty(len(xyz), np.int32)
    for a in range(0, len(xyz), chunk):
        tile[a:a + chunk] = tiles.tile_of_xyz(np.asarray(xyz[a:a + chunk], np.float64))
    order = np.lexsort((rho, tile))
    return (np.asarray(xyz, np.float32)[order], np.asarray(rho, np.float32)[order], tile[order],
            None if extra is None else extra[order])


def _pack(xyz, rho, tile, tiles: SkyTiles):
    """The stored catalogue arrays: (xyz float32, rho float16, tile_start int64 (n_tiles + 1))."""
    tile_start = np.searchsorted(tile, np.arange(tiles.count + 1)).astype(np.int64)
    return np.ascontiguousarray(xyz, np.float32), rho.astype(np.float16), tile_start


def encode_catalogue(ra, dec, rho, tiles: SkyTiles):
    """Catalogue arrays (xyz float32, rho float16, tile_start) of stars given in degrees, sorted
    by tile and rho."""
    xyz = radec_to_xyz(np.asarray(ra, np.float64), np.asarray(dec, np.float64)).astype(np.float32)
    xyz, rho, tile, _ = _sort_by_tile(xyz, np.asarray(rho, np.float32), tiles)
    return _pack(xyz, rho, tile, tiles)


# --- the catalogue at run time -----------------------------------------------------------------------
class Catalogue:
    """The catalogue of an index directory, memory-mapped: unit vectors, rho, tile offsets."""

    def __init__(self, directory, tiles: SkyTiles):
        d = Path(directory)
        self.xyz_all = np.load(d / "stars_xyz.npy", mmap_mode="r")
        self.rho = np.load(d / "stars_rho.npy", mmap_mode="r")
        self.tile_start = np.load(d / "stars_tile.npy")
        self.tiles = tiles

    def __len__(self):
        return len(self.xyz_all)

    def xyz(self, idx):
        """Unit vectors (float64) of stars by number."""
        v = np.asarray(self.xyz_all[np.asarray(idx)], np.float64)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def radec(self, idx):
        return xyz_to_radec(self.xyz(idx))

    def tile(self, t):
        """(global numbers, xyz (n, 3), rho) of the stars of tile t, brightest (smallest rho) first."""
        a, b = int(self.tile_start[t]), int(self.tile_start[t + 1])
        return np.arange(a, b), np.asarray(self.xyz_all[a:b], np.float64), np.asarray(self.rho[a:b], np.float32)

    def cone(self, centre, radius_deg, max_rho=None):
        """(global numbers, xyz, rho) of the stars within radius_deg of unit vector `centre`,
        with rho < max_rho if given; sorted by rho."""
        parts = []
        cos_r = math.cos(math.radians(radius_deg))
        for t in self.tiles.near_xyz(centre, radius_deg):
            idx, xyz, rho = self.tile(int(t))
            if max_rho is not None:
                n = int(np.searchsorted(rho, max_rho))
                idx, xyz, rho = idx[:n], xyz[:n], rho[:n]
            m = xyz @ centre >= cos_r
            if m.any():
                parts.append((idx[m], xyz[m], rho[m]))
        if not parts:
            return np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0, np.float32)
        idx, xyz, rho = (np.concatenate([p[i] for p in parts]) for i in range(3))
        o = np.argsort(rho, kind="stable")
        return idx[o], xyz[o], rho[o]


# --- building quads ----------------------------------------------------------------------------------
_WORKER = {}


def _worker_init(directory, tile_deg):
    tiles = SkyTiles(tile_deg)
    _WORKER["cat"] = Catalogue(directory, tiles)
    _WORKER["tiles"] = tiles


def _quad_candidates(xyz, band, owner, tiles, k_near=12):
    """Candidate quads among stars `xyz` (sorted brightest first) whose AB midpoint lies in tile
    `owner`: (local star numbers (m, 4) as A, B, C, D, midpoints (m, 3))."""
    if len(xyz) < 4:
        return np.zeros((0, 4), np.int64), np.zeros((0, 3))
    tree = cKDTree(xyz)
    pairs = tree.query_pairs(float(chord(band.d_hi / 60.0)), output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros((0, 4), np.int64), np.zeros((0, 3))
    a, b = pairs[:, 0], pairs[:, 1]
    sep = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    ok = sep >= chord(band.d_lo / 60.0)
    a, b, sep = a[ok], b[ok], sep[ok]
    mid = xyz[a] + xyz[b]
    mid /= np.linalg.norm(mid, axis=1, keepdims=True)
    mine = tiles.tile_of_xyz(mid) == owner
    a, b, sep, mid = a[mine], b[mine], sep[mine], mid[mine]
    if len(a) == 0:
        return np.zeros((0, 4), np.int64), np.zeros((0, 3))
    half = chord_to_deg(sep) / 2.0
    k = min(k_near, len(xyz))
    dist, near = tree.query(mid, k=k, distance_upper_bound=float(chord(band.d_hi / 120.0)) * 1.001)
    inside = (dist < chord(half)[:, None] * (1 - 1e-6)) & (near != a[:, None]) & (near != b[:, None])
    near = np.where(inside, near, len(xyz) + 1)
    near.sort(axis=1)                       # local numbers are in brightness order
    ok = near[:, 1] < len(xyz)
    quads = np.stack([a, b, near[:, 0], near[:, 1]], axis=1)[ok]
    return quads, mid[ok]


def _select_quads(quads, mid, band, n_stars, max_uses=None):
    """Greedy choice, brightest candidates first, of at most band.quads_per_cell quads per d_lo
    cell and max_uses (default MAX_USES) quads per star. Returns the indices of the chosen
    candidates."""
    per_cell = band.quads_per_cell
    max_uses = MAX_USES if max_uses is None else max_uses
    if len(quads) == 0:
        return np.zeros(0, np.int64)
    score = quads.max(axis=1) * 8 + np.sort(quads, axis=1)[:, 2]
    cells = SkyTiles(band.d_lo / 60.0).tile_of_xyz(mid)
    order = np.argsort(score, kind="stable")
    uses = np.zeros(n_stars, np.int32)
    per = {}
    chosen = []
    for i in order.tolist():
        c = int(cells[i])
        if per.get(c, 0) >= per_cell:
            continue
        q = quads[i]
        if (uses[q] >= max_uses).any():
            continue
        uses[q] += 1
        per[c] = per.get(c, 0) + 1
        chosen.append(i)
    return np.array(chosen, np.int64)


def build_tile_quads(cat: Catalogue, tiles: SkyTiles, band: Band, owner: int):
    """Quads of one band owned by one tile: (global star numbers (m, 4) uint32 in code order,
    codes (m, 4) float16)."""
    centre, radius = tiles.cone(owner)
    idx, xyz, rho = cat.cone(centre, radius + band.d_hi / 60.0, max_rho=band.star_density)
    quads, mid = _quad_candidates(xyz, band, owner, tiles)
    pick = _select_quads(quads, mid, band, len(xyz))
    quads, mid = quads[pick], mid[pick]
    if len(quads) == 0:
        return np.zeros((0, 4), np.uint32), np.zeros((0, 4), np.float16)
    xi, eta = gnomonic(xyz[quads], mid[:, None, :])
    codes, order = quad_codes(np.stack([xi, eta], axis=-1))
    quads = np.take_along_axis(quads, order, axis=1)
    return idx[quads].astype(np.uint32), codes.astype(np.float16)


def _build_tile_job(args):
    band_index, owners = args
    band = BANDS[band_index]
    out = []
    for t in owners:
        q, c = build_tile_quads(_WORKER["cat"], _WORKER["tiles"], band, int(t))
        out.append((int(t), q, c))
    return out


def owner_tiles(tiles: SkyTiles, regions):
    """Tiles whose quads are built: all, or those meeting a region."""
    out = []
    for t in range(tiles.count):
        c, r = tiles.cone(t)
        if cone_intersects_regions(c, r, regions):
            out.append(t)
    return out


def build_band(directory, band: Band, owners, tiles: SkyTiles, workers=1, log=print):
    """Quads of a band for tiles `owners` (sorted): (quads uint32 (n, 4), codes float16 (n, 4),
    tile_start int64 (n_tiles + 1))."""
    jobs = [owners[i:i + 64] for i in range(0, len(owners), 64)]
    results = []
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        ctx = mp.get_context("fork" if os.name == "posix" else "spawn")
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_worker_init,
                                 initargs=(str(directory), tiles.height)) as pool:
            for part in pool.map(_build_tile_job, [(band.index, j) for j in jobs]):
                results.extend(part)
    else:
        _worker_init(str(directory), tiles.height)
        for j in jobs:
            results.extend(_build_tile_job((band.index, j)))
    counts = np.zeros(tiles.count, np.int64)
    for t, q, _ in results:
        counts[t] = len(q)
    quads = np.concatenate([q for _, q, _ in results]) if results else np.zeros((0, 4), np.uint32)
    codes = np.concatenate([c for _, _, c in results]) if results else np.zeros((0, 4), np.float16)
    tile_start = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return quads, codes, tile_start


@dataclass
class BuildReport:
    directory: str
    stars: int
    quads: dict
    bytes: int
    seconds: float
    regions: list | None


def _prepare(out_dir, astrometry_dir=None):
    out = Path(out_dir)
    if astrometry_dir is not None:
        src = Path(astrometry_dir).resolve()
        if out.resolve() == src or src in out.resolve().parents:
            raise ValueError("the index must not be written into the astrometry.net folder")
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").unlink(missing_ok=True)          # an interrupted build leaves no usable index
    for old in out.glob("*.npy"):
        old.unlink()
    return out


def _write_catalogue(out, arrays):
    for name, a in zip(("stars_xyz", "stars_rho", "stars_tile"), arrays):
        np.save(out / f"{name}.npy", a)


def _build_quads(out, tiles, bands, regions, workers, log):
    owners = owner_tiles(tiles, regions)
    counts = {}
    for bi in bands:
        band = BANDS[bi]
        tb = time.monotonic()
        quads, codes, qstart = build_band(out, band, owners, tiles, workers, log)
        np.save(out / f"quads_{bi}.npy", quads)
        np.save(out / f"codes_{bi}.npy", codes)
        np.save(out / f"quads_tile_{bi}.npy", qstart)
        counts[bi] = len(quads)
        log(f"band {bi} ({band.d_lo:.1f}'-{band.d_hi:.1f}'): {len(quads)} quads ({time.monotonic() - tb:.0f} s)")
    return counts


def _finish(out, tiles, bands, regions, counts, n_stars, max_density, sources, t0):
    """Write meta.json (last: its presence marks a complete index) and return the report."""
    size = sum(f.stat().st_size for f in out.glob("*.npy"))
    report = BuildReport(str(out), int(n_stars), counts, int(size), time.monotonic() - t0,
                         [list(r) for r in regions] if regions else None)
    meta = {"format": FORMAT_VERSION, "tile_deg": tiles.height, "max_density": max_density,
            "stars_per_cell": STARS_PER_CELL, "quads_per_cell": {str(b): BANDS[b].quads_per_cell for b in bands}, "max_uses": MAX_USES,
            "bands": {str(b): asdict(BANDS[b]) for b in bands}, "regions": report.regions,
            "sources": sources, "stars": report.stars, "quads": {str(k): v for k, v in counts.items()},
            "bytes": report.bytes, "build_seconds": round(report.seconds, 1),
            "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return report


def _workers(workers):
    return workers or max(1, min(16, (os.cpu_count() or 2) // 2))


def build_index(out_dir, astrometry_dir, bands=DEFAULT_BANDS, regions=None, max_density=DEFAULT_MAX_DENSITY,
                workers=None, log=print) -> BuildReport:
    """Build (or rebuild) an index in out_dir from the star tables of the astrometry.net index
    files in astrometry_dir (only read). regions: None for the whole sky, or cones
    [(ra, dec, radius deg)] (catalogue stars inside them, quads whose tiles meet them)."""
    t0 = time.monotonic()
    out = _prepare(out_dir, astrometry_dir)
    tiles = SkyTiles()
    arrays = build_catalogue(Path(astrometry_dir).resolve(), max_density, regions, tiles, log)
    _write_catalogue(out, arrays)
    log(f"catalogue: {len(arrays[0])} stars ({time.monotonic() - t0:.0f} s)")
    counts = _build_quads(out, tiles, bands, regions, _workers(workers), log)
    sources = sorted(p.name for ps in index_files(astrometry_dir).values() for p in ps)
    return _finish(out, tiles, bands, regions, counts, len(arrays[0]), max_density, sources, t0)


def build_index_from_stars(out_dir, ra, dec, rho, bands=DEFAULT_BANDS, regions=None, workers=1,
                           log=lambda *_: None) -> BuildReport:
    """An index of given stars (degrees; rho: rank density, smaller = brighter), e.g. a
    simulated sky for tests that must not depend on the astrometry.net files."""
    t0 = time.monotonic()
    out = _prepare(out_dir)
    tiles = SkyTiles()
    arrays = encode_catalogue(ra, dec, rho, tiles)
    _write_catalogue(out, arrays)
    counts = _build_quads(out, tiles, bands, regions, _workers(workers), log)
    return _finish(out, tiles, bands, regions, counts, len(arrays[0]), float(np.max(rho, initial=0)), [], t0)


class QuadIndex:
    """An index directory opened for solving: the catalogue and, per band, memory-mapped quads."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.meta = json.loads((self.directory / "meta.json").read_text())
        if self.meta.get("format") != FORMAT_VERSION:
            raise ValueError(f"index format {self.meta.get('format')} (expected {FORMAT_VERSION}): rebuild it")
        self.tiles = SkyTiles(self.meta["tile_deg"])
        self.catalogue = Catalogue(self.directory, self.tiles)
        self.bands = [BANDS[int(b)] for b in sorted(self.meta["bands"], key=int)]
        self.regions = self.meta.get("regions")
        self._quads = {}

    @staticmethod
    def exists(directory):
        return (Path(directory) / "meta.json").is_file()

    def quads(self, band: Band):
        """(star numbers (n, 4), codes float16 (n, 4), tile_start) of a band (memory-mapped)."""
        hit = self._quads.get(band.index)
        if hit is None:
            d = self.directory
            hit = (np.load(d / f"quads_{band.index}.npy", mmap_mode="r"),
                   np.load(d / f"codes_{band.index}.npy", mmap_mode="r"),
                   np.load(d / f"quads_tile_{band.index}.npy"))
            self._quads[band.index] = hit
        return hit
