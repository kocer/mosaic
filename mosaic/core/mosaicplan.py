"""Mosaic planning: a grid of overlapping panels around a J2000 centre, and how to shoot it.

Geometry. Panel centres are laid out on the gnomonic (TAN) tangent plane of the mosaic centre,
never by adding RA/Dec offsets (which shrinks or stretches the grid away from the equator and
breaks near the poles). The grid has its own position angle (`grid_pa_deg`: the mosaic rotation
if one is set, else the camera rotation): rows run along it ("up" = the image +y axis, as in
core/solver.py), columns perpendicular to it. Row 1 is the top row (towards the grid's up), column
1 the left one (east at grid PA 0, as on a sky chart with north up and RA increasing to the left).
Neighbouring centres are (1 - overlap) panel widths/heights apart on the tangent plane.

Field rotation away from the centre. "Up" on the tangent plane is not north at another panel:
the local position angle of the grid's up direction changes from panel to panel (by about
dRA * sin(Dec), so a lot near the pole). `Panel.pa_deg` is that local angle, the camera rotation
that would tile the grid exactly. An equatorial mount keeps the camera at one position angle
everywhere, so off-centre panels are then turned by `pa_deg - grid_pa_deg` against the plan;
`MosaicPlan.warnings()` reports how much overlap that costs at the worst corner.

Panel ids are "P<row><col>", 1-based ("P12" = top row, second column); with more than 9 rows or
columns both numbers are zero-padded to the same width ("P0312").
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from . import astro

IMG_W, IMG_H = 3056, 2048          # qhy178.protocol: the sensor's effective image
CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
STARTS = ("meridian",) + CORNERS
PANEL_STATES = ("planned", "done", "failed", "skipped")


# --- tangent plane ---------------------------------------------------------------------------------
def tan_project(ra0, dec0, ra, dec):
    """Gnomonic projection around (ra0, dec0): J2000 (ra, dec) -> standard coordinates (xi east,
    eta north) in degrees. Points 90 deg or more away have no projection (ValueError)."""
    d0, d = math.radians(dec0), math.radians(dec)
    dr = math.radians(ra - ra0)
    cosc = math.sin(d0) * math.sin(d) + math.cos(d0) * math.cos(d) * math.cos(dr)
    if cosc <= 1e-9:
        raise ValueError("point on the far hemisphere of the tangent point")
    xi = math.cos(d) * math.sin(dr) / cosc
    eta = (math.cos(d0) * math.sin(d) - math.sin(d0) * math.cos(d) * math.cos(dr)) / cosc
    return math.degrees(xi), math.degrees(eta)


def tan_deproject(ra0, dec0, xi, eta):
    """Inverse of tan_project: standard coordinates (deg) -> J2000 (ra, dec)."""
    d0 = math.radians(dec0)
    x, y = math.radians(xi), math.radians(eta)
    den = math.cos(d0) - y * math.sin(d0)
    ra = ra0 + math.degrees(math.atan2(x, den))
    dec = math.degrees(math.atan2(math.sin(d0) + y * math.cos(d0), math.hypot(x, den)))
    return ra % 360.0, dec


def tan_project_many(ra0, dec0, ra, dec):
    """tan_project for numpy arrays: (xi, eta, ok); ok is False on the far hemisphere."""
    import numpy as np
    d0 = math.radians(dec0)
    d, dr = np.radians(dec), np.radians(np.asarray(ra) - ra0)
    cosc = math.sin(d0) * np.sin(d) + math.cos(d0) * np.cos(d) * np.cos(dr)
    ok = cosc > 1e-6
    cosc = np.where(ok, cosc, 1.0)
    xi = np.degrees(np.cos(d) * np.sin(dr) / cosc)
    eta = np.degrees((math.cos(d0) * np.sin(d) - math.sin(d0) * np.cos(d) * np.cos(dr)) / cosc)
    return xi, eta, ok


def tan_deproject_many(ra0, dec0, xi, eta):
    """tan_deproject for numpy arrays."""
    import numpy as np
    d0 = math.radians(dec0)
    x, y = np.radians(xi), np.radians(eta)
    den = math.cos(d0) - y * math.sin(d0)
    ra = (ra0 + np.degrees(np.arctan2(x, den))) % 360.0
    dec = np.degrees(np.arctan2(math.sin(d0) + y * math.cos(d0), np.hypot(x, den)))
    return ra, dec


def position_angle(ra1, dec1, ra2, dec2):
    """Position angle (deg, north through east, 0..360) of point 2 as seen from point 1."""
    d1, d2, dra = math.radians(dec1), math.radians(dec2), math.radians(ra2 - ra1)
    return math.degrees(math.atan2(math.sin(dra) * math.cos(d2),
                                   math.cos(d1) * math.sin(d2) - math.sin(d1) * math.cos(d2) * math.cos(dra))) % 360


def _axes(pa_deg):
    """Unit vectors (xi, eta) of a frame whose 'up' points at PA pa_deg and whose 'right' is 90 deg
    clockwise from it on the sky (west at PA 0)."""
    t = math.radians(pa_deg)
    return (-math.cos(t), math.sin(t)), (math.sin(t), math.cos(t))


def frame_to_sky(ra0, dec0, pa_deg, x, y):
    """A point x right, y up (deg) in the tangent frame of (ra0, dec0) turned to pa_deg -> (ra, dec)."""
    r, u = _axes(pa_deg)
    return tan_deproject(ra0, dec0, x * r[0] + y * u[0], x * r[1] + y * u[1])


def sky_to_frame(ra0, dec0, pa_deg, ra, dec):
    xi, eta = tan_project(ra0, dec0, ra, dec)
    r, u = _axes(pa_deg)
    return xi * r[0] + eta * r[1], xi * u[0] + eta * u[1]


def footprint(ra, dec, pa_deg, width_deg, height_deg):
    """Sky corners (ra, dec) of a w x h camera field centred on (ra, dec) whose +y axis points at
    pa_deg: top-left, top-right, bottom-right, bottom-left. The edges are great circles (straight
    lines on any gnomonic chart)."""
    w, h = width_deg / 2, height_deg / 2
    return [frame_to_sky(ra, dec, pa_deg, x, y) for x, y in ((-w, h), (w, h), (w, -h), (-w, -h))]


# --- panel field of view ---------------------------------------------------------------------------
def panel_size(profile, roi=None, binning=1):
    """(width, height) in deg of the field a capture with this ROI (unbinned sensor pixels, None =
    full frame) and binning covers, from the profile's focal length and pixel size. Software binning
    keeps w // b * b columns (qhy178)."""
    scale = profile.pixel_scale_arcsec(1)
    if scale is None:
        raise ValueError("the profile has no focal length (Tools > Equipment and site)")
    b = max(1, int(binning or 1))
    _, _, w, h = roi or (0, 0, IMG_W, IMG_H)
    return (w // b * b) * scale / 3600, (h // b * b) * scale / 3600


def template_roi_bin(template):
    """ROI and binning of the first enabled LIGHT step of a Sequence (None, 1 without one)."""
    for s in getattr(template, "steps", []) or []:
        if s.enabled and s.frame_type == "LIGHT":
            return s.roi, s.bin
    return None, 1


# --- plan ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Panel:
    index: int          # row-major, 0-based
    row: int            # 0-based, 0 = top
    col: int            # 0-based, 0 = left
    id: str             # "P12"
    ra: float           # centre, J2000
    dec: float
    pa_deg: float       # local PA of the grid's up direction at this centre (exact-tiling rotation)
    x: float            # centre on the mosaic tangent plane, grid frame (deg right, deg up)
    y: float


def panel_id(row, col, rows, cols):
    n = len(str(max(rows, cols)))
    return f"P{row + 1:0{n}d}{col + 1:0{n}d}" if n > 1 else f"P{row + 1}{col + 1}"


@dataclass
class MosaicPlan:
    name: str = "mosaic"
    ra: float = 0.0                         # centre, J2000 deg
    dec: float = 0.0
    rows: int = 1
    cols: int = 1
    overlap: float = 0.15                   # fraction of the panel width/height shared with a neighbour
    panel_width_deg: float = 1.0            # along the image x axis
    panel_height_deg: float = 1.0           # along the image y axis
    camera_rotation_deg: float = 0.0        # PA of the image +y axis (core/solver.py convention)
    mosaic_rotation_deg: float | None = None    # grid PA if not the camera's (then rotate the camera)
    start: str = "meridian"                 # first panel: "meridian" or one of CORNERS
    route: list = field(default_factory=list)   # panel ids in shooting order (resolve_order)
    object: str = ""                        # catalogue object it was planned for
    fov_source: str = ""                    # how the panel size was obtained (for the record)
    template: dict | None = None            # capture sequence (Sequence as a dict), LIGHT steps used

    # --- geometry -------------------------------------------------------------------------------
    @property
    def grid_pa_deg(self):
        return (self.mosaic_rotation_deg if self.mosaic_rotation_deg is not None else self.camera_rotation_deg) % 360

    @property
    def step_deg(self):
        """Centre spacing (along the rows, along the columns) on the tangent plane."""
        return self.panel_width_deg * (1 - self.overlap), self.panel_height_deg * (1 - self.overlap)

    @property
    def extent_deg(self):
        """Total (width, height) covered, measured on the tangent plane."""
        sw, sh = self.step_deg
        return self.panel_width_deg + (self.cols - 1) * sw, self.panel_height_deg + (self.rows - 1) * sh

    def validate(self):
        if self.rows < 1 or self.cols < 1:
            raise ValueError("rows and columns must be >= 1")
        if not 0 <= self.overlap < 0.9:
            raise ValueError("overlap must be within 0..0.9")
        if self.panel_width_deg <= 0 or self.panel_height_deg <= 0:
            raise ValueError("panel size must be > 0")
        if not -90 <= self.dec <= 90:
            raise ValueError("declination out of range")
        if self.start not in STARTS:
            raise ValueError(f"start must be one of {', '.join(STARTS)}")
        w, h = self.extent_deg
        if math.hypot(w, h) / 2 > 60:
            raise ValueError("the mosaic is too large for one tangent plane (keep it within 60 deg of its centre)")
        return self

    def to_sky(self, x, y):
        """Grid frame (deg right, deg up) on the mosaic tangent plane -> J2000."""
        return frame_to_sky(self.ra, self.dec, self.grid_pa_deg, x, y)

    def to_grid(self, ra, dec):
        return sky_to_frame(self.ra, self.dec, self.grid_pa_deg, ra, dec)

    def panels(self):
        sw, sh = self.step_deg
        out = []
        for r in range(self.rows):
            for c in range(self.cols):
                x = (c - (self.cols - 1) / 2) * sw
                y = ((self.rows - 1) / 2 - r) * sh
                ra, dec = self.to_sky(x, y)
                up = self.to_sky(x, y + 1e-3)
                pa = position_angle(ra, dec, *up)
                out.append(Panel(r * self.cols + c, r, c, panel_id(r, c, self.rows, self.cols), ra, dec, pa, x, y))
        return out

    def panel(self, pid):
        for p in self.panels():
            if p.id == pid:
                return p
        raise KeyError(pid)

    def footprint(self, panel, pa_deg=None):
        """Corners of a panel's field; pa_deg None: its exact-tiling rotation (panel.pa_deg)."""
        return footprint(panel.ra, panel.dec, panel.pa_deg if pa_deg is None else pa_deg,
                         self.panel_width_deg, self.panel_height_deg)

    def fingerprint(self):
        """Hash of what decides the panel positions (progress files are tied to it)."""
        key = [round(v, 7) for v in (self.ra, self.dec, self.overlap, self.panel_width_deg, self.panel_height_deg,
                                     self.grid_pa_deg)] + [self.rows, self.cols]
        return hashlib.sha1(json.dumps(key).encode()).hexdigest()[:16]

    def neighbours(self):
        """Adjacent pairs (a, b, axis): axis "x" = b right of a, "y" = b below a."""
        ps = {(p.row, p.col): p for p in self.panels()}
        out = []
        for (r, c), p in ps.items():
            if (r, c + 1) in ps:
                out.append((p, ps[(r, c + 1)], "x"))
            if (r + 1, c) in ps:
                out.append((p, ps[(r + 1, c)], "y"))
        return out

    def overlap_on_sky(self, a, b, axis, pa_a=None, pa_b=None):
        """Overlap of neighbours a and b measured on the sky, as fractions of the panel extent
        across the shared edge: (at the middle of b's near edge, smallest, largest at its two ends).
        b's near edge is projected into a's own gnomonic frame (rotation pa_a, default the panel's
        pa_deg) and compared with a's far edge; both are great circles, so three points say it all."""
        pa_a = a.pa_deg if pa_a is None else pa_a
        pa_b = b.pa_deg if pa_b is None else pa_b
        w, h = self.panel_width_deg / 2, self.panel_height_deg / 2
        if axis == "x":                              # b to the right: b's left edge vs a's right edge
            pts, ext = [(-w, h), (-w, 0.0), (-w, -h)], 2 * w
        else:                                        # b below: b's top edge vs a's bottom edge
            pts, ext = [(-w, h), (0.0, h), (w, h)], 2 * h
        fr = []
        for px, py in pts:
            ra, dec = frame_to_sky(b.ra, b.dec, pa_b, px, py)
            x, y = sky_to_frame(a.ra, a.dec, pa_a, ra, dec)
            fr.append((w - x) / ext if axis == "x" else (y + h) / ext)
        return fr[1], min(fr[0], fr[2]), max(fr[0], fr[2])

    def fixed_camera_overlap(self):
        """Smallest overlap (fraction) at any corner when every panel is shot at one camera
        rotation (the grid PA), as an equatorial mount does."""
        pairs = self.neighbours()
        if not pairs:
            return None
        pa = self.grid_pa_deg
        return min(self.overlap_on_sky(a, b, ax, pa, pa)[1] for a, b, ax in pairs)

    def field_rotation_spread_deg(self):
        """Largest |local PA - grid PA| over the panels."""
        return max(abs(_wrap180(p.pa_deg - self.grid_pa_deg)) for p in self.panels())

    def warnings(self):
        out = []
        if self.mosaic_rotation_deg is not None:
            d = _wrap90(self.mosaic_rotation_deg - self.camera_rotation_deg)
            if abs(d) > 1.0:
                out.append(f"the camera is at {self.camera_rotation_deg:.1f}° but the mosaic at "
                           f"{self.mosaic_rotation_deg:.1f}°: rotate the camera by {d:+.1f}° (or the overlaps "
                           f"will not be what is planned)")
        spread = self.field_rotation_spread_deg()
        if spread > 0.5:
            worst = self.fixed_camera_overlap()
            if worst is not None and worst < 0.5 * self.overlap:
                what = "a gap" if worst < 0 else f"only {worst:.0%} overlap"
                out.append(f"field rotation across the mosaic is up to {spread:.1f}° (high declination): with the "
                           f"camera at one rotation the worst corner has {what}; raise the overlap")
        return out

    # --- serialisation --------------------------------------------------------------------------
    def to_dict(self):
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw):
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known}).validate()

    def save(self, path):
        _write_json(Path(path), self.to_dict())

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def template_sequence(self):
        from .sequence import Sequence
        if not self.template:
            return None
        seq = Sequence.from_json(json.dumps(self.template))
        for s in seq.steps:
            if s.roi is not None:
                s.roi = tuple(int(v) for v in s.roi)       # JSON brings it back as a list
        return seq

    def set_template(self, sequence):
        self.template = json.loads(sequence.to_json()) if sequence is not None else None

    # --- helpers --------------------------------------------------------------------------------
    def use_solution(self, solution, size=True):
        """Camera rotation (and, if `size`, the panel field) from a plate solution."""
        self.camera_rotation_deg = solution.rotation_deg % 360
        if size:
            self.panel_width_deg, self.panel_height_deg = solution.width_deg, solution.height_deg
            self.fov_source = f"plate solution ({solution.scale_arcsec:.3f}\"/px, {solution.shape[1]}x{solution.shape[0]})"
        return self

    def fit_ellipse(self, maj_arcmin, min_arcmin=None, pa_deg=None, margin=0.1):
        """Rows and columns that cover an ellipse (axes in arcmin, as in the catalogue) centred on
        the mosaic, plus `margin` (fraction) on each dimension."""
        a = maj_arcmin / 120.0
        b = (min_arcmin if min_arcmin else maj_arcmin) / 120.0
        pa = pa_deg or 0.0

        def half(theta):
            d = math.radians(theta - pa)
            return math.sqrt((a * math.cos(d)) ** 2 + (b * math.sin(d)) ** 2)
        g = self.grid_pa_deg
        return self.fit_extent(2 * half(g - 90) * (1 + margin), 2 * half(g) * (1 + margin))

    def fit_rect(self, width_deg, height_deg, pa_deg=None, margin=0.0):
        """Cover a width x height rectangle (height along pa_deg, default the grid PA)."""
        d = math.radians(_wrap180((pa_deg if pa_deg is not None else self.grid_pa_deg) - self.grid_pa_deg))
        w = abs(width_deg * math.cos(d)) + abs(height_deg * math.sin(d))
        h = abs(width_deg * math.sin(d)) + abs(height_deg * math.cos(d))
        return self.fit_extent(w * (1 + margin), h * (1 + margin))

    def fit_extent(self, width_deg, height_deg):
        self.cols = _count(width_deg, self.panel_width_deg, self.overlap)
        self.rows = _count(height_deg, self.panel_height_deg, self.overlap)
        self.route = []
        return self

    def resolve_order(self, start=None, lat=None, lon=None, when=None):
        """Fix `route`: a serpentine through the grid from a corner. "meridian" starts at the
        corner panel with the smallest hour angle at `when` (needs the site; without it, the
        top-left corner). The serpentine runs along rows or along columns, whichever has the
        shorter total slew. Returns the list of Panels in order."""
        start = start or self.start
        if start not in STARTS:
            raise ValueError(f"start must be one of {', '.join(STARTS)}")
        self.start = start
        panels = self.panels()
        corner = start
        if start == "meridian":
            corner = "top-left"
            if lat is not None and lon is not None:
                when = when or _dt.datetime.now(_dt.timezone.utc)
                corner = min(CORNERS, key=lambda c: abs(hour_angle(self._corner_panel(c, panels), lon, when)))
        self.route = [panels[r * self.cols + c].id for r, c in serpentine(self.rows, self.cols, corner,
                                                                           self._best_axis(panels))]
        return self.ordered_panels()

    def _corner_panel(self, corner, panels):
        r = 0 if corner.startswith("top") else self.rows - 1
        c = 0 if corner.endswith("left") else self.cols - 1
        p = panels[r * self.cols + c]
        return p.ra, p.dec

    def _best_axis(self, panels):
        def length(by):
            cells = serpentine(self.rows, self.cols, "top-left", by)
            pts = [panels[r * self.cols + c] for r, c in cells]
            return sum(astro.separation_deg(a.ra, a.dec, b.ra, b.dec) for a, b in zip(pts, pts[1:]))
        return "rows" if length("rows") <= length("cols") + 1e-9 else "cols"

    def ordered_panels(self):
        """Panels in shooting order (route; a top-left serpentine if it was never resolved or no
        longer matches the grid)."""
        by_id = {p.id: p for p in self.panels()}
        if sorted(self.route) != sorted(by_id):
            self.route = [by_id[panel_id(r, c, self.rows, self.cols)].id
                          for r, c in serpentine(self.rows, self.cols, "top-left", "rows")]
        return [by_id[i] for i in self.route]


def serpentine(rows, cols, corner="top-left", by="rows"):
    """(row, col) cells of a boustrophedon from a corner, sweeping along rows or columns."""
    r_seq = list(range(rows)) if corner.startswith("top") else list(range(rows - 1, -1, -1))
    c_seq = list(range(cols)) if corner.endswith("left") else list(range(cols - 1, -1, -1))
    out = []
    if by == "rows":
        for i, r in enumerate(r_seq):
            out.extend((r, c) for c in (c_seq if i % 2 == 0 else c_seq[::-1]))
    else:
        for i, c in enumerate(c_seq):
            out.extend((r, c) for r in (r_seq if i % 2 == 0 else r_seq[::-1]))
    return out


def _count(extent, size, overlap):
    if extent <= size:
        return 1
    return max(1, math.ceil((extent - overlap * size) / (size * (1 - overlap)) - 1e-9))


def _wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


def _wrap90(d):
    """Angle difference of two rectangle orientations (a rectangle turned by 180 deg is the same)."""
    return (d + 90.0) % 180.0 - 90.0


def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


# --- time and sky ------------------------------------------------------------------------------------
def hour_angle(radec, lon_east, when):
    """Hour angle (deg, -180..180, west positive) of J2000 (ra, dec) at `when`."""
    ra, _ = astro.j2000_to_jnow(radec[0], radec[1], when)
    return _wrap180(astro.lst_hours(astro.julian_date(when), lon_east) * 15.0 - ra)


@dataclass
class Estimate:
    panels: int
    frames: int
    exposure_s: float            # shutter open
    overhead_s: float            # per-frame download/save and delays between frames
    slew_s: float
    centring_s: float
    total_s: float

    def describe(self):
        return (f"{self.panels} panel{'s' if self.panels != 1 else ''}, {self.frames} frames: "
                f"{_hm(self.total_s)} ({_hm(self.exposure_s)} exposure, {_hm(self.overhead_s)} readout, "
                f"{_hm(self.slew_s + self.centring_s)} slewing and centring)")


def estimate(plan: MosaicPlan, template=None, panels=None, frames_done=None, frame_overhead_s=1.0,
             slew_deg_s=2.0, slew_settle_s=5.0, centring_s=30.0):
    """Time to shoot `panels` (default all, in route order) with the template's enabled LIGHT
    steps. The overheads are assumptions, not measurements: `frame_overhead_s` per frame (download
    and save), a slew at `slew_deg_s` plus `slew_settle_s` between panels, and `centring_s` per panel
    (solve exposures and solving; about 1-3 iterations of a few seconds each with a local
    astrometry.net). `frames_done` (id -> count) leaves out frames already taken."""
    template = template or plan.template_sequence()
    steps = [s for s in (template.steps if template else []) if s.enabled and s.frame_type == "LIGHT"]
    panels = plan.ordered_panels() if panels is None else panels
    exposure = overhead = 0.0
    frames = 0
    for p in panels:
        for s in remaining_steps(steps, (frames_done or {}).get(p.id, 0)):
            frames += s.count
            exposure += s.count * s.exposure_s
            overhead += s.count * frame_overhead_s + (s.count - 1) * s.delay_s
    slew = sum(astro.separation_deg(a.ra, a.dec, b.ra, b.dec) / slew_deg_s + slew_settle_s
               for a, b in zip(panels, panels[1:]))
    centring = centring_s * len(panels)
    return Estimate(len(panels), frames, exposure, overhead, slew, centring, exposure + overhead + slew + centring)


def remaining_steps(steps, done):
    """The steps left after `done` frames of them were taken, in order (a partly done step comes
    back with its remaining count)."""
    out = []
    for s in steps:
        if done >= s.count:
            done -= s.count
            continue
        out.append(dataclasses.replace(s, count=s.count - done) if done else dataclasses.replace(s))
        done = 0
    return out


def sun_radec(when):
    """Apparent (equinox of date) RA/Dec of the Sun, deg, to about 0.01 deg (Astronomical Almanac
    low-precision formula)."""
    n = astro.julian_date(when) - astro.J2000
    L = math.radians((280.460 + 0.9856474 * n) % 360)
    g = math.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + math.radians(1.915) * math.sin(g) + math.radians(0.020) * math.sin(2 * g)
    eps = math.radians(23.439 - 0.0000004 * n)
    ra = math.degrees(math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))) % 360
    dec = math.degrees(math.asin(math.sin(eps) * math.sin(lam)))
    return ra, dec


def sun_altitude(when, lat, lon_east):
    return astro.altaz(*sun_radec(when), when, lat, lon_east)[0]


def night_window(lat, lon_east, when, sun_alt_deg=-12.0, step_min=5):
    """(start, end) of the night (Sun below sun_alt_deg) that is under way at `when`, or else the
    next one, to `step_min` minutes; None if the Sun does not go that low in the next 24 h."""
    step = _dt.timedelta(minutes=step_min)
    t, limit = when, when + _dt.timedelta(hours=24)
    while sun_altitude(t, lat, lon_east) >= sun_alt_deg:
        t += step
        if t > limit:
            return None
    start = t
    t_end = start + _dt.timedelta(hours=24)
    while t < t_end and sun_altitude(t, lat, lon_east) < sun_alt_deg:
        t += step
    return start, t


@dataclass
class PanelVisibility:
    id: str
    alt_now: float
    alt_max: float               # highest during the window
    time_max: _dt.datetime
    above_from: _dt.datetime | None     # first and last sample above the minimum altitude
    above_until: _dt.datetime | None
    altitudes: list              # one per Visibility.times


@dataclass
class Visibility:
    when: _dt.datetime
    window: tuple                # (start, end) of the night sampled (or now .. now + 12 h without one)
    night: bool                  # False: the Sun does not set far enough; the window is just 12 h
    min_alt_deg: float
    times: list
    panels: list
    warnings: list

    def describe(self):
        if not self.panels:
            return "no panels"
        loc = lambda t: t.astimezone().strftime("%H:%M")  # noqa: E731
        lo = min(self.panels, key=lambda p: p.alt_now)
        hi = max(self.panels, key=lambda p: p.alt_max)
        s, e = self.window
        text = (f"{'night' if self.night else 'next 12 h'} {loc(s)}-{loc(e)}: altitude now "
                f"{lo.alt_now:+.0f}° (lowest panel {lo.id}), highest {hi.alt_max:+.0f}° at {loc(hi.time_max)}")
        ups = [p for p in self.panels if p.above_from is not None]
        if len(ups) == len(self.panels):
            start = max(p.above_from for p in ups)
            end = min(p.above_until for p in ups)
            if end > start:
                text += f"; all panels above {self.min_alt_deg:.0f}° {loc(start)}-{loc(end)}"
        return text


def visibility(plan: MosaicPlan, lat, lon_east, when=None, min_alt_deg=30.0, step_min=10, sun_alt_deg=-12.0):
    """Altitude of every panel now and over the night (sampled every `step_min` minutes; no
    refraction), with warnings for panels below `min_alt_deg` now or all night."""
    when = when or _dt.datetime.now(_dt.timezone.utc)
    win = night_window(lat, lon_east, when, sun_alt_deg)
    night = win is not None
    if not night:
        win = (when, when + _dt.timedelta(hours=12))
    n = max(1, int((win[1] - win[0]).total_seconds() // (step_min * 60)))
    times = [win[0] + _dt.timedelta(minutes=step_min * i) for i in range(n + 1)]
    out, warnings = [], []
    if not night:
        warnings.append(f"the Sun does not get below {sun_alt_deg:.0f}° in the next 24 h")
    for p in plan.ordered_panels():
        ra, dec = astro.j2000_to_jnow(p.ra, p.dec, when)        # precession over one night: negligible
        alt_now = astro.altaz(ra, dec, when, lat, lon_east)[0]
        alts = [astro.altaz(ra, dec, t, lat, lon_east)[0] for t in times]
        k = max(range(len(alts)), key=alts.__getitem__)
        above = [t for t, a in zip(times, alts) if a >= min_alt_deg]
        out.append(PanelVisibility(p.id, alt_now, alts[k], times[k], above[0] if above else None,
                                   above[-1] if above else None, alts))
    low_now = [v.id for v in out if v.alt_now < min_alt_deg]
    never = [v.id for v in out if v.above_from is None]
    if never:
        warnings.append(f"below {min_alt_deg:.0f}° all {'night' if night else 'the next 12 h'}: {', '.join(never)}")
    elif low_now and win[0] <= when:
        warnings.append(f"below {min_alt_deg:.0f}° now: {', '.join(low_now)}")
    return Visibility(when, win, night, min_alt_deg, times, out, warnings)


def _hm(s):
    s = int(round(s))
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"
