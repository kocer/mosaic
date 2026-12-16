"""Derotation of rotating planets (WinJUPOS-style): map stacked images onto the planet's
longitude/latitude, turn them to one reference time and project them back onto the disc, then
combine several such images into one. A planet turns visibly within minutes (Jupiter by 6 deg in
10 min, a feature at the centre moves by 5% of the radius), so stacks taken over a longer time
cannot simply be averaged.

Geometry (`DiscGeometry`), all in image pixels of the stack:

* centre (cx, cy) and equatorial radius; the planet is an oblate spheroid of `flattening`;
* `pole_angle_deg`: direction of the projected north pole in the image, measured from "up"
  (-y, row 0 at the top as the viewer shows it) towards +x;
* `mirrored`: False when celestial east lies 90 deg counter-clockwise from north on screen (the
  sky as the eye sees it), True for a mirror image. `from_sky` converts the pole's position
  angle P (core/ephemeris.py) and a camera orientation as core/solver.py reports it (PA of the
  image +y axis, `flipped`) into these two;
* `sub_earth_lat_deg` D_E (planetocentric, from the ephemeris).

Projection (orthographic; the planet is ~1e6 times farther than its size). A surface point of
parametric latitude beta and longitude Delta relative to the central meridian (positive towards
the east limb; west longitudes grow that way and the central meridian grows with time), with
b = 1 - flattening and D = D_E, is seen at
    xi (east)  = cos(beta) sin(Delta)
    eta (north) = b sin(beta) cos(D) - cos(beta) cos(Delta) sin(D)
in equatorial radii, and faces the observer with cos(emission) mu = (cos D cos beta cos Delta
+ sin D sin beta / b) / sqrt(cos^2 beta + sin^2 beta / b^2). The inverse intersects the line
of sight with the spheroid (a quadratic, the root nearer the observer).

Derotating an image taken at t to t_ref: an output pixel on the disc maps to (beta, Delta_ref);
the same surface point was at Delta_ref + omega (t_ref - t) when the image was taken (omega:
the rotation rate, deg/day, from core/ephemeris.py: Jupiter System II 870.27 deg/day =
9h55m40.6s, Saturn 818.1 deg/day = 10h33m38s, Mars 350.892 deg/day = 24h37m22.7s); its pixel
there is resampled (cv2.remap, bicubic). Off the disc (sky, Saturn's rings) nothing rotates:
the pixel at the same place relative to the centre is taken.

Limb: a point that faced the observer obliquely in the source image carries little, smeared
information, and one behind the limb none. Each derotated value gets the weight
smoothstep((mu_src - mu_lo) / (mu_hi - mu_lo)) (defaults 0.05 and 0.35), times the image's own
weight. The combination is the weighted mean of the derotated values, blended with the plain
(not derotated) mean by alpha = min(1, W / 0.5) x smoothstep((mu_out - mu_lo) / (mu_hi - mu_lo)),
where W is the sum of the weights (image weights normalised to a mean of 1) and mu_out the
emission cosine at the output pixel: where every image has turned a point out of view (at the
limb that was hidden at all the image times) the plain mean takes over smoothly instead of
leaving a hole or a seam, and so it does along the output's own limb, where rotation moves
features least (their motion on the sky scales with mu) and the model's geometry would matter
most. combine() gives all images one radius (their weighted mean): the planet's apparent size does
not change within a night, and the scatter of the per-image limb fits (~0.1-0.2 px) would
otherwise resample the steep limb differently in every image. Optional limb-darkening
correction: a linear law I = I0 (1 - u (1 - mu)) fitted to
each image's disc, values scaled by (1 - u (1 - mu_out)) / (1 - u (1 - mu_src)).
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import math
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from . import ephemeris


@dataclass(frozen=True)
class DiscGeometry:
    cx: float
    cy: float
    radius: float                     # equatorial, px
    pole_angle_deg: float = 0.0
    mirrored: bool = False
    sub_earth_lat_deg: float = 0.0
    flattening: float = 0.0

    def axes(self):
        """Image unit vectors (north, east) of the sky plane."""
        th = math.radians(self.pole_angle_deg)
        north = np.array([math.sin(th), -math.cos(th)])
        east = np.array([-math.cos(th), -math.sin(th)])
        return north, (-east if self.mirrored else east)

    @property
    def axis_ratio(self):
        """Apparent polar / equatorial semi-axis of the outline."""
        b, d = 1.0 - self.flattening, math.radians(self.sub_earth_lat_deg)
        return math.sqrt((b * math.cos(d)) ** 2 + math.sin(d) ** 2)

    def moved(self, **kw):
        return dataclasses.replace(self, **kw)


def from_sky(pole_pa_deg, rotation_deg, flipped):
    """(pole_angle_deg, mirrored) for a pole at position angle P (from north through east) in an
    image whose +y axis lies at PA `rotation_deg`, `flipped` as in core/solver.Solution."""
    phi = math.radians(pole_pa_deg - rotation_deg)
    vx = math.sin(phi) if flipped else -math.sin(phi)
    vy = math.cos(phi)
    return math.degrees(math.atan2(vx, -vy)) % 360.0, not flipped


def pole_angle_on_screen(pole_pa_deg, north_on_screen_deg=0.0, mirrored=False):
    """Pole angle for an image whose celestial north points `north_on_screen_deg` clockwise from
    "up" on screen: position angles grow counter-clockwise on an unmirrored image (north up,
    east left), clockwise on a mirrored one."""
    return (north_on_screen_deg + (pole_pa_deg if mirrored else -pole_pa_deg)) % 360.0


# --- projection ---------------------------------------------------------------------------------------
def to_sky(beta, delta, g: DiscGeometry):
    """(xi, eta, mu) for parametric latitude beta and CM-relative longitude delta (radians)."""
    b, d = 1.0 - g.flattening, math.radians(g.sub_earth_lat_deg)
    cb, sb, cd_, sd_ = np.cos(beta), np.sin(beta), np.cos(delta), np.sin(delta)
    xi = cb * sd_
    eta = b * sb * math.cos(d) - cb * cd_ * math.sin(d)
    mu = (math.cos(d) * cb * cd_ + math.sin(d) * sb / b) / np.sqrt(cb * cb + sb * sb / (b * b))
    return xi, eta, mu


def from_sky_plane(xi, eta, g: DiscGeometry):
    """(beta, delta, mu, on_disc) of the visible surface point at sky-plane (xi, eta)."""
    b, d = 1.0 - g.flattening, math.radians(g.sub_earth_lat_deg)
    cd, sd = math.cos(d), math.sin(d)
    ib2 = 1.0 / (b * b)
    A = cd * cd + sd * sd * ib2
    B = 2.0 * eta * sd * cd * (ib2 - 1.0)
    C = eta * eta * (sd * sd + cd * cd * ib2) + xi * xi - 1.0
    disc = B * B - 4.0 * A * C
    on = disc >= 0
    s = (-B + np.sqrt(np.where(on, disc, 0.0))) / (2.0 * A)
    X = -eta * sd + s * cd
    Y = -xi
    Z = eta * cd + s * sd
    beta = np.arctan2(Z / b, np.hypot(X, Y))
    delta = np.arctan2(-Y, X)
    n = np.sqrt(X * X + Y * Y + Z * Z * ib2 * ib2)
    mu = np.where(on, (X * cd + Z * ib2 * sd) / np.maximum(n, 1e-12), 0.0)
    return beta, delta, mu, on


def pixel_grid(shape):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    return xx, yy


def image_to_sky(xx, yy, g: DiscGeometry):
    north, east = g.axes()
    dx, dy = xx - g.cx, yy - g.cy
    return (dx * east[0] + dy * east[1]) / g.radius, (dx * north[0] + dy * north[1]) / g.radius


def sky_to_image(xi, eta, g: DiscGeometry):
    north, east = g.axes()
    return (g.cx + g.radius * (xi * east[0] + eta * north[0]),
            g.cy + g.radius * (xi * east[1] + eta * north[1]))


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# --- limb darkening -----------------------------------------------------------------------------------
def fit_limb_darkening(image, g: DiscGeometry, background=None):
    """Coefficient u of I = I0 (1 - u (1 - mu)) over the disc (mu > 0.1), clamped to 0..0.95."""
    xx, yy = pixel_grid(image.shape)
    xi, eta = image_to_sky(xx, yy, g)
    _, _, mu, on = from_sky_plane(xi, eta, g)
    m = on & (mu > 0.1)
    if m.sum() < 50:
        return 0.0
    bg = float(np.percentile(image, 5)) if background is None else background
    v = image[m].astype(np.float64) - bg
    A = np.column_stack([np.ones(m.sum()), 1.0 - mu[m]])
    (a, c), *_ = np.linalg.lstsq(A, v, rcond=None)
    return float(np.clip(-c / a, 0.0, 0.95)) if a > 0 else 0.0


# --- measuring the disc ----------------------------------------------------------------------------
def measure_geometry(image, pole_angle_deg=0.0, mirrored=False, sub_earth_lat_deg=0.0, flattening=0.0,
                     rays=180):
    """DiscGeometry with the centre and equatorial radius fitted to the limb.

    Limb points: along `rays` rays from the thresholded centroid, the steepest descent of the
    (lightly smoothed) profile past 0.6 of the threshold radius. They are taken into the frame of
    the pole, the north coordinate divided by the outline's axis ratio (a circle then), and a
    least-squares circle is fitted, dropping points more than 3 MAD off twice. Saturn's rings
    disturb this: give Saturn's centre and radius by hand."""
    from .planetary import detect_disc, fit_circle
    img = np.asarray(image, np.float32)
    d0 = detect_disc(img)
    if d0 is None:
        raise ValueError("no planet found in the image")
    g = DiscGeometry(d0.cx, d0.cy, d0.radius, pole_angle_deg, mirrored, sub_earth_lat_deg, flattening)
    s = cv2.GaussianBlur(img, (0, 0), 1.0)
    r_max = d0.radius * 1.5
    steps = np.arange(0.6 * d0.radius, r_max, 0.25)
    ang = np.linspace(0, 2 * np.pi, rays, endpoint=False)
    px = d0.cx + np.outer(np.cos(ang), steps)
    py = d0.cy + np.outer(np.sin(ang), steps)
    prof = cv2.remap(s, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    grad = np.gradient(prof, axis=1)
    pts = []
    for k in range(rays):
        gk = grad[k]
        if not np.isfinite(gk).all():
            continue
        j = int(np.argmin(gk))
        if 0 < j < len(gk) - 1:
            a, b_, c = gk[j - 1], gk[j], gk[j + 1]
            den = a - 2 * b_ + c
            f = 0.5 * (a - c) / den if den > 0 else 0.0
            r = steps[j] + f * 0.25
            pts.append((d0.cx + r * math.cos(ang[k]), d0.cy + r * math.sin(ang[k])))
    if len(pts) < 12:
        raise ValueError("the limb could not be traced (planet cut off by the frame edge?)")
    pts = np.array(pts)
    north, east = g.axes()
    k_ratio = g.axis_ratio
    for _ in range(3):
        u = (pts - (g.cx, g.cy)) @ east
        v = (pts - (g.cx, g.cy)) @ north / k_ratio
        cu, cv, r = fit_circle(u, v)
        res = np.hypot(u - cu, v - cv) - r
        mad = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-3
        cx = g.cx + cu * east[0] + cv * k_ratio * north[0]
        cy = g.cy + cu * east[1] + cv * k_ratio * north[1]
        keep = np.abs(res) < 3 * mad + 0.25
        g = g.moved(cx=float(cx), cy=float(cy), radius=float(r))
        if keep.all() or keep.sum() < 12:
            break
        pts = pts[keep]
    return g


# --- derotation ---------------------------------------------------------------------------------------
@dataclass
class DerotInput:
    image: np.ndarray
    time: float                       # Unix time (UTC) of the image (mid exposure)
    geometry: DiscGeometry
    weight: float = 1.0
    name: str = ""


@dataclass
class DerotOptions:
    mu_lo: float = 0.05
    mu_hi: float = 0.35
    limb_darkening: Optional[float] = None    # None: fitted per image; 0: no correction
    common_radius: bool = True                # combine(): one (weighted mean) radius for every image
    interpolation: int = cv2.INTER_CUBIC


def derotation_maps(g_out: DiscGeometry, shape, g_src: DiscGeometry, angle_deg):
    """Source pixel maps for an output in `g_out` showing the planet turned by `angle_deg` (CM
    increase from the source time to the output time), plus mu at the source and the output, and
    the on-disc mask of the output."""
    xx, yy = pixel_grid(shape)
    xi, eta = image_to_sky(xx, yy, g_out)
    beta, delta, mu_out, on = from_sky_plane(xi, eta, g_out)
    xs, es, mu_src = to_sky(beta, delta + math.radians(angle_deg), g_src)
    sx, sy = sky_to_image(xs, es, g_src)
    # off the disc: the same place relative to the centre (scaled to the source's radius)
    scale = g_src.radius / g_out.radius
    px = g_src.cx + (xx - g_out.cx) * scale
    py = g_src.cy + (yy - g_out.cy) * scale
    mx = np.where(on, sx, px).astype(np.float32)
    my = np.where(on, sy, py).astype(np.float32)
    return mx, my, np.where(on, mu_src, 0.0), mu_out, on, px.astype(np.float32), py.astype(np.float32)


def derotate(item: DerotInput, t_ref, rate_deg_per_day, g_out: DiscGeometry | None = None, shape=None,
             options: DerotOptions | None = None):
    """One image turned to `t_ref`: (derotated, weight, plain) on the output grid; weight is 0 off
    the planet's visible part and falls to 0 towards the source limb; plain is the image only
    rescaled onto the output geometry (no rotation)."""
    opt = options or DerotOptions()
    g_src = item.geometry
    g_out = g_out or g_src
    shape = shape or item.image.shape
    angle = rate_deg_per_day * (t_ref - item.time) / 86400.0
    mx, my, mu_src, mu_out, on, px, py = derotation_maps(g_out, shape, g_src, angle)
    img = np.asarray(item.image, np.float32)
    out = cv2.remap(img, mx, my, opt.interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    plain = cv2.remap(img, px, py, opt.interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
    w = smoothstep((mu_src - opt.mu_lo) / (opt.mu_hi - opt.mu_lo)) * on
    u = fit_limb_darkening(img, g_src) if opt.limb_darkening is None else opt.limb_darkening
    if u > 0:
        bg = float(np.percentile(img, 5))
        ratio = (1.0 - u * (1.0 - np.clip(mu_out, 0, 1))) / np.maximum(1.0 - u * (1.0 - np.clip(mu_src, 0, 1)), 0.05)
        out = np.where(on, (out - bg) * ratio + bg, out).astype(np.float32)
    w = np.where(np.isfinite(out), w, 0.0)
    return out, w.astype(np.float32), plain


@dataclass
class DerotResult:
    image: np.ndarray
    weight: np.ndarray                # sum of derotation weights (normalised image weights)
    t_ref: float
    angles_deg: List[float]           # rotation applied to each input
    limb_coefficients: List[float]


def combine(inputs: List[DerotInput], t_ref=None, rate_deg_per_day=None, planet="jupiter", system=None,
            g_out: DiscGeometry | None = None, shape=None, options: DerotOptions | None = None) -> DerotResult:
    """Derotate every input to `t_ref` (default: the weighted mean time) and combine them; see the
    module docstring. The output is on the first input's grid unless `g_out`/`shape` are given."""
    if not inputs:
        raise ValueError("nothing to combine")
    opt = options or DerotOptions()
    rate = rate_deg_per_day if rate_deg_per_day is not None else ephemeris.planet(planet).rate_deg_per_day(system)
    wsum = sum(max(i.weight, 0.0) for i in inputs)
    if wsum <= 0:
        raise ValueError("all weights are zero")
    if t_ref is None:
        t_ref = sum(i.time * max(i.weight, 0.0) for i in inputs) / wsum
    if opt.common_radius and len(inputs) > 1:
        # the planet's size does not change within a night (Jupiter's by ~0.01" an hour): one
        # radius for all, so the scatter of the per-image limb fits does not resample the limb
        r = sum(i.geometry.radius * max(i.weight, 0.0) for i in inputs) / wsum
        inputs = [dataclasses.replace(i, geometry=i.geometry.moved(radius=r)) for i in inputs]
        g_out = g_out.moved(radius=r) if g_out is not None else None
    g_out = g_out or inputs[0].geometry
    shape = shape or inputs[0].image.shape
    mean_w = wsum / len(inputs)
    num = np.zeros(shape)
    W = np.zeros(shape)
    pnum = np.zeros(shape)
    pw = np.zeros(shape)
    coeffs = []
    for it in inputs:
        u = fit_limb_darkening(np.asarray(it.image, np.float32), it.geometry) \
            if opt.limb_darkening is None else opt.limb_darkening
        coeffs.append(u)
        o = dataclasses.replace(opt, limb_darkening=u)
        out, w, plain = derotate(it, t_ref, rate, g_out, shape, o)
        k = max(it.weight, 0.0) / mean_w
        w = w * k
        num += np.nan_to_num(out) * w
        W += w
        ok = np.isfinite(plain)
        pnum[ok] += plain[ok] * k
        pw[ok] += k
    derot = num / np.maximum(W, 1e-12)
    plain = np.where(pw > 0, pnum / np.maximum(pw, 1e-12), 0.0)
    # towards the output's limb features move little with rotation (the sky-plane motion scales
    # with mu) while the model's geometry matters most: hand over to the plain mean there
    xx, yy = pixel_grid(shape)
    _, _, mu_out, _ = from_sky_plane(*image_to_sky(xx, yy, g_out), g_out)
    alpha = np.clip(W / 0.5, 0.0, 1.0) * smoothstep((mu_out - opt.mu_lo) / (opt.mu_hi - opt.mu_lo))
    img = np.where(W > 0, alpha * derot + (1 - alpha) * plain, plain)
    angles = [rate * (t_ref - i.time) / 86400.0 for i in inputs]
    return DerotResult(img.astype(np.float32), W.astype(np.float32), t_ref, angles, coeffs)


# --- times -------------------------------------------------------------------------------------------
def _parse_iso(text):
    t = str(text).strip().replace("Z", "")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return _dt.datetime.strptime(t, fmt).replace(tzinfo=_dt.timezone.utc).timestamp()
        except ValueError:
            continue
    raise ValueError(f"cannot read the date {text!r}")


def header_time(header: dict) -> float:
    """Mid time (Unix, UTC) of an image from its FITS header: DATE-AVG, else the middle of
    DATE-OBS and DATE-END, else DATE-OBS + EXPTIME / 2. ValueError when there is none."""
    if header.get("DATE-AVG"):
        return _parse_iso(header["DATE-AVG"])
    if header.get("DATE-OBS"):
        t0 = _parse_iso(header["DATE-OBS"])
        if header.get("DATE-END"):
            return (t0 + _parse_iso(header["DATE-END"])) / 2
        try:
            return t0 + float(header.get("EXPTIME") or 0.0) / 2
        except (TypeError, ValueError):
            return t0
    raise ValueError("the image has no DATE-AVG or DATE-OBS")
