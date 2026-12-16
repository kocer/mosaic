"""Synthetic planet for the planetary tests: a limb-darkened oblate disc with surface bands and
spots, rotating with a known period, seen through simulated seeing, written to SER.

The rendering is deliberately independent of mosaic.core.derotation: it ray-casts every pixel
(3x3 supersampled) onto the spheroid with 3-D vectors, while derotation uses closed-form
orthographic projections. Conventions: `pole_angle_deg` is the direction of the projected north
pole in the image, from "up" (-y, row 0 at the top) towards +x; unmirrored means east lies 90 deg
counter-clockwise from north on screen (the sky as the eye sees it); longitudes are west
longitudes (they increase towards the east limb, and the central meridian increases with time).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

SPOTS = [  # (planetocentric lat deg, west lon deg, angular radius deg, amplitude)
    (-22.0, 40.0, 7.0, -0.35), (15.0, 100.0, 4.0, 0.3), (-35.0, 170.0, 5.0, 0.25), (5.0, 250.0, 6.0, -0.3),
    (30.0, 320.0, 4.0, -0.25), (-8.0, 75.0, 3.0, 0.35), (20.0, 20.0, 3.5, 0.3), (-15.0, 330.0, 4.0, 0.3),
]


def albedo(lat, lon):
    """Bands in latitude plus Gaussian spots (lat, lon in radians, west longitude)."""
    a = 1.0 + 0.18 * np.sin(7.0 * lat) + 0.10 * np.sin(13.0 * lat + 0.7) + 0.06 * np.sin(23.0 * lat + 1.3)
    # a wavy band edge so that bands carry longitude information too
    a += 0.08 * np.sin(5.0 * lat + 2.0 * np.sin(4.0 * lon))
    for slat, slon, srad, amp in SPOTS:
        sl, so = math.radians(slat), math.radians(slon)
        c = np.sin(lat) * math.sin(sl) + np.cos(lat) * math.cos(sl) * np.cos(lon - so)
        d = np.arccos(np.clip(c, -1, 1))
        a += amp * np.exp(-0.5 * (d / math.radians(srad)) ** 2)
    return a


def render(size, centre, radius, cm_deg, de_deg=0.0, pole_angle_deg=0.0, mirrored=False, flattening=0.0649,
           limb_u=0.55, peak=200.0, background=8.0, supersample=3):
    """Noise-free image (float32, `size` = (h, w)) of the planet with central meridian `cm_deg`."""
    h, w = size
    ss = supersample
    ys, xs = np.mgrid[0:h * ss, 0:w * ss].astype(np.float64)
    xs = (xs + 0.5) / ss - 0.5 - centre[0]
    ys = (ys + 0.5) / ss - 0.5 - centre[1]
    th = math.radians(pole_angle_deg)
    north = np.array([math.sin(th), -math.cos(th)])              # image direction of the projected pole
    east = np.array([-math.cos(th), -math.sin(th)])               # 90 deg counter-clockwise on screen
    if mirrored:
        east = -east
    eta = (xs * north[0] + ys * north[1]) / radius               # sky north, in equatorial radii
    xi = (xs * east[0] + ys * east[1]) / radius                  # sky east
    de = math.radians(de_deg)
    # planet frame: z = pole, x = sub-Earth meridian on the equator, y = z cross x (towards the
    # west limb as seen from Earth); e = direction to the observer
    e = np.array([math.cos(de), 0.0, math.sin(de)])
    z = np.array([0.0, 0.0, 1.0])
    n_sky = z - e * (z @ e)
    n_sky /= np.linalg.norm(n_sky)
    e_sky = np.cross(e, n_sky)                                     # east on the sky
    b = 1.0 - flattening
    # ray P(s) = xi E + eta N + s e ; spheroid (X^2 + Y^2) + Z^2 / b^2 = 1
    P0 = xi[..., None] * e_sky + eta[..., None] * n_sky
    q = np.array([1.0, 1.0, 1.0 / b ** 2])
    A = float((e * e * q).sum())
    B = 2.0 * (P0 * e * q).sum(-1)
    C = (P0 * P0 * q).sum(-1) - 1.0
    disc = B * B - 4 * A * C
    hit = disc >= 0
    s = (-B + np.sqrt(np.where(hit, disc, 0.0))) / (2 * A)
    X, Y, Z = (P0[..., k] + s * e[k] for k in range(3))
    lat = np.arctan2(Z, np.hypot(X, Y))
    alpha = np.arctan2(Y, X)                                       # angle from the sub-Earth meridian
    lon = math.radians(cm_deg) - alpha
    normal = np.stack([X, Y, Z / b ** 2], -1)
    mu = (normal @ e) / np.linalg.norm(normal, axis=-1)
    val = albedo(lat, lon) * (1.0 - limb_u * (1.0 - np.clip(mu, 0, 1)))
    img = np.where(hit, val * peak, 0.0)
    img = img.reshape(h, ss, w, ss).mean(axis=(1, 3)) + background
    return img.astype(np.float32)


def smooth_field(rng, shape, scale_px, rms_px):
    """Random smooth (dx, dy) displacement field with the given RMS."""
    out = []
    for _ in range(2):
        f = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), scale_px)
        f *= rms_px / max(float(f.std()), 1e-9)
        out.append(f)
    return out


def see(truth, rng, shift_sigma=2.5, distortion_px=1.0, distortion_scale=12.0, blur=1.0, brightness=1.0,
        noise=2.0, background=8.0):
    """One frame of `truth` through the atmosphere: distortion field + global shift, Gaussian blur,
    a brightness factor (haze), Gaussian read noise."""
    h, w = truth.shape
    dx, dy = smooth_field(rng, (h, w), distortion_scale, distortion_px) if distortion_px else (0, 0)
    sx, sy = rng.normal(0, shift_sigma, 2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mx, my = (xx + dx + np.float32(sx)).astype(np.float32), (yy + dy + np.float32(sy)).astype(np.float32)
    img = cv2.remap(truth, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img = (img - background) * brightness + background
    img = img + rng.normal(0, noise, img.shape).astype(np.float32)
    return img, (float(sx), float(sy))


def write_video(path, n, rng, size=(192, 192), radius=50.0, blur_range=(0.6, 3.0), distortion_px=1.0,
                shift_sigma=2.5, bits=8, fps=50.0, t0=1.8e9, period_h=9.9259, cm0=60.0, de_deg=-1.5,
                pole_angle_deg=20.0, centre=None, brightness_range=(0.7, 1.0), noise=2.0):
    """A SER of `n` seeing-degraded frames; returns per-frame truth (blur, brightness, shift)."""
    from qhy178.io import SerWriter
    centre = centre or ((size[1] - 1) / 2, (size[0] - 1) / 2)
    scale = 1.0 if bits == 8 else 64.0
    blurs = rng.uniform(*blur_range, n)
    bright = rng.uniform(*brightness_range, n)
    shifts = []
    cache = {}
    with SerWriter(path, size[1], size[0], bits) as ser:
        for i in range(n):
            t = t0 + i / fps
            cm = cm0 + 360.0 * (t - t0) / (period_h * 3600.0)
            key = round(cm, 2)
            if key not in cache:
                cache.clear()
                cache[key] = render(size, centre, radius, cm, de_deg, pole_angle_deg)
            img, sh = see(cache[key], rng, shift_sigma, distortion_px, blur=float(blurs[i]),
                          brightness=float(bright[i]), noise=noise)
            shifts.append(sh)
            top = 255 if bits == 8 else 65535
            ser.write(np.clip(np.round(img * scale), 0, top).astype(np.uint8 if bits == 8 else np.uint16), t)
    return {"blur": blurs, "brightness": bright, "shifts": np.array(shifts), "centre": centre, "radius": radius}


class PlanetSimTransport:
    """Factory of a qhy178 SimTransport whose sky is a planet (a disc of `radius` sensor pixels
    centred at `centre` on the 3056x2048 sensor) instead of stars. Built lazily so importing this
    module does not need qhy178."""

    def __new__(cls, centre=(1700.0, 900.0), radius=60.0, flux=2.0e5, **kw):
        from qhy178.protocol import IMG_H, IMG_W
        from qhy178.sim import SimTransport

        class _Planet(SimTransport):
            def _field(self):
                if self._field_cache[0] == "planet":
                    return self._field_cache[1]
                img = np.zeros((IMG_H, IMG_W), np.float32)
                half = int(radius * 1.3) + 4
                x0, y0 = int(centre[0]) - half, int(centre[1]) - half
                patch = render((2 * half, 2 * half), (centre[0] - x0, centre[1] - y0), radius, 30.0,
                               peak=1.0, background=0.0, supersample=2)
                img[y0:y0 + 2 * half, x0:x0 + 2 * half] = patch * flux
                self._field_cache = ("planet", img)
                return img

        kw.setdefault("sky_e_per_s", 20.0)
        return _Planet(**kw)


def compare_to_truth(img, truth, size=120, inner=0.9):
    """(relative RMS residual, relative sharpness) of an image against the noise-free truth.

    The image is registered to the truth (sub-pixel, mosaic.core.planetary.Registrar) and
    fitted to it linearly (gain and offset) inside `inner` x the disc radius; the residual RMS is
    divided by the truth's disc signal. Sharpness is planetary.frame_quality (Laplacian energy
    over the disc / signal^2) of the image divided by the truth's: 1 = as sharp as the truth."""
    from mosaic.core.planetary import Registrar, cutout, detect_disc, frame_quality
    dt, di = detect_disc(truth), detect_disc(img)
    T = cutout(truth, dt.cx, dt.cy, size)
    dx, dy, _ = Registrar(T).shift(cutout(img, di.cx, di.cy, size))
    im = cutout(img, di.cx + dx, di.cy + dy, size)
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    m = (xx - c) ** 2 + (yy - c) ** 2 < (inner * dt.radius) ** 2
    a = np.column_stack([im[m], np.ones(m.sum())])
    coef, *_ = np.linalg.lstsq(a, T[m], rcond=None)
    res = T[m] - a @ coef
    return float(np.sqrt(np.mean(res ** 2)) / dt.signal), frame_quality(img, di) / frame_quality(truth, dt)
