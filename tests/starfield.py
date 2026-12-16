"""Synthetic star fields for the registration and stacking tests: pixel-integrated Gaussians."""
import numpy as np
from scipy.special import erf


def stars_in_ref(rng, n, shape, margin=20, flux=(2e3, 1e5)):
    """(n, 2) positions (x, y) and fluxes of a random star field on a frame of `shape`."""
    h, w = shape
    xy = rng.uniform((margin, margin), (w - margin, h - margin), (n, 2))
    f = 10 ** rng.uniform(np.log10(flux[0]), np.log10(flux[1]), n)
    return xy, f


def frame_matrix(dx=0.0, dy=0.0, rot_deg=0.0, scale=1.0, mirror=False, centre=(0.0, 0.0)):
    """2x3 matrix mapping frame pixel coordinates to reference coordinates: rotation and scale
    about `centre` (in the frame), then the shift; with `mirror` the frame's x is negated first."""
    t = np.radians(rot_deg)
    r = scale * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    if mirror:
        r = r @ np.diag([-1.0, 1.0])
    c = np.asarray(centre, float)
    return np.hstack([r, (c - r @ c + [dx, dy])[:, None]])


def to_frame(matrix, xy_ref):
    """Reference positions -> frame positions (inverse of `matrix`)."""
    m3 = np.linalg.inv(np.vstack([matrix, [0, 0, 1]]))
    return xy_ref @ m3[:2, :2].T + m3[:2, 2]


def render(shape, xy, flux, sigma=1.3, bg=100.0, noise=None, rng=None, half=None):
    """Background + pixel-integrated Gaussian stars (+ Gaussian noise of sigma `noise`), float64."""
    h, w = shape
    img = np.full(shape, float(bg))
    half = half or int(np.ceil(6 * sigma)) + 1
    s2 = np.sqrt(2.0) * sigma
    for (x, y), f in zip(xy, flux):
        ix, iy = int(round(x)), int(round(y))
        x0, x1, y0, y1 = max(ix - half, 0), min(ix + half + 1, w), max(iy - half, 0), min(iy + half + 1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        gx = np.arange(x0, x1)
        gy = np.arange(y0, y1)
        px = 0.5 * (erf((gx + 0.5 - x) / s2) - erf((gx - 0.5 - x) / s2))
        py = 0.5 * (erf((gy + 0.5 - y) / s2) - erf((gy - 0.5 - y) / s2))
        img[y0:y1, x0:x1] += f * np.outer(py, px)
    if noise:
        img += (rng or np.random.default_rng(0)).normal(0, noise, shape)
    return img
