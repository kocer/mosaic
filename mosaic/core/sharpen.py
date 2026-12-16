"""Sharpening of planetary stacks: a-trous wavelets (Registax-style layers) and Richardson-Lucy
deconvolution with a Gaussian PSF; export to float32 FITS and 16-bit PNG/TIFF.

Wavelets: the "a trous" (with holes) transform with the B3-spline kernel [1, 4, 6, 4, 1] / 16,
dilated by 2^j at scale j (Starck & Murtagh): c_0 = image, c_j = c_{j-1} * h_j, layer
w_j = c_{j-1} - c_j, and image = c_n + sum(w_j) exactly. Layer 1 holds detail of ~1-2 px,
layer j of ~2^j px. Sharpening scales each layer by its gain (1: unchanged) after an
optional soft threshold of `denoise` x the layer's noise,
estimated as MAD / 0.6745 of the layer (robust: most of a planetary frame is sky).

Richardson-Lucy: est <- est * (G * (obs / (G * est))) with G a Gaussian of `rl_sigma` px,
on the image shifted to be positive; `rl_iterations` 0 switches it off. It runs before the
wavelets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import cv2
import numpy as np

LAYERS = 6
B3 = np.array([1, 4, 6, 4, 1], np.float32) / 16.0


def _kernel(j):
    step = 1 << j
    k = np.zeros(4 * step + 1, np.float32)
    k[::step] = B3
    return k


def atrous(img, n=LAYERS):
    """(layers [w_1..w_n], residual c_n); sum(layers) + residual == img."""
    c = np.asarray(img, np.float32)
    layers = []
    for j in range(n):
        k = _kernel(j)
        s = cv2.sepFilter2D(c, cv2.CV_32F, k, k, borderType=cv2.BORDER_REFLECT)
        layers.append(c - s)
        c = s
    return layers, c


def layer_noise(w):
    """Robust noise of a wavelet layer: MAD / 0.6745 (Gaussian sigma)."""
    sample = w[::2, ::2] if w.size > 250000 else w
    return float(np.median(np.abs(sample - np.median(sample)))) / 0.6745


def soft_threshold(w, t):
    return np.sign(w) * np.maximum(np.abs(w) - t, 0.0)


@dataclass
class SharpenSettings:
    gains: List[float] = field(default_factory=lambda: [1.0] * LAYERS)
    denoise: List[float] = field(default_factory=lambda: [0.0] * LAYERS)     # x layer noise
    rl_iterations: int = 0
    rl_sigma: float = 1.5

    def validate(self):
        if len(self.gains) != len(self.denoise) or not 1 <= len(self.gains) <= 8:
            raise ValueError("gains and denoise need one value per layer (1..8 layers)")
        if any(g < 0 or g > 100 for g in self.gains):
            raise ValueError("wavelet gains must be within 0..100")
        if any(d < 0 for d in self.denoise):
            raise ValueError("denoise must be >= 0")
        if self.rl_iterations < 0 or self.rl_iterations > 500:
            raise ValueError("Richardson-Lucy iterations must be 0..500")
        if self.rl_iterations and not 0.3 <= self.rl_sigma <= 20:
            raise ValueError("the Richardson-Lucy PSF sigma must be 0.3..20 px")
        return self

    @property
    def identity(self):
        return self.rl_iterations == 0 and all(g == 1.0 for g in self.gains) and not any(self.denoise)

    def describe(self):
        parts = []
        if self.rl_iterations:
            parts.append(f"RL {self.rl_iterations} it sigma {self.rl_sigma:g}")
        if any(g != 1.0 for g in self.gains) or any(self.denoise):
            parts.append("wavelets " + " ".join(f"{g:g}" + (f"/{d:g}" if d else "")
                                                for g, d in zip(self.gains, self.denoise)))
        return ", ".join(parts) or "none"


def wavelet_sharpen(img, gains, denoise=None):
    layers, out = atrous(img, len(gains))
    out = out.copy()
    for j, (w, g) in enumerate(zip(layers, gains)):
        d = denoise[j] if denoise else 0.0
        if d > 0:
            w = soft_threshold(w, d * layer_noise(w))
        out += np.float32(g) * w
    return out


def richardson_lucy(img, sigma, iterations, eps=1e-6):
    """Richardson-Lucy deconvolution with a Gaussian PSF (sigma px)."""
    obs = np.asarray(img, np.float32)
    floor = float(obs.min())
    x = obs - floor + 1.0                     # strictly positive, as RL needs
    est = x.copy()
    for _ in range(int(iterations)):
        conv = cv2.GaussianBlur(est, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        est *= cv2.GaussianBlur(x / np.maximum(conv, eps), (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    return est + floor - 1.0


def sharpen(img, settings: SharpenSettings):
    s = settings.validate()
    out = np.asarray(img, np.float32)
    if s.rl_iterations:
        out = richardson_lucy(out, s.rl_sigma, s.rl_iterations)
    if any(g != 1.0 for g in s.gains) or any(s.denoise):
        out = wavelet_sharpen(out, s.gains, s.denoise)
    return out.astype(np.float32)


def display_range(img, low_pct=0.5, high_pct=99.99):
    """Black point (sky, `low_pct` percentile) and white point for a linear 16-bit export."""
    sample = img[::2, ::2] if img.size > 1_000_000 else img
    lo, hi = (float(v) for v in np.percentile(sample[np.isfinite(sample)], [low_pct, high_pct]))
    return lo, hi if hi > lo else lo + 1.0


def to_uint16(img, lo=None, hi=None):
    if lo is None or hi is None:
        lo, hi = display_range(img)
    x = (np.nan_to_num(np.asarray(img, np.float64), nan=lo) - lo) / (hi - lo)
    return np.round(np.clip(x, 0, 1) * 65535).astype(np.uint16)


def save(img, path, header=None):
    """By suffix: .fits/.fit/.fts float32 (with `header`), .png/.tif/.tiff 16-bit linear between the
    sky and the 99.99th percentile. Returns the path."""
    path = Path(path)
    ext = path.suffix.lower()
    path.parent.mkdir(parents=True, exist_ok=True)
    if ext in (".fits", ".fit", ".fts"):
        from qhy178.io import write_fits
        tmp = path.with_suffix(".part")
        write_fits(tmp, np.asarray(img, np.float32), header or {})
        tmp.replace(path)
    elif ext in (".png", ".tif", ".tiff"):
        if not cv2.imwrite(str(path), to_uint16(img)):
            raise OSError(f"cannot write {path}")
    else:
        raise ValueError("save as .fits, .png or .tif")
    return path
