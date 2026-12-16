"""Synthetic mosaic panels for the assembly tests: one sky of stars at known positions, rendered
into overlapping panels through known TAN (one with SIP) WCSs of different rotations and slightly
different scales, each with its own gain, background offset and noise."""
import math
from dataclasses import dataclass

import numpy as np

from mosaic.core.assembly import make_wcs, tan_header
from starfield import render

CENTRE = (150.0, 30.0)


@dataclass
class PanelSpec:
    dxi: float              # panel centre, standard coordinates about CENTRE (deg, east)
    deta: float             # (deg, north)
    rotation: float         # PA of +y (deg)
    scale: float            # arcsec / px
    gain: float
    offset: float
    sip: bool = False


SPECS = (PanelSpec(+0.115, +0.085, 3.0, 2.00, 1.00, 100.0),
         PanelSpec(-0.115, +0.085, 8.0, 2.03, 1.15, 180.0, sip=True),
         PanelSpec(+0.115, -0.085, 356.0, 1.97, 0.90, 60.0),
         PanelSpec(-0.115, -0.085, 183.0, 2.01, 1.05, 140.0))
SHAPE = (480, 640)
SKY = 300.0                 # background (ADU per pixel of 2"/px at gain 1)
NOISE = 4.0
PSF_SIGMA = 1.4             # px


def offset_radec(dxi, deta, centre=CENTRE):
    """(ra, dec) of standard coordinates (deg) about `centre`."""
    w = make_wcs(tan_header(centre[0], centre[1], 3600.0, 0.0))     # 1 deg per pixel, north up, east left
    ra, dec = w.wcs_pix2world([[-dxi, deta]], 0)[0]
    return float(ra), float(dec)


def panel_header(spec, shape=SHAPE):
    h, w = shape
    ra, dec = offset_radec(spec.dxi, spec.deta)
    hdr = tan_header(ra, dec, spec.scale, spec.rotation, crpix=((w + 1) / 2, (h + 1) / 2))
    if spec.sip:
        hdr.update({"CTYPE1": "RA---TAN-SIP", "CTYPE2": "DEC--TAN-SIP", "A_ORDER": 2, "B_ORDER": 2,
                    "A_2_0": 1.5e-6, "A_1_1": -1.0e-6, "A_0_2": 0.8e-6, "B_2_0": -0.7e-6, "B_1_1": 1.2e-6,
                    "B_0_2": -1.4e-6})
    return hdr


def sky_stars(n=500, seed=11, extent=(0.36, 0.28)):
    """(n, 2) ra/dec and fluxes (ADU at gain 1) of random stars over the mosaic."""
    rng = np.random.default_rng(seed)
    xi = rng.uniform(-extent[0], extent[0], n)
    eta = rng.uniform(-extent[1], extent[1], n)
    w = make_wcs(tan_header(CENTRE[0], CENTRE[1], 3600.0, 0.0))
    radec = w.wcs_pix2world(np.stack([-xi, eta], 1), 0)
    flux = 10 ** rng.uniform(math.log10(3e3), math.log10(1.5e5), n)
    return radec, flux


def render_panel(spec, radec, flux, seed, shape=SHAPE, nan_border=0):
    """float32 panel image and its WCS header (values in ADU)."""
    hdr = panel_header(spec, shape)
    xy = make_wcs(hdr).all_world2pix(radec, 0)
    sky = SKY * (spec.scale / 2.0) ** 2           # per-pixel sky grows with the pixel area
    img = render(shape, xy, flux, sigma=PSF_SIGMA, bg=sky)
    rng = np.random.default_rng(seed)
    img = spec.gain * img + spec.offset + rng.normal(0, NOISE, shape)
    img = img.astype(np.float32)
    if nan_border:
        img[:nan_border] = np.nan                  # a stack edge that no frame covered
    return img, hdr


def write_panels(folder, specs=SPECS, shape=SHAPE, with_wcs=None, nan_border=0, n_stars=500):
    """Write the panels as float32 FITS; returns (paths, star ra/dec, fluxes)."""
    from qhy178.io import write_fits
    radec, flux = sky_stars(n_stars)
    paths = []
    for i, spec in enumerate(specs):
        img, hdr = render_panel(spec, radec, flux, seed=100 + i, shape=shape, nan_border=nan_border)
        p = folder / f"panel_{i + 1}.fits"
        cards = {"OBJECT": "TEST", "IMAGETYP": "Light Frame"}
        if with_wcs is None or with_wcs[i]:
            cards.update(hdr)
        write_fits(p, img, cards)
        paths.append(p)
    return paths, radec, flux
