"""Registration: known transforms of synthetic star fields are recovered; mirrored frames and
frames with too few stars are refused with a reason; warping keeps a coverage mask."""
import numpy as np
import pytest

from mosaic.core import registration as reg
from starfield import frame_matrix, render, stars_in_ref, to_frame

SHAPE = (600, 800)
CENTRE = (400.0, 300.0)


@pytest.fixture(scope="module")
def field():
    rng = np.random.default_rng(11)
    xy, flux = stars_in_ref(rng, 110, SHAPE)
    ref_img = render(SHAPE, xy, flux, noise=5.0, rng=rng)
    return dict(rng=rng, xy=xy, flux=flux, ref=reg.detect_stars(ref_img))


def corner_error(m_est, m_true):
    """Largest distance between the two transforms over the frame's corners (px)."""
    h, w = SHAPE
    c = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    return float(np.max(np.linalg.norm(reg.apply(m_est, c) - reg.apply(m_true, c), axis=1)))


def test_centroids_are_sub_pixel(field):
    from scipy.spatial import cKDTree
    tree = cKDTree(field["xy"])
    d, j = tree.query(field["ref"].xy)
    isolated = tree.query(field["xy"], k=2)[0][:, 1] > 10      # no other star within 10 px (blends excluded)
    assert len(field["ref"]) >= 100
    d = d[isolated[j]]
    assert len(d) >= 90 and np.all(d < 0.1)
    assert np.sqrt(np.mean(d * d)) < 0.03


@pytest.mark.parametrize("case", [
    dict(dx=13.37, dy=-8.21),
    dict(dx=-41.6, dy=27.9, rot_deg=33.3),
    dict(dx=2.5, dy=-1.25, rot_deg=180.0),
    dict(dx=-6.0, dy=4.4, rot_deg=-97.5, scale=1.012),
    dict(dx=0.3, dy=0.7, rot_deg=0.25, scale=0.991),
])
def test_recovers_known_transforms(field, case):
    m = frame_matrix(centre=CENTRE, **case)
    img = render(SHAPE, to_frame(m, field["xy"]), field["flux"], noise=5.0, rng=field["rng"])
    r = reg.register(reg.detect_stars(img), field["ref"])
    assert r.ok, r.reason
    dx, dy, rot, scale, mirrored = reg.describe(m)
    assert abs(r.dx - dx) < 0.05 and abs(r.dy - dy) < 0.05
    assert abs((r.rotation_deg - rot + 180) % 360 - 180) < 0.01
    assert abs(r.scale - scale) < 1e-4
    assert not r.mirrored
    assert corner_error(r.matrix, m) < 0.05
    assert r.matched >= 60 and r.rms_px < 0.1


def test_mirrored_frame_refused_unless_flagged(field):
    m = frame_matrix(dx=4.0, dy=-3.0, rot_deg=12.0, mirror=True, centre=CENTRE)
    stars = reg.detect_stars(render(SHAPE, to_frame(m, field["xy"]), field["flux"], noise=5.0, rng=field["rng"]))
    r = reg.register(stars, field["ref"])
    assert not r.ok and "mirrored" in r.reason and r.matrix is None
    r = reg.register(stars, field["ref"], reg.RegistrationOptions(mirror=True))
    assert r.ok and r.mirrored, r.reason
    assert corner_error(r.matrix, m) < 0.05


def test_affine_model(field):
    m = frame_matrix(dx=5.0, dy=-2.0, rot_deg=3.0, centre=CENTRE)
    m[:, :2] = m[:, :2] @ np.array([[1.0, 0.004], [0.0, 0.998]])     # a little shear
    stars = reg.detect_stars(render(SHAPE, to_frame(m, field["xy"]), field["flux"], noise=5.0, rng=field["rng"]))
    sim = reg.register(stars, field["ref"])
    aff = reg.register(stars, field["ref"], reg.RegistrationOptions(model="affine"))
    assert aff.ok and aff.model == "affine"
    assert corner_error(aff.matrix, m) < 0.05
    assert not sim.ok or sim.rms_px > 5 * aff.rms_px       # the similarity cannot follow the shear


def test_too_few_stars_refused(field):
    rng = np.random.default_rng(5)
    xy, flux = stars_in_ref(rng, 4, SHAPE)
    stars = reg.detect_stars(render(SHAPE, xy, flux, noise=5.0, rng=rng))
    r = reg.register(stars, field["ref"])
    assert not r.ok and r.reason.startswith("too few stars") and r.stars == len(stars)
    empty = reg.detect_stars(np.random.default_rng(1).normal(100, 5, SHAPE))
    assert not reg.register(field["ref"], empty).ok


def test_unrelated_field_refused(field):
    rng = np.random.default_rng(99)
    xy, flux = stars_in_ref(rng, 110, SHAPE)
    r = reg.register(reg.detect_stars(render(SHAPE, xy, flux, noise=5.0, rng=rng)), field["ref"])
    assert not r.ok and r.reason


@pytest.mark.parametrize("interpolation", ["lanczos4", "cubic"])
def test_warp_onto_reference_with_coverage(field, interpolation):
    m = frame_matrix(dx=10.5, dy=-20.25, rot_deg=0.0)
    truth_ref = render(SHAPE, field["xy"], field["flux"])
    frame = render(SHAPE, to_frame(m, field["xy"]), field["flux"])
    out, cov = reg.warp(frame, m, SHAPE, interpolation)
    assert out.dtype == np.float32 and cov.dtype == bool
    # reference x < 10 and y >= 600 - 20.25 - 0.5 come from outside the frame
    assert not cov[:, :10].any() and cov[:-21, 11:].all() and not cov[-20:, :].any()
    inner = cov.copy()
    inner[:, :16] = inner[-26:, :] = False             # away from the replicated edge
    peak = field["flux"].max() / (2 * np.pi * 1.3 ** 2)
    assert np.max(np.abs(out - truth_ref)[inner]) < 0.03 * peak
    assert np.all(np.isfinite(out))
    with pytest.raises(reg.RegistrationError):
        reg.warp(frame, m, SHAPE, "nearest-ish")
