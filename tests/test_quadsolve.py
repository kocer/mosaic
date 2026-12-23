"""The built-in plate solver (core/quadsolve.py, core/quadindex.py): geometry and codes, an index
of a simulated sky (always), regional indexes built from the astrometry.net star tables into
temporary folders (skipped without them), accuracy, speed, false positives, the backend choice
and Pointing on the built-in solver."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import quadframes as qf  # noqa: E402

from mosaic.core import quadindex as qi  # noqa: E402
from mosaic.core import quadsolve, skysim  # noqa: E402
from mosaic.core import solver as solver_mod  # noqa: E402
from mosaic.core.quadsolve import QuadSolver  # noqa: E402
from mosaic.core.solver import SolveError, SolverUnavailable, default_index_dir  # noqa: E402

ASTROMETRY = default_index_dir()
HAVE_FILES = all(qi.index_files(ASTROMETRY).get(lvl) for lvl in ("5204", "5205", "5206"))
needs_files = pytest.mark.skipif(not HAVE_FILES, reason=f"no astrometry.net 5204-5206 index files in {ASTROMETRY}")

W, H = 1528, 1024


# --- codes and geometry ------------------------------------------------------------------------------
def _random_quads(rng, n):
    a = rng.uniform(-100, 100, (n, 2))
    b = a + rng.uniform(50, 100, (n, 2))
    mid, r = (a + b) / 2, np.linalg.norm(b - a, axis=1)[:, None] / 2
    ang = rng.uniform(0, 2 * np.pi, (n, 2))
    rad = r * np.sqrt(rng.uniform(0, 0.9, (n, 2)))
    c = mid + np.stack([rad[:, 0] * np.cos(ang[:, 0]), rad[:, 0] * np.sin(ang[:, 0])], 1)
    d = mid + np.stack([rad[:, 1] * np.cos(ang[:, 1]), rad[:, 1] * np.sin(ang[:, 1])], 1)
    return np.stack([a, b, c, d], axis=1)


def test_codes_are_invariant_and_canonical():
    rng = np.random.default_rng(1)
    q = _random_quads(rng, 200)
    codes, order = qi.quad_codes(q)
    assert np.all(codes[:, 0] + codes[:, 2] <= 1 + 1e-12)            # A/B symmetry removed
    assert np.all(codes[:, 0] <= codes[:, 2] + 1e-12)                 # C/D symmetry removed
    t = math.radians(37)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    moved = q @ rot.T * 3.7 + np.array([1000.0, -50.0])
    swapped = moved[:, [1, 0, 3, 2]]                                  # A<->B and C<->D
    for other in (moved, swapped):
        c2, o2 = qi.quad_codes(other)
        assert np.allclose(c2, codes, atol=1e-9)
        # the order names the same physical stars in both
        assert np.allclose(np.take_along_axis(other, o2[..., None], 1), np.take_along_axis(moved, order[..., None], 1))
    mirrored, _ = qi.quad_codes(q * np.array([-1.0, 1.0]))
    assert np.median(np.linalg.norm(mirrored - codes, axis=1)) > 0.05   # parity is NOT removed


def test_gnomonic_matches_skysim_and_inverts():
    hdr = skysim.tan_header(359.8, 88.7, 1.3, 40.0, W, H, flipped=True)
    rng = np.random.default_rng(2)
    ra = (359.8 + rng.uniform(-3, 3, 50)) % 360
    dec = np.clip(88.7 + rng.uniform(-0.5, 0.5, 50), -90, 90)
    x, y, _ = skysim.project(hdr, ra, dec)
    centre = qi.radec_to_xyz(359.8, 88.7)
    xi, eta = qi.gnomonic(qi.radec_to_xyz(ra, dec), centre)
    cd = np.array([[hdr["CD1_1"], hdr["CD1_2"]], [hdr["CD2_1"], hdr["CD2_2"]]])
    p = np.linalg.solve(cd, np.stack([xi, eta])).T + [hdr["CRPIX1"] - 1, hdr["CRPIX2"] - 1]
    assert np.allclose(p, np.stack([x, y], 1), atol=1e-6)
    back = qi.gnomonic_inverse(xi, eta, centre)
    assert np.allclose(back, qi.radec_to_xyz(ra, dec), atol=1e-12)


@pytest.mark.parametrize("ra,dec", [(0.1, 10.0), (359.9, -30.0), (180.0, 89.6), (45.0, -89.7), (120.0, 0.5)])
def test_tiles_near_cover_the_cone(ra, dec):
    tiles = qi.SkyTiles()
    rng = np.random.default_rng(3)
    radius = 2.5
    centre = qi.radec_to_xyz(ra, dec)
    v = rng.normal(size=(4000, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    # points within the cone: rotate random directions towards the centre
    pts = centre + v * math.radians(radius) * rng.uniform(0, 1, (4000, 1))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    pts = pts[pts @ centre >= math.cos(math.radians(radius))]
    near = set(tiles.near(ra, dec, radius).tolist())
    assert set(tiles.tile_of_xyz(pts).tolist()) <= near
    for t in list(near)[:50]:
        c, r = tiles.cone(t)
        a0, a1, d0, d1 = tiles.bounds(t)
        corners = qi.radec_to_xyz(np.array([a0, a1, a0, a1, (a0 + a1) / 2]), np.array([d0, d0, d1, d1, (d0 + d1) / 2]))
        assert np.all(np.degrees(np.arccos(np.clip(corners @ c, -1, 1))) <= r + 1e-9)


@pytest.mark.parametrize("dec", [20.0, 89.7, -89.9])
def test_quad_hypothesis_is_exact_even_at_the_pole(dec):
    """The WCS from 4 matched stars reproduces the true one over the whole frame; near a pole the
    similarity must be fitted about the image centre, not the quad (north turns across the field)."""
    from astropy.wcs import WCS
    hdr = skysim.tan_header(40.0, dec, 1.3, 30.0, W, H, flipped=False)
    w = WCS(hdr)
    rng = np.random.default_rng(1)
    corners = np.array([[0, 0], [W - 1, H - 1], [0, H - 1], [W - 1, 0]], float)
    corner_xyz = qi.radec_to_xyz(*w.all_pix2world(corners, 0).T)
    for _ in range(10):
        px4 = rng.uniform([50, 50], [400, 300], (4, 2)) + rng.uniform(0, 1000, 2) * [1, 0.6]
        xyz4 = qi.radec_to_xyz(*w.all_pix2world(px4, 0).T)
        hyp = quadsolve.hypothesis(px4, xyz4, True, np.array([(W - 1) / 2, (H - 1) / 2]))
        assert np.abs(hyp.sky_to_pixel(corner_xyz) - corners).max() < 0.05


def test_verification_statistic_and_shape_checks():
    """Chance matches give an unremarkable probability, many matches an astronomically small one;
    a skewed or stretched transform is not a similarity."""
    stars = quadsolve.Stars(np.random.default_rng(0).uniform(0, 1000, (200, 2)), np.ones(200), (1000, 1000), 0.6)
    v = quadsolve.Verifier(stars, catalogue=None)
    expected = 196 * 100 * math.pi * 2.0 ** 2 / 1e6           # ~0.25 chance matches
    assert v.chance_log10(1, 100, 2.0) > -1
    assert v.chance_log10(int(expected) + 2, 100, 2.0) > -3
    assert v.chance_log10(30, 100, 2.0) < -30
    assert v.chance_log10(150, 100, 2.0) < -100
    rot = np.array([[math.cos(0.3), -math.sin(0.3)], [math.sin(0.3), math.cos(0.3)]]) * 1e-4
    assert quadsolve.is_similarity(rot) and quadsolve.is_similarity(rot @ np.diag([-1.0, 1.0]))
    assert not quadsolve.is_similarity(rot @ np.diag([1.0, 1.05]))
    assert not quadsolve.is_similarity(rot @ np.array([[1.0, 0.05], [0.0, 1.0]]))
    tol = quadsolve.code_tolerance(np.array([50.0, 300.0, 3000.0]), 0.6)
    assert tol[0] == pytest.approx(0.010) and tol[1] < tol[0] and tol[2] == pytest.approx(0.003)


# --- an index of a simulated sky (no astrometry.net files needed) ------------------------------------
SIM_CENTRE = (150.0, 30.0)


def simulated_sky(ra0, dec0, radius, density=500.0, seed=5):
    """Uniform random stars; rho = density * brightness quantile (smaller = brighter)."""
    rng = np.random.default_rng(seed)
    n = int(density * 2 * math.pi * (1 - math.cos(math.radians(radius))) * (180 / math.pi) ** 2)
    z = rng.uniform(math.cos(math.radians(radius)), 1, n)
    phi = rng.uniform(0, 2 * math.pi, n)
    local = np.stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z], 1)
    c = qi.radec_to_xyz(ra0, dec0)
    east, north = qi.tangent_basis(c)
    xyz = local[:, :1] * east + local[:, 1:2] * north + local[:, 2:] * c
    ra, dec = qi.xyz_to_radec(xyz)
    u = rng.uniform(0, 1, n)
    return ra, dec, density * u


@pytest.fixture(scope="module")
def sim_index(tmp_path_factory):
    ra, dec, rho = simulated_sky(*SIM_CENTRE, 4.0)
    out = tmp_path_factory.mktemp("quadindex-sim")
    rep = qi.build_index_from_stars(out, ra, dec, rho, bands=(1, 2, 3, 4, 5), regions=[(*SIM_CENTRE, 4.0)])
    return out, (ra, dec, rho), rep


def sim_frame(stars, ra, dec, scale, pa, flipped=False, seed=1, **kw):
    s_ra, s_dec, rho = stars
    tier = 2.0 * (1.0 - rho / max(float(np.max(rho, initial=0)), 1e-9))   # brighter for small rho
    return qf.render((s_ra, s_dec, tier), ra, dec, scale, pa, W, H, flipped=flipped, seed=seed, **kw)


@pytest.mark.parametrize("flipped", [False, True])
def test_simulated_sky_solves(sim_index, flipped):
    out, stars, rep = sim_index
    assert rep.stars > 10000 and rep.quads[1] > 1000
    ra, dec = SIM_CENTRE[0] + 0.7, SIM_CENTRE[1] - 0.5
    fr = sim_frame(stars, ra, dec, 1.3, 123.0, flipped, missing=0.1, fakes=0.2, hot_pixels=30)
    s = QuadSolver(out)
    sol = s.solve(fr.image, scale_arcsec=1.3, ra=ra + 0.5, dec=dec, radius_deg=2.0)
    c, sc, r = qf.errors(sol, fr)
    assert c < 2.0 and abs(sc) < 0.003 and abs(r) < 0.1
    assert sol.flipped is flipped and sol.solver == "builtin"
    sol = s.solve(fr.image)                                                # blind
    assert qf.errors(sol, fr)[0] < 2.0


def test_simulated_sky_outside_index_fails_cleanly(sim_index):
    out, stars, _ = sim_index
    fr = sim_frame(stars, *SIM_CENTRE, 1.3, 10.0)
    other = QuadSolver(out)
    with pytest.raises(SolveError):                     # hint far from the indexed region
        other.solve(fr.image, scale_arcsec=1.3, ra=SIM_CENTRE[0] + 40, dec=SIM_CENTRE[1], radius_deg=3)


def test_noise_never_solves_on_simulated_index(sim_index):
    out, _, _ = sim_index
    s = QuadSolver(out)
    rng = np.random.default_rng(0)
    for seed in range(3):
        img = (1000 + rng.normal(0, 10, (H, W))).astype(np.uint16)
        with pytest.raises(SolveError):
            s.solve(img, timeout_s=20)
    # random "stars" (no sky behind them) do get quads and candidates: none may pass verification
    for seed in range(3):
        with pytest.raises(SolveError):
            s.solve(qf.random_star_frame(seed=seed), timeout_s=20)


def test_cancel_and_unavailable(sim_index, tmp_path):
    import threading
    out, stars, _ = sim_index
    fr = sim_frame(stars, *SIM_CENTRE, 1.3, 0.0)
    ev = threading.Event()
    ev.set()
    with pytest.raises(SolveError, match="cancelled"):
        QuadSolver(out).solve(fr.image, cancel=ev)
    missing = QuadSolver(tmp_path / "nothing")
    assert not missing.available() and "build" in missing.why_unavailable()
    with pytest.raises(SolverUnavailable):
        missing.solve(fr.image)


# --- backend choice ----------------------------------------------------------------------------------
class _Fake:
    def __init__(self, name, ok=True, available=True):
        self.name, self.ok, self._available, self.calls, self.index_dir = name, ok, available, [], Path("/x")

    def available(self):
        return self._available

    def why_unavailable(self):
        return "" if self._available else f"{self.name} missing"

    def solve(self, image, timeout_s=60.0, cancel=None, **kw):
        self.calls.append(timeout_s)
        if not self.ok:
            raise SolveError(f"{self.name} failed")
        sol = solver_mod.solution_from_header(skysim.tan_header(10, 20, 1.0, 0.0, 100, 80), (80, 100))
        sol.solver = self.name
        return sol


def test_chain_solver_falls_back_and_shares_the_time():
    a, b = _Fake("builtin", ok=False), _Fake("astrometry.net")
    sol = solver_mod.ChainSolver([a, b]).solve(np.zeros((8, 8)), timeout_s=60)
    assert sol.solver == "astrometry.net"
    assert a.calls[0] == pytest.approx(30, abs=1) and b.calls[0] > 29
    c = solver_mod.ChainSolver([_Fake("builtin", available=False), _Fake("astrometry.net")])
    assert c.available() and c.solve(np.zeros((8, 8))).solver == "astrometry.net"
    with pytest.raises(SolveError, match="builtin failed.*astrometry.net failed"):
        solver_mod.ChainSolver([_Fake("builtin", ok=False), _Fake("astrometry.net", ok=False)]).solve(np.zeros((8, 8)))
    with pytest.raises(SolverUnavailable):
        solver_mod.ChainSolver([_Fake("a", available=False), _Fake("b", available=False)]).solve(np.zeros((8, 8)))


def test_backend_settings_and_selectable_solver(tmp_path, sim_index):
    p = tmp_path / "solver.json"
    assert solver_mod.load_backend(p) == solver_mod.DEFAULT_BACKEND
    solver_mod.save_backend("builtin", p)
    assert solver_mod.load_backend(p) == "builtin"
    with pytest.raises(ValueError):
        solver_mod.save_backend("magic", p)
    p.write_text("{broken")
    assert solver_mod.load_backend(p) == solver_mod.DEFAULT_BACKEND
    out, stars, _ = sim_index
    sel = solver_mod.SelectableSolver("builtin", quadindex_dir=out)
    assert sel.name == "builtin" and sel.available()
    fr = sim_frame(stars, *SIM_CENTRE, 1.3, 50.0)
    assert sel.solve(fr.image, scale_arcsec=1.3).solver == "builtin"
    sel.set_backend("builtin then astrometry.net")
    assert sel.name == "builtin then astrometry.net"
    assert sel.solve(fr.image, scale_arcsec=1.3).solver == "builtin"
    sel.set_backend("astrometry.net")
    assert isinstance(sel.current, solver_mod.AstrometryNet)
    assert sel.index_dir == sel.current.index_dir


# --- regional indexes from the astrometry.net star tables --------------------------------------------
M42 = (83.95, -5.25)
POLE = (40.0, 89.2)
RA0 = (0.15, 25.0)
OTHER = (210.0, 40.0)                      # a region of its own, for wrong-hint tests
REGIONS = [(*M42, 2.5), (*POLE, 2.0), (*RA0, 2.0), (*OTHER, 2.0)]


@pytest.fixture(scope="module")
def real_index(tmp_path_factory):
    if not HAVE_FILES:
        pytest.skip("no astrometry.net index files")
    out = tmp_path_factory.mktemp("quadindex")
    t0 = time.monotonic()
    rc = quadsolve.main(["build", "--out", str(out), "--astrometry", str(ASTROMETRY), "--workers", "4"]
                        + [a for r in REGIONS for a in ("--region", *map(str, r))])
    assert rc == 0
    print(f"regional index: {time.monotonic() - t0:.1f} s")
    return out


@pytest.fixture(scope="module")
def solver(real_index):
    return QuadSolver(real_index)


def _frame(centre, scale, pa, flipped=False, seed=1, w=W, h=H, **kw):
    stars = qf.index_stars(*centre, qf.field_radius(scale, w, h) + 0.1)
    return qf.render(stars, *centre, scale, pa, w, h, flipped=flipped, seed=seed, **kw)


def _check(sol, fr):
    c, s, r = qf.errors(sol, fr)
    assert c < 2.0, f"centre off by {c:.2f}\""
    assert abs(s) < 0.003, f"scale off by {s * 100:.3f}%"
    assert abs(r) < 0.1, f"rotation off by {r:.3f} deg"
    assert sol.flipped is fr.flipped


@needs_files
def test_index_meta_and_info(real_index, capsys):
    meta = qi.QuadIndex(real_index).meta
    assert meta["format"] == qi.FORMAT_VERSION and meta["regions"] and meta["stars"] > 5000
    assert all(n > 0 for n in meta["quads"].values())
    assert all(s.startswith("index-") for s in meta["sources"])
    assert quadsolve.main(["info", "--out", str(real_index)]) == 0
    assert '"stars"' in capsys.readouterr().out
    with pytest.raises(ValueError):
        qi.build_index(ASTROMETRY / "sub", ASTROMETRY, regions=[(*M42, 0.1)])    # never into the source


CASES = [  # centre, scale "/px, rotation, flipped, frame options
    (M42, 1.32, 30.0, False, {}),
    (M42, 0.66, 271.5, True, dict(missing=0.15, fakes=0.2, hot_pixels=50)),
    (M42, 2.6, 135.0, False, dict(fakes=0.2, saturate=3, noise=25)),
    (POLE, 1.0, 200.0, True, dict(missing=0.1, fakes=0.2)),
    (RA0, 1.3, 85.0, False, dict(missing=0.1, fakes=0.2, hot_pixels=20)),
    ((359.95, 25.1), 0.9, 10.0, True, dict(fakes=0.2)),
]


@needs_files
@pytest.mark.parametrize("hints", ["position+scale", "scale", "blind"])
@pytest.mark.parametrize("case", range(len(CASES)))
def test_regional_accuracy_and_speed(solver, case, hints):
    centre, scale, pa, flipped, opts = CASES[case]
    fr = _frame(centre, scale, pa, flipped, seed=case, **opts)
    kw = {}
    if hints != "blind":
        kw["scale_arcsec"] = scale * 1.05                      # a slightly wrong focal length
    if hints == "position+scale":
        kw.update(ra=(centre[0] + 0.3) % 360, dec=min(89.9, centre[1] - 0.2), radius_deg=2.0)
    t0 = time.monotonic()
    sol = solver.solve(fr.image, **kw)
    dt = time.monotonic() - t0
    _check(sol, fr)
    if hints == "position+scale":
        assert dt < 2.0, f"hinted solve took {dt:.2f} s"


@needs_files
def test_full_resolution_frame_and_fits_path(solver, tmp_path):
    from qhy178.io import write_fits
    fr = _frame(M42, 0.66, 300.0, False, w=3056, h=2048, fakes=0.2)
    t0 = time.monotonic()
    sol = solver.solve(fr.image, scale_arcsec=0.66, ra=M42[0], dec=M42[1], radius_deg=3)
    assert time.monotonic() - t0 < 2.0
    _check(sol, fr)
    assert sol.shape == (2048, 3056)
    path = tmp_path / "frame.fits"
    write_fits(path, fr.image)
    _check(solver.solve(str(path), scale_arcsec=0.66), fr)


@needs_files
def test_wrong_region_hint_gives_no_false_solution(solver):
    """A frame of one indexed region, hinted at another indexed region: no solution at all."""
    for i, (centre, hint) in enumerate([(M42, OTHER), (OTHER, M42), (RA0, POLE)]):
        fr = _frame(centre, 1.3, 40.0 * i, seed=10 + i, fakes=0.2)
        with pytest.raises(SolveError):
            solver.solve(fr.image, scale_arcsec=1.3, ra=hint[0], dec=hint[1], radius_deg=2.0, timeout_s=20)
        with pytest.raises(SolveError):
            solver.solve(fr.image, ra=hint[0], dec=hint[1], radius_deg=2.0, timeout_s=20)


@needs_files
def test_unindexed_sky_and_noise_give_no_false_solution(solver):
    fr = _frame((300.0, -40.0), 1.3, 0.0, fakes=0.2)            # not in the regional index
    with pytest.raises(SolveError):
        solver.solve(fr.image, timeout_s=30)
    rng = np.random.default_rng(9)
    img = (1000 + rng.normal(0, 10, (H, W))).astype(np.uint16)
    with pytest.raises(SolveError):
        solver.solve(img, timeout_s=30)


# --- Pointing on the built-in solver ------------------------------------------------------------------
@needs_files
def test_pointing_centres_with_the_builtin_solver(real_index):
    import shutil
    if not shutil.which("query-starkd"):
        pytest.skip("query-starkd missing (sky simulator)")
    from test_pointing import M42 as M42_TARGET, Rig
    rig = Rig(solver_mod.SelectableSolver("builtin", quadindex_dir=real_index))
    try:
        r = rig.pointing.center(*M42_TARGET, tolerance_arcsec=30, max_iterations=5, exposure_s=0.2)
        assert r.success, r.message
        assert r.solved.solution.solver == "builtin"
        assert rig.true_offset_arcsec(*M42_TARGET) < 40
    finally:
        rig.close()
