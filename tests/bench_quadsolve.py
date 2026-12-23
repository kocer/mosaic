"""Head-to-head benchmark: the built-in solver (core/quadsolve.py) against astrometry.net
(solver.AstrometryNet) on the same synthetic frames: success, accuracy and time per hint mode.
Not a test (pytest does not collect bench_*); needs the astrometry.net index files and a
built-in index (by default the all-sky one in $MOSAIC_QUADINDEX_DIR).

    python tests/bench_quadsolve.py [--quadindex DIR] [--frames N] [--modes hinted,scale,blind]
                                    [--solvers builtin,astrometry.net] [--json out.json]
    python tests/bench_quadsolve.py --false-positives N [--solvers ...]

A solution counts as correct when its centre is within 10" of the truth (the accuracy columns
then show the real errors; the targets are 2", 0.3%, 0.1 deg); any other solution is FALSE.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import quadframes as qf  # noqa: E402

from mosaic.core import quadindex as qi  # noqa: E402
from mosaic.core.quadsolve import QuadSolver  # noqa: E402
from mosaic.core.solver import AstrometryNet, SolveError  # noqa: E402


def frame_specs(n, seed=11):
    """n frame descriptions: fixed hard cases (RA 0/360, both poles, M42) then random sky."""
    rng = np.random.default_rng(seed)
    fixed = [(83.95, -5.25), (359.93, 12.0), (0.08, -33.0), (25.0, 89.4), (200.0, -89.3), (210.0, 40.0)]
    specs = []
    for i in range(n):
        if i < len(fixed):
            ra, dec = fixed[i]
        else:
            ra, dec = rng.uniform(0, 360), math.degrees(math.asin(rng.uniform(-1, 1)))
        scale = [0.66, 1.32, 2.6][i % 3]
        full = i % 5 == 4                      # every 5th frame at full resolution (3056 x 2048)
        specs.append(dict(ra=float(ra), dec=float(dec), scale=scale / 2 if full else scale,
                          rotation=float(rng.uniform(0, 360)), flipped=bool(rng.random() < 0.5),
                          w=3056 if full else 1528, h=2048 if full else 1024, seed=i,
                          missing=0.1, fakes=0.2, hot_pixels=30, saturate=2))
    return specs


def render(spec, source="index"):
    """The frame of a spec; source "skysim": star positions as query-starkd prints them (rounded
    to 6 digits: up to ~2" off, like an old catalogue epoch), "index": exact."""
    radius = qf.field_radius(spec["scale"], spec["w"], spec["h"]) + 0.1
    stars = qf.skysim_stars(spec["ra"], spec["dec"], radius) if source == "skysim" else \
        qf.index_stars(spec["ra"], spec["dec"], radius)
    return qf.render(stars, spec["ra"], spec["dec"], spec["scale"], spec["rotation"], spec["w"], spec["h"],
                     flipped=spec["flipped"], seed=spec["seed"], missing=spec["missing"], fakes=spec["fakes"],
                     hot_pixels=spec["hot_pixels"], saturate=spec["saturate"])


def hints(mode, spec, rng):
    if mode == "blind":
        return {}
    kw = {"scale_arcsec": spec["scale"] * rng.uniform(0.92, 1.08)}       # focal length known to ~8%
    if mode == "hinted":
        # a mount that is off by up to 1 deg
        off = rng.uniform(0, 1.0)
        ang = rng.uniform(0, 2 * math.pi)
        dec = float(np.clip(spec["dec"] + off * math.sin(ang), -90, 90))
        ra = (spec["ra"] + off * math.cos(ang) / max(0.05, math.cos(math.radians(spec["dec"])))) % 360
        kw.update(ra=ra, dec=dec, radius_deg=3.0)
    return kw


def run_one(solver, frame, kw, timeout_s):
    t0 = time.monotonic()
    try:
        sol = solver.solve(frame.image, timeout_s=timeout_s, **kw)
    except SolveError as e:
        return dict(status="fail", time=time.monotonic() - t0, message=str(e)[:120])
    c, s, r = qf.errors(sol, frame)
    status = "ok" if c < 10 else "FALSE"
    return dict(status=status, time=time.monotonic() - t0, centre=c, scale=s, rotation=r,
                parity=sol.flipped == frame.flipped)


def summarise(results):
    rows = []
    keys = sorted({(r["solver"], r["mode"]) for r in results}, key=lambda k: (k[1], k[0]))
    for solver, mode in keys:
        rs = [r for r in results if r["solver"] == solver and r["mode"] == mode]
        ok = [r for r in rs if r["status"] == "ok"]
        false = sum(r["status"] == "FALSE" for r in rs)
        times = np.array([r["time"] for r in ok]) if ok else np.array([np.nan])
        cen = np.array([r["centre"] for r in ok]) if ok else np.array([np.nan])
        sc = np.array([abs(r["scale"]) * 100 for r in ok]) if ok else np.array([np.nan])
        rot = np.array([abs(r["rotation"]) for r in ok]) if ok else np.array([np.nan])
        rows.append(f"| {mode} | {solver} | {len(ok)}/{len(rs)} | {false} | {np.median(cen):.2f} / {np.max(cen):.2f} | "
                    f"{np.max(sc):.4f} | {np.max(rot):.4f} | {np.median(times):.2f} / {np.max(times):.2f} |")
    head = ("| hints | solver | solved | false | centre err \" (median / max) | scale err % (max) | "
            "rotation err deg (max) | time s (median / max) |\n|---|---|---|---|---|---|---|---|")
    return head + "\n" + "\n".join(rows)


def false_positive_trials(solvers, n, timeout_s, seed=21):
    """Frames that must NOT solve: noise, random star fields (blind), and real sky frames hinted
    at a region at least 20 deg away (with and without the scale). Prints one line per trial and
    a summary; returns the number of false solutions."""
    import re
    rng = np.random.default_rng(seed)
    trials = []
    for i in range(n):
        trials.append(("noise", (1000 + rng.normal(0, 10, (1024, 1528))).astype(np.uint16), {}))
        trials.append(("random stars", qf.random_star_frame(n=int(rng.integers(40, 250)), seed=100 + i), {}))
        ra, dec = rng.uniform(0, 360), math.degrees(math.asin(rng.uniform(-1, 1)))
        scale = float(rng.choice([0.66, 1.32, 2.6]))
        fr = qf.render(qf.index_stars(ra, dec, qf.field_radius(scale, 1528, 1024) + 0.1), ra, dec, scale,
                       rng.uniform(0, 360), 1528, 1024, flipped=bool(rng.random() < 0.5), seed=i, fakes=0.2)
        while True:
            hra, hdec = rng.uniform(0, 360), math.degrees(math.asin(rng.uniform(-1, 1)))
            if qi.radec_to_xyz(ra, dec) @ qi.radec_to_xyz(hra, hdec) < math.cos(math.radians(20)):
                break
        trials.append(("wrong hint + scale", fr.image, dict(ra=hra, dec=hdec, radius_deg=5.0, scale_arcsec=scale)))
        trials.append(("wrong hint", fr.image, dict(ra=hra, dec=hdec, radius_deg=5.0)))
    false = {name: 0 for name in solvers}
    stats = {}
    for kind, img, kw in trials:
        for name, s in solvers.items():
            t0 = time.monotonic()
            try:
                sol = s.solve(img, timeout_s=timeout_s, **kw)
                false[name] += 1
                outcome, hyp = f"FALSE {sol.describe()}", None
            except SolveError as e:
                m = re.search(r"(\d+) hypotheses", str(e))
                hyp = int(m.group(1)) if m else None
                outcome = "rejected" + (" (timeout)" if "within" in str(e) else "")
            dt = time.monotonic() - t0
            st = stats.setdefault((kind, name), dict(n=0, hyp=0, time=0.0, false=0))
            st["n"] += 1
            st["hyp"] += hyp or 0
            st["time"] += dt
            st["false"] += outcome.startswith("FALSE")
            print(f"{kind:20s} {name:15s} {outcome} {dt:.1f} s" + (f", {hyp} hypotheses" if hyp else ""), flush=True)
    print("\n| frames | solver | trials | false solutions | hypotheses tested (sum) | mean time s |\n|---|---|---|---|---|---|")
    for (kind, name), st in stats.items():
        print(f"| {kind} | {name} | {st['n']} | {st['false']} | {st['hyp'] if name == 'builtin' else '-'} | "
              f"{st['time'] / st['n']:.1f} |")
    return sum(false.values())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quadindex", default=None)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--modes", default="hinted,scale,blind")
    ap.add_argument("--solvers", default="builtin,astrometry.net")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--source", choices=("index", "skysim"), default="index", help="star positions of the frames")
    ap.add_argument("--false-positives", type=int, default=0, metavar="N",
                    help="run N rounds of must-not-solve frames instead of the benchmark")
    args = ap.parse_args(argv)
    solvers = {"builtin": QuadSolver(args.quadindex), "astrometry.net": AstrometryNet()}
    solvers = {k: v for k, v in solvers.items() if k in args.solvers.split(",")}
    for name, s in solvers.items():
        if not s.available():
            sys.exit(f"{name}: {s.why_unavailable()}")
    if args.false_positives:
        sys.exit(1 if false_positive_trials(solvers, args.false_positives, args.timeout) else 0)
    results = []
    rng = np.random.default_rng(5)
    for i, spec in enumerate(frame_specs(args.frames)):
        frame = render(spec, args.source)
        for mode in args.modes.split(","):
            kw = hints(mode, spec, rng)
            for name, s in solvers.items():
                r = run_one(s, frame, kw, args.timeout)
                r.update(solver=name, mode=mode, frame=i, spec=spec)
                results.append(r)
                print(f"frame {i} ({spec['ra']:.2f}, {spec['dec']:.2f}) {spec['scale']}\"/px {spec['w']}x{spec['h']} "
                      f"{mode:6s} {name:15s} {r['status']:5s} {r['time']:6.2f} s "
                      + (f"centre {r['centre']:.2f}\" scale {r['scale'] * 100:+.4f}% rot {r['rotation']:+.4f}"
                         if 'centre' in r else r.get("message", "")), flush=True)
    print()
    print(summarise(results))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
