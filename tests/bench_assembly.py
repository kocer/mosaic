"""Benchmark (not collected by pytest): a 3x3 mosaic of full-resolution synthetic panels
(3072 x 2048 px each, 25% overlap) into one frame; reports time and memory.

    python tests/bench_assembly.py WORK_DIR [workers] [tile_size]

Memory is sampled every 0.1 s over this process and its worker processes from
/proc/<pid>/smaps_rollup: RSS, PSS (shared pages split between the processes that map them) and
USS (private pages); the peak of the sums is reported. Linux only.
"""
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

from skypanels import PanelSpec, render_panel, sky_stars  # noqa: E402

SHAPE = (2048, 3072)
SCALE = 2.0


def specs():
    rng = np.random.default_rng(5)
    w_deg, h_deg = SHAPE[1] * SCALE / 3600, SHAPE[0] * SCALE / 3600
    out = []
    for r in range(3):
        for c in range(3):
            out.append(PanelSpec(dxi=(1 - c) * 0.75 * w_deg, deta=(1 - r) * 0.75 * h_deg,
                                 rotation=float(rng.uniform(-4, 4)) % 360, scale=SCALE * float(rng.uniform(0.99, 1.01)),
                                 gain=float(rng.uniform(0.9, 1.1)), offset=float(rng.uniform(50, 200)),
                                 sip=(r + c) % 2 == 1))
    return out


def tree_memory():
    """(rss, pss, uss, largest child uss) MB summed over this process and its children."""
    pids = [os.getpid()]
    try:
        with open(f"/proc/{os.getpid()}/task/{os.getpid()}/children") as f:
            pids += [int(p) for p in f.read().split()]
    except OSError:
        pass
    tot = np.zeros(4)
    for pid in pids:
        try:
            with open(f"/proc/{pid}/smaps_rollup") as f:
                vals = {}
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].endswith(":"):
                        vals[parts[0][:-1]] = int(parts[1]) if parts[1].isdigit() else 0
            uss = vals.get("Private_Clean", 0) + vals.get("Private_Dirty", 0)
            tot[:3] += [vals.get("Rss", 0), vals.get("Pss", 0), uss]
            if pid != os.getpid():
                tot[3] = max(tot[3], uss)
        except OSError:
            pass
    return tot / 1024.0


def main():
    from qhy178.io import write_fits

    from mosaic.core.assembly import AssemblyOptions, assemble
    work = Path(sys.argv[1])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    tile = int(sys.argv[3]) if len(sys.argv) > 3 else AssemblyOptions.tile_size
    work.mkdir(parents=True, exist_ok=True)
    paths = sorted(work.glob("bench_panel_*.fits"))
    if len(paths) != 9:
        t0 = time.time()
        radec, flux = sky_stars(15000, extent=(1.5, 1.0))
        for i, spec in enumerate(specs()):
            img, hdr = render_panel(spec, radec, flux, seed=200 + i, shape=SHAPE)
            write_fits(work / f"bench_panel_{i + 1}.fits", img, {"OBJECT": "BENCH", **hdr})
        paths = sorted(work.glob("bench_panel_*.fits"))
        print(f"rendered 9 panels in {time.time() - t0:.1f} s")
    peaks = {}
    phase = ["start"]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            ph = phase[0]
            peaks[ph] = np.maximum(peaks.get(ph, np.zeros(4)), tree_memory())
            stop.wait(0.1)

    def progress(f, m):
        phase[0] = "prepare" if m.startswith("prepar") else "tiles" if m.startswith("tile") else \
            "read back" if m.startswith(("reading", "done")) else \
            "tiles" if m.startswith("matching") else "plan+background"
    base = tree_memory()
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    t0 = time.time()
    rec, disp = assemble(paths, work / "out" / "bench_mosaic.fits", AssemblyOptions(workers=workers, tile_size=tile),
                         progress=progress)
    stop.set()
    th.join()
    h, w = rec["output"]["shape"]
    print(f"output {w} x {h} = {w * h / 1e6:.1f} MP, {rec['output']['tiles']} tiles, workers {rec['workers']}, "
          f"tile {tile}")
    print(f"time {time.time() - t0:.1f} s: " + ", ".join(f"{k} {v:.2f}" for k, v in rec["times"].items()))
    print(f"memory before: RSS {base[0]:.0f} MB, PSS {base[1]:.0f}, USS {base[2]:.0f}")
    for ph, pk in peaks.items():
        print(f"peak during {ph} (process tree, sampled): RSS {pk[0]:.0f} MB, PSS {pk[1]:.0f} MB, USS {pk[2]:.0f} MB; "
              f"largest worker USS {pk[3]:.0f} MB")
    print(f"VmHWM: main {rec['peak_rss_mb']['main']:.0f} MB, worker max {rec['peak_rss_mb']['worker_max']}")
    print("map steps", [p["map_step"] for p in rec["panels"]],
          "max map error px", max(p["map_error_px"] for p in rec["panels"]))
    print("display", disp.shape, "binning", rec["output"]["display_binning"])
    print("notes", rec["notes"])


if __name__ == "__main__":
    main()
