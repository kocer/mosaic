"""Benchmark (not collected by pytest): lucky imaging of a 640x480 8-bit SER of a synthetic
Jupiter (radius 100 px); reports the throughput of every pass and the peak memory.

    python tests/bench_planetary.py WORK_DIR [frames] [workers] [keep_percent]

The video is generated first (64 seeing variants of the planet, each frame one of them with a
random shift and fresh noise) and removed afterwards. Memory: anonymous memory and RSS summed
over this process and its workers (/proc smaps_rollup; Linux only). Pages of the memory-mapped
video count in RSS (and as private when only one worker maps them) but are page cache the kernel
can drop: anonymous memory is what the processes really own.
"""
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from planetsim import render, see  # noqa: E402

SIZE = (480, 640)


def tree_memory():
    """(RSS, anonymous) MB summed over this process and its children (/proc smaps_rollup).
    Anonymous memory is what the processes own; the rest of RSS is mostly pages of the
    memory-mapped video, shared page cache the kernel can drop."""
    pids = [os.getpid()]
    try:
        with open(f"/proc/{os.getpid()}/task/{os.getpid()}/children") as f:
            pids += [int(p) for p in f.read().split()]
    except OSError:
        pass
    tot = np.zeros(2)
    for pid in pids:
        try:
            with open(f"/proc/{pid}/smaps_rollup") as f:
                rows = [ln.split() for ln in f]
            vals = {r[0][:-1]: int(r[1]) for r in rows if len(r) > 1 and r[1].isdigit()}
            tot += [vals.get("Rss", 0), vals.get("Anonymous", 0)]
        except OSError:
            pass
    return tot / 1024.0


def write(path, n, rng):
    from qhy178.io import SerWriter
    truth = render(SIZE, (319.5, 239.5), 100.0, 60.0, -1.5, 20.0, supersample=2)
    variants = [see(truth, rng, shift_sigma=3.0, blur=float(b))[0] for b in rng.uniform(0.6, 3.0, 64)]
    with SerWriter(path, SIZE[1], SIZE[0], 8) as ser:
        for i in range(n):
            v = variants[i % len(variants)]
            m = np.float32([[1, 0, rng.normal(0, 2)], [0, 1, rng.normal(0, 2)]])
            img = cv2.warpAffine(v, m, (SIZE[1], SIZE[0]), borderMode=cv2.BORDER_REPLICATE)
            img += rng.normal(0, 2.0, SIZE).astype(np.float32)
            ser.write(np.clip(img, 0, 255).astype(np.uint8), 1.8e9 + i / 170.0)


def main():
    from mosaic.core.planetary import PlanetaryOptions, process_ser
    work = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else None
    keep = float(sys.argv[4]) if len(sys.argv) > 4 else 25.0
    work.mkdir(parents=True, exist_ok=True)
    path = work / "bench.ser"
    t = time.perf_counter()
    write(path, n, np.random.default_rng(1))
    print(f"wrote {n} frames ({path.stat().st_size / 2**20:.0f} MiB) in {time.perf_counter() - t:.1f} s")
    peak = np.zeros(2)
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            np.maximum(peak, tree_memory(), out=peak)
            stop.wait(0.1)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    try:
        t = time.perf_counter()
        rec, img = process_ser(path, work / "bench_stack.fits", PlanetaryOptions(keep_percent=keep, workers=workers))
        total = time.perf_counter() - t
    finally:
        stop.set()
        th.join()
        path.unlink(missing_ok=True)
    tm = rec["timing"]
    print(f"{n} frames, kept {rec['kept']}, {rec['aps']} APs of {rec['ap_size']} px, crop {rec['crop']} px, "
          f"workers {workers if workers is not None else 'default'}")
    print(f"scan {tm['scan_s']:.1f} s ({tm['scan_fps']:.0f} fps), global {tm['global_s']:.1f} s, "
          f"AP {tm.get('ap_s', 0):.1f} s ({tm.get('ap_fps') or 0:.0f} fps), stack {tm['stack_s']:.1f} s "
          f"({tm['stack_fps']:.0f} fps); total {total:.1f} s = {n / total:.0f} input fps")
    print(f"peak memory (this process + workers): anonymous {peak[1]:.0f} MB, RSS {peak[0]:.0f} MB "
          f"(RSS includes the mapped video pages)")
    print(f"extrapolated to 20000 frames: {20000 / n * total:.0f} s")


if __name__ == "__main__":
    main()
