# mosaic

Astro-imaging application for the **QHY5III178M** camera, built on the open
[qhy178](https://github.com/kocer/qhy178-open) driver (no vendor SDK). It covers capture,
calibration, frame grading, plate solving, mount control, stacking, multi-panel mosaics and
planetary imaging in one PyQt6 program.

**Status: early, simulator-tested.** Every feature runs end to end against simulators (a
protocol-level camera simulator from the driver, a simulated LX200 mount, and a sky simulator
that renders real catalogue stars where the simulated mount points). The camera driver itself is
verified on hardware. The application has **not yet been used under the real sky** with the
real camera and mount; expect rough edges there.

Not affiliated with or endorsed by QHYCCD or Meade.

## What it does

| Area | What there is |
|---|---|
| Capture | Sequences of light/dark/flat/bias steps; one FITS per frame with standard headers (`IMAGETYP`, `OBJECT`, `EXPTIME`, `GAIN`, `FOCALLEN`, `SITELAT`, ...); observing-night folders; pause/abort |
| Live view | GPU-friendly viewer (pyqtgraph) with PixInsight-style auto-stretch (STF), histogram, star markers with HFR, red night mode |
| Calibration | Sigma-clipped master bias/dark/flat built in memory-bounded strips, a matched master library (by mode, exposure and age, since the camera has no temperature sensor), display-only live calibration |
| Sessions | Browse nights, targets and frames; per-frame background, noise, star count, HFR, FWHM, eccentricity; automatic outlier flags; accept/reject |
| Mount | Meade LX200 protocol (Autostar/AudioStar): goto, sync, stop, time and site upload, J2000 <-> JNow handled internally; a catalogue of ~13 000 NGC/IC/Messier objects |
| Plate solving | Local astrometry.net or the built-in quad solver, with hints from the profile and the mount, falling back to blind; field rotation and image scale; centre-on-target loop (goto, solve, correct) |
| Stacking | Star-triangle registration with RANSAC, OpenCV warping, calibrated and normalised weighted stacking (average, median, kappa-sigma, winsorized), live stacking during a sequence |
| Mosaics | Panel layout on the tangent plane (overlap measured on the sky), auto-size to an object, resumable panel-by-panel capture with centring; assembly by reprojection onto one TAN frame with background matching and feathered blending |
| Planetary | SER recording with an automatic ROI around the planet and dropped-frame report; lucky imaging (quality ranking, sub-pixel global and multi-point alignment, stacking) streamed through memory-mapped videos in worker processes; wavelet and Richardson-Lucy sharpening with live preview; derotation of Jupiter, Saturn and Mars from a built-in ephemeris |
| Guiding | With the imaging camera, no guide scope: calibration of the axes with backlash measurement, drift correction and dithering between light frames, keeping a planet or star in place during recordings; pulse guiding or host-timed moves; error plot with RMS. The guide commands are not yet confirmed on a real AudioStar |

Measured on simulated data: plate solving 1 s with hints, 12 s blind; centring from a 0.5 deg
pointing error to < 10" in 2 iterations; mosaic assembly places stars within 0.01 px and
assembles a 3x3 full-resolution mosaic (41 MP) in about 6 s; drift correction keeps a mount that
wanders off by 40" in 20 minutes within 8". Details in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

The window has three workspaces: **Capture** (live image, camera, mount, sequence, guiding), **Plan** (sky
map and mosaic planning) and **Process** (sessions, calibration, stacking, assembly, planetary).
Each remembers its own layout; switch with the tabs or Ctrl+1/2/3.

## Install (Debian/Ubuntu)

```sh
sudo apt install python3-pyqt6 python3-pyqtgraph python3-numpy python3-scipy python3-astropy \
                 python3-opencv python3-usb libusb-1.0-0 astrometry.net
git clone https://github.com/kocer/mosaic
cd mosaic
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --no-build-isolation .      # also installs the qhy178 driver from GitHub
.venv/bin/mosaic
```

The camera needs the udev rule and QHY's firmware file as described in the
[driver's README](https://github.com/kocer/qhy178-open#install).

### Plate-solving index files

astrometry.net needs index files matching your field of view. For the 20-35' fields this
camera gives on 400-1000 mm of focal length, the 5203-5206 "LITE" series (~4.4 GB) plus the
4107-4119 series (~340 MB, wide fields) work well; links are on
[data.astrometry.net](https://data.astrometry.net/). Put them in
`~/.local/share/mosaic/astrometry/` or point `MOSAIC_INDEX_DIR` at them.

### Built-in solver

mosaic also has its own plate solver (quad geometric hashing; Mount panel > Plate solving >
Solver: "astrometry.net", "builtin" or "builtin then astrometry.net"). It takes only the star
positions from the index files above and builds its own index from them, once:

```sh
python -m mosaic.core.quadsolve build      # whole sky: ~1.4 GB in ~/.local/share/mosaic/quadindex, 2-3 minutes, ~2 GB RAM
```

`MOSAIC_QUADINDEX_DIR` or `--out` put it elsewhere; `--region RA DEC RADIUS` builds a part of
the sky. See docs/ARCHITECTURE.md for the method.

## Try it without hardware

```sh
mosaic --sim          # simulated camera with a random star field
mosaic --sim --sky    # simulated camera that sees the real catalogue sky at the simulated mount
```

With `--sky`, connect the "Simulated mount" in the Mount panel, look up an object (e.g. M42) and
use "Center on target": the simulator has a deliberate pointing error that plate solving
corrects.

## Development

```sh
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
```

The suite runs headless on the simulators; tests that need the astrometry.net index files skip
when they are not installed. `mosaic/core` never imports Qt (everything talks through an event
bus), so the core is testable and reusable without the GUI.

## License

GPL-3.0-or-later, see [LICENSE](LICENSE). The bundled catalogue `mosaic/data/openngc.csv` is
derived from [OpenNGC](https://github.com/mattiaverga/OpenNGC) and is CC-BY-SA-4.0 (see
[mosaic/data/OPENNGC.md](mosaic/data/OPENNGC.md)).
