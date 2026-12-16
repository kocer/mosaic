# mosaic: architecture

mosaic is an astro-imaging application for the QHY5III178 (through the open `qhy178` driver):
capture, calibration, plate solving, stacking, mosaics and planetary processing in one place.

## Layers

```
 gui/ (PyQt6 + pyqtgraph)          widgets only; no business logic
   │  Qt signals  ▲
   ▼              │ QtBridge (queued signals, GUI thread)
 core/ (pure Python + numpy)        devices, sequencer, storage, calibration, ...
   │
   ▼
 qhy178 driver                      USB, frames (separate repo)
```

* `core` never imports Qt. Everything in it is testable headless against `qhy178.sim`, and a
  future web front end can sit on the same core.
* Long-running work (sequences, live streaming) runs in core-owned threads. CPU-heavy work
  (stacking, solving, mosaics) will run in worker processes so the GUI never stalls on the GIL.
* Core objects talk to the outside world only through the **event bus** (`core.events.Bus`):
  `bus.emit(topic, **data)` from any thread; subscribers are called on the emitting thread. The
  GUI subscribes through `gui.bridge.QtBridge`, which re-emits every event as a queued Qt signal,
  so widgets only ever run on the GUI thread.

## Event topics (stable contract between core and GUI)

| topic | data | from |
|---|---|---|
| `camera.connected` | `info` (dict), `sim` (bool) | CameraDevice |
| `camera.disconnected` | `reason` (str or None) | CameraDevice |
| `camera.settings` | `settings` (qhy178.Settings) | CameraDevice |
| `camera.frame` | `frame` (qhy178.Frame), `image` (ndarray), `source` ("live" or "sequence") | CameraDevice / Sequencer |
| `camera.error` | `message` | CameraDevice |
| `live.state` | `running` (bool) | CameraDevice |
| `sequence.state` | `state` ("idle", "running", "paused", "stopping"), `sequence` | Sequencer |
| `sequence.progress` | `step_index`, `frame_index`, `step_count`, `frames_done`, `frames_total`, `eta_s` | Sequencer |
| `sequence.saved` | `path`, `frame_type`, `stats` (dict) | Sequencer |
| `sequence.finished` | `completed` (bool), `message` | Sequencer |
| `library.scanned` | `root`, `files`, `read`, `reused`, `removed`, `errors`, `elapsed_s` | Library |
| `library.changed` | `paths` (list of absolute paths), `reason` ("added", "metrics", "decision") | Library |
| `library.progress` | `done`, `total`, `running` (bool) | Library |
| `log` | `level` ("info", "warning", "error"), `message` | anyone |

## Core modules (phase 1)

* `core/events.py`: thread-safe publish/subscribe bus.
* `core/profile.py`: equipment and site profile (focal length, aperture, pixel size, observer,
  site latitude/longitude, storage root, file-name template), persisted as JSON in the user
  config directory.
* `core/camera.py`: `CameraDevice`, the single owner of the `qhy178.QHY178` instance. It
  arbitrates between live view and the sequencer (one owner of the stream at a time), applies
  settings and publishes frames.
* `core/storage.py`: observing-night folders, file-name templates, FITS headers (standard keys
  used by Siril/PixInsight/ASTAP: `IMAGETYP`, `OBJECT`, `EXPTIME`, `GAIN`, `OFFSET`,
  `XBINNING`, `FOCALLEN`, `APTDIA`, `XPIXSZ`, `SITELAT`, `SITELONG`, `DATE-OBS`, ...).
* `core/sequence.py`: `Sequence` (a list of `Step`s: frame type, count, exposure, gain, offset,
  bits, bin, ROI, target) and `Sequencer` (worker thread; pause, resume, abort; progress and
  ETA; one FITS per frame).
* `core/library.py`: the session library. Scans `<root>/<night>/<target>/<TYPE>/*.fits` reading
  only headers; caches headers, per-frame metrics (background, noise, star count, HFR, FWHM,
  eccentricity) and the user's accept/reject decision in `<root>/.mosaic-library.sqlite`, keyed by
  relative path and validated by size + mtime. Metrics run in `spawn` worker processes, driven by
  the library's own thread; grading flags outliers per night/target/type with a reason. Follows
  `sequence.saved`. Never moves or deletes files.
* `core/calibration.py`: master bias/dark/flat building (sigma-clipped mean, memory-bounded),
  a library index matched by mode/exposure/gain/offset/ROI/bin and age (the camera has no
  temperature sensor, so darks are matched by time instead), and applying calibration.

## GUI (phase 1)

Main window with dockable, persistent panels: image viewer (pyqtgraph: GPU LUT, histogram and
levels, zoom/pan, crosshair, star overlay with HFR), camera panel (connect, settings, live),
sequence panel (steps table, run/pause/abort, progress), sessions panel (night/target/type tree,
sortable frame table with metrics and flags, HFR/stars/background over time, FITS header, accept/
reject with A/R/U, previous/next with P/N, open folder), log. Dark theme and a
red night-vision mode.

## Later phases

2. Mount (Meade LX200 protocol: goto, sync, pulse guide) and plate solving (astrometry.net, then
   an own quad-hash solver on a Gaia catalog); centre-on-target; field rotation.
3. Registration and stacking; live stacking.
4. Mosaic planning, capture (goto + solve per panel) and assembly (reprojection onto a common
   WCS, background matching, seam blending).
5. Planetary: lucky imaging (quality ranking, multi-point alignment, stacking, wavelets) and
   derotation of rotating planets.
6. Guiding (drift from plate solving; ROI guiding with the main camera).
