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
| `camera.frame` | `frame` (qhy178.Frame), `image` (ndarray), `source` ("live", "sequence", "pointing", "planetary" or "guiding") | CameraDevice / Sequencer / Pointing / Guider (calibration) / PlanetaryRecorder (at most `preview_fps` while recording) |
| `camera.error` | `message` | CameraDevice |
| `camera.owner` | `owner` (token str or None: "live", "pointing", "sequence:<n>", "planetary:<n>", "guiding:<n>"), `previous` (str or None); every change of the camera's owner | CameraDevice |
| `live.state` | `running` (bool) | CameraDevice |
| `sequence.state` | `state` ("idle", "running", "paused", "stopping"), `sequence` | Sequencer |
| `sequence.progress` | `step_index`, `frame_index`, `step_count`, `frames_done`, `frames_total`, `eta_s` | Sequencer |
| `sequence.saved` | `path`, `frame_type`, `stats` (dict), `sequence` (the Sequence being run) | Sequencer |
| `sequence.finished` | `completed` (bool), `aborted` (bool: aborted or stopped on request), `message`, `error` (the exception that failed the run, or None), `sequence` | Sequencer (after `sequence.state` "idle") |
| `calibration.step_ready` | `kind` (BIAS/DARK/DARKFLAT/FLAT), `paths`, `step_index`, `complete` (bool) | StepTracker |
| `calibration.build` | `state` ("running", "done", "failed", "cancelled"), `kind`, `message`, `record` (dict or None) | MasterBuilder |
| `calibration.progress` | `fraction` (0..1), `message` | MasterBuilder |
| `calibration.library` | `entries` (list of master records) | MasterBuilder (after a build or delete) |
| `calibration.live` | `enabled` (bool) | LiveCalibration |
| `calibration.frame` | `frame`, `image` (float32 calibrated, or the raw image if nothing matched), `source` ("live"), `plan`, `applied` (bool) | LiveCalibration |
| `library.scanned` | `root`, `files`, `read`, `reused`, `removed`, `errors`, `elapsed_s` | Library |
| `library.changed` | `paths` (list of absolute paths), `reason` ("added", "metrics", "decision") | Library |
| `library.progress` | `done`, `total`, `running` (bool) | Library |
| `mount.connected` | `info` (dict: product, firmware, mode, site_lat, site_lon_east, sim) | MountDevice |
| `mount.disconnected` | (none) | MountDevice |
| `mount.position` | `ra`, `dec` (J2000), `ra_jnow`, `dec_jnow`, `slewing` (bool); every `poll_s` | MountDevice |
| `mount.goto` | `ra`, `dec` (J2000 target); a slew was started (polling can miss a short one) | MountDevice |
| `mount.error` | `message` | MountDevice |
| `mount.stop` | (none): STOP was sent | MountDevice |
| `mount.owner` | `owner` ("guiding:<n>" or None), `previous`; who may send guide moves (a goto or STOP sets it to None) | MountDevice |
| `mount.guide` | `ra_ms` (east positive), `dec_ms` (north positive), `method` ("pulse" or "timed"), `owner`, `completed` (False: cut short); after the move | MountDevice |
| `pointing.state` | `busy` (bool), `operation` ("solve", "sync", "center") | Pointing |
| `pointing.progress` | `operation`, `iteration`, `max_iterations` (None outside centring), `stage` ("slewing", "settling", "exposing", "solving", "solved", "syncing"), `target_ra`, `target_dec`, `residual_arcsec`, `rotation_deg` (None until solved), `exposure_s` | Pointing |
| `pointing.solved` | `solved` (pointing.Solved), `solution` (solver.Solution), `ra`, `dec` (J2000 of the sensor centre), `rotation_deg`, `flipped`, `scale_arcsec`, `binning` (None: an image of unknown binning), `source` ("camera" or "image"), `mount_offset_arcsec` (None without a mount), `image`, `solver` (the backend that solved: "astrometry.net", "builtin"; "" if unknown) | Pointing |
| `pointing.solve_failed` | `message`, `exposure_s`, `retry_exposure_s` (None: no retry left), `attempt` | Pointing |
| `pointing.synced` | `ra`, `dec`, `correction_arcsec` (how far the mount was off), `rotation_deg` | Pointing |
| `pointing.finished` | `operation`, `success`, `aborted` (bool), `message`, `iterations`, `residual_arcsec`, `solved`, `rotation_deg` | Pointing |
| `stack.state` | `state` ("running", "done", "failed", "cancelled"), `message`, `record` (dict or None), `image` (float32 stack or None) | StackRunner |
| `stack.progress` | `fraction` (0..1), `message` | StackRunner |
| `stack.live` | `image` (float32 running mean, or None before a reference), `frames_used`, `frames_rejected`, `rejected` (list of {`path`, `reason`}, newest last), `last` (dict: `path`, `accepted`, `reason`, `registration`, `ms`, ...), `reference` (path or None), `pending`, `total_exposure_s`, `binning` (of the reference frame, or None) | LiveStacker (after every frame) |
| `stack.live_state` | `enabled` (bool), `frames_used` | LiveStacker (enable, disable, reset) |
| `mosaic.state` | `state` ("idle", "running", "paused", "stopping"), `plan` (MosaicPlan or None), `panel` (id or None) | MosaicRunner |
| `mosaic.panel` | `panel` (id, "P12"), `state` ("centring", "capturing", "done", "failed", "skipped", "planned"), `frames_done`, `frames_total` (LIGHT frames per panel), `attempt` (centring attempt or None), `message`, `solved` (dict: ra, dec, rotation_deg, residual_arcsec, ... or None) | MosaicRunner (state changes and every saved frame) |
| `mosaic.progress` | `panels_done`, `panels_total`, `frames_done`, `frames_total`, `current` (panel id or None) | MosaicRunner (with every `mosaic.panel`) |
| `mosaic.finished` | `completed` (bool), `aborted` (bool), `message`, `done`, `failed`, `skipped` (lists of panel ids) | MosaicRunner |
| `assembly.state` | `state` ("running", "done", "failed", "cancelled"), `message`, `record` (dict or None), `image` (float32 mosaic for display, binned to at most 16 MP, or None) | AssemblyRunner |
| `assembly.progress` | `fraction` (0..1), `message` | AssemblyRunner |
| `assembly.panels` | `panels` (list of {`path`, `wcs_source` ("header" or "solved"), `xi`, `eta`: outline in degrees east/north of the centre}), `outline` ({`xi`, `eta`} of the output frame), `shape`, `wcs` (output TAN keywords), `centre` (ra, dec); once every panel has a WCS | AssemblyRunner |
| `planetary.state` | `state` ("running", "done", "failed", "cancelled"), `message`, `record` (dict or None), `image` (float32 stack or None) | PlanetaryRunner |
| `planetary.progress` | `fraction` (0..1), `message` | PlanetaryRunner |
| `planetary.record` | `state` ("running", "done", "failed", "cancelled": stopped), `message`, `path` (the SER), `stats` (dict: `frames`, `seconds`, `fps`, `frame_period_s`, `expected_frames`, `dropped`, `sequence_gaps`, `missing`, `resyncs`, `width`, `height`, `ephemeris`, ...; None while running) | PlanetaryRecorder |
| `planetary.record_progress` | `frames`, `elapsed_s`, `fps`, `dropped`, `total_frames` (limit or None), `duration_s` (limit or None); at most 4 a second | PlanetaryRecorder |
| `guide.settings` | `settings` (GuideSettings) | Guider |
| `guide.state` | `source` ("calibration", "sequence", "roi"), `state` ("running", "done", "stopped": by the user, a goto or STOP; "aborted", "lost": target lost or error out of bounds; "failed"), `message` | Guider |
| `guide.progress` | calibration: `stage` ("reference", "east", "west", "north", "south"), `step`, `steps`, `fraction` (0..1), `dx`, `dy` (image shift so far, px) | Guider |
| `guide.calibration` | `calibration` (dict or None), `reason` ("measured", "matched", "rotated", "invalid"), `message` | Guider |
| `guide.frame` | a measured frame: `source` ("sequence", "roi"), `index`, `time` (epoch), `ok` (False: target not found, see `message`; the numbers are None), `dx`, `dy` (error, unbinned px), `ra`, `dec` (error along the axes in `unit`: "arcsec", or "px" when the image scale is unknown), `rms_ra`, `rms_dec`, `rms_total` (last 200 frames, frames still settling left out); sequences also `aim` (dither offset, px), `settled` (None: no dither pending), `path` | Guider |
| `guide.correction` | `source`, `index`, `time`, `ra_ms`, `dec_ms` (sent; 0: none needed), `reason` ("drift", "dither", "roi"), `skipped` (why the mount refused, or "") | Guider |
| `guide.dither` | `state` ("moving", "settled", "unsettled"), `dx`, `dy` (the new aim, px from the first frame), `error_px` (None while moving) | Guider |
| `log` | `level` ("info", "warning", "error"), `message` | anyone |

## Core modules (phase 1)

* `core/events.py`: thread-safe publish/subscribe bus.
* `core/profile.py`: equipment and site profile (focal length, aperture, pixel size, observer,
  site latitude/longitude, storage root, file-name template), persisted as JSON in the user
  config directory.
* `core/camera.py`: `CameraDevice`, the single owner of the `qhy178.QHY178` instance. It
  arbitrates between live view, the sequencer and Pointing (one owner of the stream at a time,
  published as `camera.owner`), applies settings and publishes frames. Ownership is enforced:
  `expose` and `abort(owner)` act only for the owner; `set` and `disconnect` are refused
  (`CameraBusy`) while an owner other than the caller or live view holds the camera
  (`disconnect(force=True)` on shutdown); nobody can acquire the camera while a disconnect is
  under way. An `abort(owner)` is never lost to timing: it stays pending until the owner
  releases the camera (its next `expose` raises `StreamError("aborted")` at once) and a snap
  in flight is aborted again until it gives up (the driver only interrupts a snap that is
  already waiting for its frame). `open_stream(owner, queue_bytes, **settings)` gives the owner
  the driver's continuous stream (`start()` + `get()`: every frame, in order) as a
  `FrameStream` iterator (a context manager; closing stops the stream and restores the
  driver's queue size); the same ownership and abort rules apply to each `next()`, and it
  counts the frames the driver dropped because the reader fell behind, gaps in the frame
  numbers and stream resyncs.
* `core/storage.py`: observing-night folders, file-name templates, FITS headers (standard keys
  used by Siril/PixInsight/ASTAP: `IMAGETYP`, `OBJECT`, `EXPTIME`, `GAIN`, `OFFSET`,
  `XBINNING`, `FOCALLEN`, `APTDIA`, `XPIXSZ`, `SITELAT`, `SITELONG`, `DATE-OBS`, ...). File
  names stay within 64 characters and always differ per frame: a long target is shortened in
  the middle (its end, e.g. a mosaic panel id, stays), a name that would still be too long, or
  a template without `{seq}`, ends in `_<seq>`; `next_path` gives up (`OSError`) after 100000
  names in use.
* `core/sequence.py`: `Sequence` (a list of `Step`s: frame type, count, exposure, gain, offset,
  bits, bin, ROI, target; optional extra FITS `headers` for every frame) and `Sequencer` (worker thread; pause, resume, abort; progress and
  ETA; one FITS per frame). `start` is atomic and every run holds the camera under its own token
  ("sequence:<n>", unique in the process; pause, resume, stop and abort act only on the run in
  progress); a run started with a `controller` (the mosaic: "mosaic") refuses pause, stop
  and abort from anyone else (`SequenceBusy`).
* `core/calibration.py`: master bias/dark/dark-flat/flat building (per-pixel iterative
  kappa-sigma mean or median, in row strips so memory does not grow with the frame count;
  darks optionally bias-subtracted, flats bias- or dark-flat-subtracted and normalised), input
  validation (shape, bit depth, binning, ROI, gain, offset, dark exposure within 1%), float32
  master FITS with provenance (`NCOMBINE`, `COMBMETH`, `CLIPKAPP`, `IMCMBnnn`, a sidecar JSON),
  a library (`<storage root>/calibration/masters/index.json`) matched by mode and exposure and
  ranked by age (the camera has no temperature sensor, so darks carry the time their frames
  were taken and warn past 6 h), and applying calibration (`calibrate`, hot-pixel map,
  cosmetic correction). `MasterBuilder` runs builds in a spawned worker process with progress
  and cancel; `StepTracker` announces finished calibration steps of a sequence so they can be
  built at once; `LiveCalibration` calibrates live frames for display on its own thread (the
  newest frame wins; saved files are never touched).
* `core/library.py`: the session library. Scans `<root>/<night>/<target>/<TYPE>/*.fits` reading
  only headers; caches headers, per-frame metrics (background, noise, star count, HFR, FWHM,
  eccentricity) and the user's accept/reject decision in `<root>/.mosaic-library.sqlite`, keyed by
  relative path and validated by size + mtime. Metrics run in `spawn` worker processes, driven by
  the library's own thread; grading flags outliers per night/target/type with a reason. Follows
  `sequence.saved`. Never moves or deletes files.
* `core/registration.py`: star-based registration. Stars from `qhy178.analysis.find_stars`,
  refined by a Gaussian-windowed centroid (vectorised), elongated detections (trails) dropped;
  triangle descriptors (side ratios, invariant to translation, rotation, scale and mirroring)
  of the brightest stars matched through a k-d tree with orientation checked, RANSAC over
  matched triangles, least-squares refinement on all matched stars (similarity or affine).
  Mirroring is never guessed: a mirrored frame is refused (the reason says it matches mirrored)
  unless `mirror` is set. `warp` resamples float32 data with `cv2.warpAffine` (Lanczos4, cubic
  or linear) and returns a coverage mask.
* `core/stacking.py`: deep-sky stacking. Frames the Sessions library rejects are skipped
  (unless asked); each frame is calibrated with the calibration library's plan, its stars
  detected, registered to the reference (best HFR, or the user's) and warped onto it (NaN where
  not covered) in `spawn` worker processes, through a work folder next to the output that is
  removed afterwards. Normalisation (background offset, photometric scale from matched star
  fluxes), weights (1/noise^2, 1/HFR^2 or none), and combination (average, median, kappa-sigma,
  winsorized sigma clipping) in row strips bounded by `memory_mb`; strips give bit-identical
  results to the whole array. Output: float32 FITS with provenance (`NCOMBINE`, `COMBMETH`,
  `CLIPKAPL`/`CLIPKAPH`, `NORMMETH`, `WGHTMETH`, `REFFRAME`, `IMCMBnnn`, ...), a weight map
  `<name>_weights.fits` and a JSON sidecar with every frame's registration, scale, weight and
  rejected fraction. `StackRunner` runs one stack at a time from a thread with progress and
  cancel.
* `core/livestack.py`: `LiveStacker` (EAA) follows `sequence.saved` (LIGHT frames) on its own
  thread: calibrate, register to the first good frame, warp, normalise, and add to a running
  weighted mean with a per-pixel outlier guard (running weighted variance, kappa rejection after
  a few frames). A new sequence starts a new stack. Saved files are never modified.

## Core modules (phase 2: mount and pointing)

* `core/astro.py`: Julian dates, sidereal time, precession (J2000 <-> JNow), alt/az, formatting.
* `core/mount.py`: Meade LX200 protocol, `MountDevice` (J2000 in and out, JNow to the controller,
  position polling) and `SimLX200Port`, a simulated Autostar. The simulated mount also knows where
  the telescope REALLY points (`true_radec()`): its pointing model is off by a configurable fixed
  error (axis index errors in RA and Dec), each goto adds normal noise, and tracking drifts by
  arcsec/min after a slew; a sync makes the mount's model agree with the sky at that point.
* `core/solver.py`: plate solving with a local astrometry.net (`solve-field` in its own process
  group: a new session on POSIX, `CREATE_NEW_PROCESS_GROUP` on Windows; cancel and timeout end
  the whole tree, astrometry-engine included: `killpg` SIGTERM then SIGKILL, or `taskkill /T /F`;
  scale and position hints; `SolverUnavailable` when solve-field or the index files are missing) and the `Solution` (centre, scale, rotation, parity
  from the WCS; `solver` names the backend that solved it). The backend choice: `BACKENDS`
  ("astrometry.net", "builtin", "builtin then astrometry.net"), saved as `backend` in
  `<config>/mosaic/solver.json`; `make_solver(name)`; `ChainSolver` (the next solver runs when one
  fails or is not installed; all but the last get half of the time left); `SelectableSolver`, the
  app's one solver object (Pointing and the assembly hold it), which delegates to the backend set
  at run time.
* `core/quadindex.py` + `core/quadsolve.py`: the built-in plate solver (`QuadSolver`, the same
  `solve()` and `Solution` as `AstrometryNet`; no subprocess, runs in the calling thread).
  Catalogue: only the star POSITIONS of the astrometry.net index files (5203-5206 LITE, Gaia;
  4107-4119, Tycho-2), read from their `kdtree_data_stars` tables (memory-mapped, read only);
  their quads, codes and trees are not used. Brightness: the files' `sweep` byte (the order of
  their HEALPix uniformisation, 0..255) gives each star a "rank density" rho (brighter stars per
  deg^2 around it); rho < D selects the D locally brightest stars per deg^2 anywhere. Our index
  (default `<data dir>/mosaic/quadindex`, `$MOSAIC_QUADINDEX_DIR`; built with
  `python -m mosaic.core.quadsolve build [--region RA DEC R]...`): 27.7 M stars (rho < 600/deg^2,
  sorted by 2 deg sky tile, positions as float32 unit vectors) and 40 M quads in 10 bands of quad
  size 5.7'..181' (factors sqrt 2; fields of ~12' to ~5 deg), at most 3 per band cell (6 in the
  smallest bands) and 8 per star, brightest first; codes as in astrometry.net (C, D in the frame
  A = (0,0), B = (1,1); A/B and C/D symmetries removed, parity kept: the image is coded mirrored
  too). 1.36 GB, 144 s with 16 workers (peak ~2 GB RAM in the main process). Solving: stars
  (block-average by `downsample`, background map, `registration.detect_stars`: hot pixels and
  saturated stars rejected); image quads in 4 pixel-size classes, each from 3x as many of the brightest stars as the index has
  quad stars in such a field (20..150), C/D any two of the brightest 8 in the AB circle, coded as
  seen and mirrored; looked up in batches of star depth (10, 20, 40, 80, 150 brightest) against
  the bands the scale range allows (hinted: a k-d tree of the quads of the tiles in the search
  radius; blind: the band's codes streamed in chunks against a k-d tree of the image codes, the
  bands with the fewest quads first); a similarity hypothesis per match; verification: catalogue
  stars of the field projected and matched, affine TAN refit with a shrinking radius, accepted
  only if the binomial chance probability of that many matches is below 1e-12 (>= 5 beyond the
  quad, near-similarity transform; a first match that chance explains at 1% ends a hypothesis
  early). Header keys `QS_NMAT`, `QS_NREF`, `QS_LOGP`, `QS_RMS`, `QS_HYP` record the verification.

  `tests/bench_quadsolve.py`, 15 simulated frames, solved / median time of the solved ones, 60 s limit:

  | hints | builtin | astrometry.net |
  |---|---|---|
  | position and scale | 14/15, 0.14 s | 15/15, 1.2 s |
  | scale only | 14/15, 2.1 s | 15/15, 1.9 s |
  | none | 14/15, 3.0 s | 10/15, 6.0 s (the other five ran into the limit) |

  No wrong solution from either; both place the centre within 0.6". The frame the built-in solver
  misses is a 17' x 11' field 0.6 deg from the pole. Caveats: the simulated sky comes from the same
  catalogue as both indexes, the timings were taken with other jobs running, and neither solver
  has been compared on real frames yet. "builtin then astrometry.net" covers the misses.

* `core/skysim.py`: `SkySimTransport`, a `qhy178.sim.SimTransport` whose star field is the
  catalogue sky at the simulated mount's true pointing (precessed from JNow to J2000) through an
  `Optics` description (focal length, camera rotation, mirror). Stars come from the 5204-5206
  index files via `query-starkd`, fetched per ~1x1 deg sky tile (all index files of a tile queried
  in parallel) and cached in memory; brightness by index level. The full-sensor field is redrawn
  only when the pointing moved by a tenth of a pixel; ROI, binning, exposure, gain and noise are
  the base simulator's.
* `core/pointing.py`: `Pointing` (solve the current frame, solve an image, sync, solve & sync,
  centre on a target with goto -> expose -> solve -> sync/offset -> goto until within tolerance;
  failed solves are retried at twice the exposure; abortable). It takes the camera through
  `CameraDevice` ownership like the Sequencer, restores the exposure afterwards and restarts live
  view if it had stopped it. Positions are those of the sensor centre, also for ROI or binned
  frames.

## Core modules (phase 4: mosaics)

* `core/mosaicplan.py`: `MosaicPlan` (centre J2000, rows x cols, overlap, panel field from the
  profile and the capture ROI/binning or from a plate solution, camera rotation as in
  `core/solver.py`, optional mosaic rotation, start corner, route, the capture template). Panel
  centres are laid out on the gnomonic tangent plane of the mosaic centre (never as RA/Dec
  offsets); each panel also gets the local position angle of the grid's "up" (the rotation that
  would tile exactly). An equatorial mount keeps one camera rotation everywhere, so at high
  declination off-centre panels turn against the grid; `warnings()` reports the worst-corner
  overlap that leaves, measured on the sky. Helpers: auto-size to a catalogue ellipse or a
  rectangle, serpentine order (along rows or columns, whichever slews less; from a corner or the
  corner panel nearest the meridian), time estimate (assumed overheads, stated), visibility per
  panel over the night (Sun below -12 deg, low-precision Sun), JSON save/load.
* `core/mosaicrun.py`: `MosaicRunner(bus, pointing, sequencer)` shoots a plan from its own thread:
  per panel `Pointing.center` (retried once, then the panel is marked failed and the run goes
  on), then a `Sequence` of the template's enabled LIGHT steps with target `<plan>_P<row><col>`
  and FITS keywords `MOSPLAN`, `MOSPANEL`, `MOSROW`, `MOSCOL`, `MOSNROW`, `MOSNCOL`, `MOSOVLAP`,
  `MOSPRA`/`MOSPDEC` (planned panel centre), `MOSCRA`/`MOSCDEC` (mosaic centre), `MOSROT`, `MOSFP`
  (layout fingerprint), `MOSCRES` (centring residual), `MOSOBJ`. `Sequence.headers` carries them
  to `Storage.save`; stacks keep them (and the reference frame's WCS, if it has one), and
  assembly uses `MOSPRA`/`MOSPDEC` as the position hint for solving a panel. Progress (`<plan>.progress.json`, written after every frame) makes a run
  resumable: a restart re-centres a partly shot panel and takes only its missing frames. Pause
  (a paused panel is centred again on resume), abort, skip (the current or any panel; checked
  under the runner's lock up to the start of the sequence, and a centring gets the runner's cancel
  event before it begins), redo, and "retry failed" (failed panels back to planned, frames kept).
  Failures that are not a panel's (camera or mount not connected, `SolverUnavailable`, USB
  `StreamError`/`OSError`, camera or Pointing held by someone else, `max_consecutive_failures`
  (3) panels failing in a row) stop the run and leave the panels planned. The camera's ROI/binning from the start of
  the run is put back before each centring (the sequence may use a small ROI) and at the end.
* `core/assembly.py`: assembling panel images (typically stacks) into one mosaic. Each panel's
  WCS comes from its header or, when it has none, from plate solving (hints from the panels
  already known). Output: a TAN projection, never mirrored, centred on the mosaic (or the user's
  centre), at the median panel scale and the mean panel rotation (or the user's; "north up" is
  rotation 0, +y north). Output pixel -> panel pixel is computed exactly by astropy on a node
  lattice and interpolated by cubic convolution, verified against the exact mapping (error
  < 0.01 px, recorded per panel), rounded to cv2.remap's 1/32 px and resampled with
  `cv2.remap` (Lanczos4, cubic, linear). Background matching per overlapping pair (star flux
  ratio for the scale, sigma-clipped difference of star-masked 8x8 block medians for the
  offset), solved globally by least squares with the median of each connected group held; a lone
  panel is set to the others' background level. Blending: feathered weights (distance to the
  panel's valid-data edge) times the stacking weight map `<name>_weights.fits` if present;
  "average" and "none" (no blending) for debugging. Tiles run in worker processes, written
  straight into the output FITS; tiled and untiled runs give identical files (tested). Output:
  float32 FITS with the WCS, `<name>_weights.fits`, and a JSON record (per panel: WCS source,
  scale and offset corrections, mapping accuracy; per pair: measured scale, offset, residual).
  `export_preview` writes a 16-bit stretched PNG/TIFF. `AssemblyRunner` runs one assembly at a
  time from a thread with progress and cancel.

## Core modules (phase 5: planets)

* `core/ser.py`: `SerReader`, SER video through a read-only memory map (header 178 bytes
  "LUCAM-RECORDER", mono 8/16-bit, 16-bit samples little-endian as qhy178.io.SerWriter,
  FireCapture and SharpCap write them, optional int64 timestamp trailer; Bayer files read as raw
  mono, colour refused). A file cut short before `close()` (header count behind, no trailer)
  is read with all its whole frames (`recovered`).
* `core/planetary.py`: lucky imaging of a SER (`process_ser`, `PlanetaryRunner`). Passes over
  the memory-mapped video in `spawn` worker processes, a chunk of frames per task, so memory
  does not grow with the video: scan (planet detection: smoothed threshold at 25% of the peak,
  largest component, binary centroid, least-squares circle through the limb when the disc is cut
  by the frame edge; quality: mean squared Laplacian over the disc / disc signal^2, so haze does
  not change it), selection (no planet, radius off by > 15%, signal < 40% of the median:
  rejected with a reason; best `keep_percent` or `keep_frames` kept), reference (best frames
  registered by FFT cross-correlation refined by an upsampled DFT to 1/20 px, averaged twice),
  global alignment (same registration of every kept frame), multi-point alignment (AP grid on
  the disc where the reference has structure; per AP and frame normalised cross-correlation
  within +-search px with a parabolic sub-pixel peak, outliers against the neighbours dropped;
  the mean shift of every AP over all frames, the reference's own seeing distortion, taken
  off), stacking (each frame resampled once with global offset + smooth shift field: normalised
  Gaussian convolution on the AP grid and a cubic spline; mean, optionally brightness
  normalised; optional second pass with kappa-sigma clipping). Output: float32 FITS (DATE-OBS,
  DATE-AVG = mean time of the frames stacked, DATE-END, NCOMBINE, APSIZE, PLANCX/PLANCY/PLANRAD,
  ...) and a JSON record (rejections, per-frame quality and offsets, timing and throughput).
  Measured (tests/bench_planetary.py, 3000 frames 640x480 8-bit, 4 workers): scan 1800 fps,
  global alignment 680 fps, AP measurement 370 fps, stacking 340 fps; 7.8 s for 3000 frames at
  25% kept (about 52 s for 20 000 frames), 360 MB of anonymous memory over all processes.
* `core/sharpen.py`: a-trous B3-spline wavelets (6 layers, per-layer gain and soft-threshold
  denoise in units of the layer's MAD noise), Richardson-Lucy with a Gaussian PSF, export as
  float32 FITS and 16-bit PNG/TIFF (linear from the sky to the 99.99th percentile).
* `core/ephemeris.py`: Jupiter, Saturn and Mars from the JPL Keplerian elements (1800-2050) with
  light time and the IAU WGCCRE pole and prime meridian: RA/Dec, distance, diameter, pole
  position angle P (J2000 north and of date), sub-Earth latitude D_E, central meridian, phase
  angle; rotation rates (Jupiter System II 9h55m40.6s, Saturn 10h33m38s, Mars 24h37m22.7s).
  Accuracy against astropy's independent ephemeris and Meeus' worked examples: P and D_E within
  0.04 deg, positions within 6' (Mars 1.6').
* `core/derotation.py`: `DiscGeometry` (centre, equatorial radius, flattening, pole angle in the
  image, mirroring, D_E; `from_sky` takes a plate solution's rotation), closed-form orthographic
  projection of the spheroid both ways, `measure_geometry` (limb points at the steepest radial
  descent, circle fit in the pole frame scaled by the outline's axis ratio), `derotate` (each
  output pixel on the disc to latitude/longitude, turned by the rotation between the image and
  the reference time, back to the source pixel; limb-darkening correction from a fitted linear
  law) and `combine` (weighted mean of the derotated images with weights falling to 0 as the
  source point nears the limb, blended into the plain mean where no image saw a point well and
  along the output's limb; one common radius; off the disc nothing turns).
* `core/planetcapture.py`: `roi_for_planet` (ROI centred on the planet found in a frame of any
  ROI/binning, sized from its diameter plus drift margin, on the driver's 4-px grid) and
  `PlanetaryRecorder` (`snap_roi`: one full-sensor frame under its own owner token; `start`:
  holds the camera as "planetary:<n>", applies ROI/bits/exposure/gain, records the stream
  through `CameraDevice.open_stream` into a SER with mid-exposure UTC timestamps until the
  duration or frame count or `stop()`; reports frames, fps, dropped (driver queue), sequence
  gaps, frames missing against the programmed frame period, resyncs; a JSON sidecar
  `<video>.ser.json` with target, settings, ephemeris and these numbers). Videos go to
  `<storage root>/<night>/<target>/SER/`.

## Core modules (phase 6: guiding with the imaging camera)

* `core/mount.py`: `MountDevice.guide(owner, ra_ms, dec_ms, cancel)` is the only way to send guide
  moves. It needs the mount held (`acquire`/`release`, `mount.owner`), refuses while the mount slews
  (`MountBusy`) and blocks until the move is over. The holder ranks below everyone's slews: `goto`
  and `stop` cut its move short, send the stop commands first, and take the mount away. Position
  polling waits during a move. `guide_method`: "pulse" (`:Mg`, the hand box times the move; not
  confirmed on the AudioStar) or "timed" (`:RG#`, `:M<dir>#` ... `:Q<dir>#`, timed here; expected
  scatter about +-15 ms, 0.1" at 0.5x sidereal; the hand box's part of it is an assumption).
  LX200 commands of this kind are never answered, so the method cannot be detected: it is the
  setting `"method"` in `<config>/guiding.json`, and the Method box of the Guiding panel.
  Calibration fails with a hint to switch when the stars do not move. `SimLX200Port` turns its axes
  over the real duration of a move and can add Dec backlash, periodic error, timing scatter and a
  firmware that ignores `:Mg`; `clock` runs it on simulated time.
* `core/sequence.py`: `Sequencer.add_frame_hook(fn)`: fn(`SavedFrame`) runs on the sequence's thread
  after each saved frame and the next exposure waits for it. This is the handshake for corrections
  and dithers: the hook never needs the camera, sees the run's abort event, and cannot fail the run.
* `core/guidecal.py`: `Calibration` (image shift per second of guiding east and north; axis angles,
  rates, orthogonality, mirroring, backlash; RA scaled by cos(dec)) and `Calibrator` (steps east and
  west, north until the gears engage and N more, then south; steady drift and the backlash are
  unknowns of the least-squares fit). It belongs to the binning and guide method it was made with
  (another one: calibrate again) and to the camera rotation, which its RA axis implies: a plate
  solution of a camera frame more than 1.5 deg away turns it, one that is mirrored differently
  invalidates it. A camera turned without a new solution goes unnoticed until the errors grow.
* `core/guiding.py`: `Guider`. Sequences: each LIGHT frame is registered to the run's first; the
  offset gives one capped proportional correction before the next exposure (Dec reverses only for an
  error above `dec_reversal_px` and then gets the backlash added); every `dither_every` frames the
  aim moves to a random point within `dither_px` of the first frame's position, the sequence waits
  `settle_s`, and the next light frame tells whether it settled. A new ROI or binning starts a new
  reference. Streams: planetary recordings (their preview frames, `preview_fps`), live view or
  `guide_stream(FrameStream)`: the newest frame is measured on the guider's own thread (planet disc
  or star centroid) and the median position is steered back every `roi_interval_s`; frames exposed
  before the last correction ended are skipped. Guiding stops with a `guide.state` event when the
  target is lost, the error exceeds `max_error_px` or grows over 4 corrected frames, and on a goto
  or STOP; the sequence or recording itself goes on. Movement within an exposure is not corrected.

## GUI (phase 1)

Three workspaces (`gui/workspaces.py`; tabs, Ctrl+1..3), each with its own docks and remembered
layout: Capture (image; camera, mount, sequence, guiding, planetary), Plan (sky map in the centre; mosaic,
mount) and Process (image; sessions, calibration, stack, mosaic assembly, planetary). A new panel
is added with `MainWindow._dock` and listed in `WORKSPACES`. Panels sit in scroll areas, so they
never set the window's minimum size; `tests/test_gui_workspaces.py` checks that the image keeps
half the window at 1366x768 and that side panels fit their column (`gui/flow.py` has a wrapping
button row). The log is hidden until an error or its status-bar button opens it.

Dockable, persistent panels: image viewer (pyqtgraph: GPU LUT, histogram and
levels, zoom/pan, crosshair, star overlay with HFR), camera panel (connect, settings, live),
sequence panel (steps table, run/pause/abort, progress), calibration panel (master library with
match status for the current camera settings, build from files/folder or from the sequence step
just finished, delete, display-only live calibration), sessions panel (night/target/type tree,
sortable frame table with metrics and flags, HFR/stars/background over time, FITS header, accept/
reject with A/R/U, previous/next with P/N, open folder), stack panel (frames from a folder,
files or the Sessions selection; method, kappa, weights, normalisation, interpolation, reference,
calibration; run with progress and cancel; result shown in the viewer and saved under
`<storage root>/stacks/`; a live-stack toggle that shows the running stack in the viewer while a
sequence runs), log. Dark theme and a red night-vision mode.

Phase 2 additions: mount panel (connect, position, catalogue lookup, goto/sync, and a plate
solving group: solve exposure, tolerance, "Solve & sync", "Center on target" with iteration
progress, residual, field rotation and abort); "Solve" toolbar action (solves the image in the
viewer on a worker thread) and a toggleable solution overlay on the viewer (centre RA/Dec,
rotation, scale, north and east arrows; in the theme's accent colour, red at night; cleared when
the mount slews or a frame of another size arrives); the Equipment dialog offers the focal length
that the last solved scale implies. The camera panel's simulated camera can show "random stars"
or "sky at the simulated mount" (`mosaic --sim --sky`).
The plate-solving group's "Solver" box chooses the backend (saved; disabled while Pointing is
busy or a mosaic runs) and shows, in the theme's warning colour, why it cannot solve (no index
built, no solve-field).

Phase 4 additions: Mosaic panel (Tools > Plan a mosaic..., in the Plan workspace): a
gnomonic sky map around the plan centre in degrees (east left, north up) with catalogue ellipses
and labels, optional index stars (query-starkd through the shared `StarCatalogue`, off the GUI
thread, cached), the panels numbered in shooting order and coloured by state from the theme
(planned dim, current accent, done ok, failed error, skipped border; done panels drawn where they
were solved), the mount position and the last solved field. Controls: catalogue search, centre
(or the mount position), rows/cols, overlap, camera rotation ("Use last solution"), mosaic
rotation, panel field (profile + the Sequence panel's ROI/bin, or the last plate solution of a
camera frame, frozen once the plan is saved or run), fit to object, start corner, estimate,
visibility, save/load, and run/pause/abort/skip/redo/retry failed/reset with a per-panel table and
overall progress. While a mosaic runs, the controls that would fight it are disabled: Sequence
Start/Pause/Abort, the Mount panel (all but STOP), the Camera panel's settings, live view and
Disconnect, and the toolbar Solve; the Camera and Sequence panels and the Mount panel's solve buttons also follow `camera.owner`. The Sequence panel's LIGHT steps are the template shot at
every panel; plans are saved under `<storage root>/mosaics/` unless saved elsewhere.
Phase 4 additions: the "Mosaic assembly" panel (Tools > Assemble mosaic...): panel files or a
folder (stacking weight maps left out), each with its WCS status, a footprint map (pyqtgraph;
east left, north up; panel outlines in the accent colour, plate-solved ones in the warning colour,
the output frame dashed; all from `ctx.colors`, so red in night mode), output centre / scale /
rotation / north up, background matching, blending and feather width, interpolation, output file;
run with progress and cancel; the result in the viewer with its WCS as the solution overlay; a
16-bit stretched PNG/TIFF preview export.

Phase 5 additions: the Planetary panel (Tools > Planetary..., tabbed with the right-hand panels)
with three tabs. Record: target (Jupiter, Saturn, Mars with their ephemeris and expected disc
size from the profile's focal length, or any name), exposure, gain, 8/16-bit, "Find planet"
(the live frame if live view runs, else one full-sensor exposure) setting a ROI around it,
duration or frame count, record/stop with progress, fps and dropped frames, "Stack this video".
Stack: SER file, keep %, alignment-point size (automatic, global only, 24-128 px), sigma
clipping; run with progress and cancel (stack saved under `<storage root>/planetary/`); six
wavelet gain sliders with per-layer denoise and Richardson-Lucy iterations/sigma with a live
preview in the viewer (computed off the GUI thread, newest request wins); save as FITS + 16-bit
PNG/TIFF; "Add to derotation". Derotate: planet, stacks with their times (DATE-AVG) and
editable weights and the rotation each will get, orientation (north on screen + mirrored, or
from the last plate solution), reference time (weighted mean or chosen), combine, save. The
Record controls follow `camera.owner`, the camera connection and `mosaic.state`; colours come
only from the theme.

Phase 6 additions: the Guiding panel (Tools > Guiding..., tabbed with Camera and Mount): calibration
(exposure, field/star/planet, step; progress, abort; axis angles, rates in px/s and "/s,
orthogonality error, backlash, what it was made for), the correction settings with the method
choice, drift correction and dithering of sequences, guiding during recordings and on live view, a
plot of the RA and Dec errors with the corrections sent below it, RMS in arcsec, "Stop guiding".
Every control edits `GuideSettings` through `Guider.update`. RA is solid, Dec dashed and dimmer (at
night both are red).

## Later phases

2. Mount (Meade LX200 protocol: goto, sync, pulse guide) and plate solving (astrometry.net, then
   an own quad-hash solver on a Gaia catalog); centre-on-target; field rotation. Done, the
   built-in solver included: see "Core modules (phase 2)".
3. Registration and stacking; live stacking.
3. Registration and stacking; live stacking (done: see the core modules above).
4. Mosaic planning, capture (goto + solve per panel) and assembly (reprojection onto a common
   WCS, background matching, seam blending). Planning and capture done (see "Core modules
   (phase 4)"); assembly to do.
   WCS, background matching, seam blending). Assembly done: see "Core modules (phase 4)".
5. Planetary: lucky imaging (quality ranking, multi-point alignment, stacking, wavelets) and
   derotation of rotating planets. Done: see "Core modules (phase 5)".
6. Guiding with the main camera (drift correction between frames, ROI guiding). Done on simulators:
   see "Core modules (phase 6)"; the guide commands are still to be confirmed on the AudioStar.
