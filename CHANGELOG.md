# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-07

### Added
- Seven engines vendored as verbatim copies with a manifest of versions and hashes
  (`tools/vendor_engines.py`, `lithosim.engines.intact()`): source, collector, mask,
  projection optics, stages, stochastic resist, thermal and vacuum.
- `Scanner`, a multirate orchestrator with the engines' own contract (`initialize`,
  `advance`, `observe`, `checkpoint`, `restore`). One macro step is one wafer: dose →
  scan speed → mirror heating → wavefront → image stack (recomputed only when the
  wavefront has moved by more than a tolerance) → stage record → pulse train →
  exposure integral → resist → metrics.
- Couplings that can each be switched off: stage motion into the exposure, absorbed
  light into the mirror and its deformation into the optics, pulse-energy noise into
  the dose; external inputs for a focus offset, extra heat, a dose scale and stage
  wrenches.
- Optional dose control that holds the printed CD as a relaxed fixed-point iteration
  per wafer, with a residual tolerance, an iteration limit, a limited correction
  range and flags for non-convergence and for a pattern that no longer prints.
- Energy ledger from the laser to the wafer with a closure check, and the dose,
  scan speed, exposure time and throughput that follow from it.
- Named coordinate frames with homogeneous transforms that refuse to be composed out
  of order, the reticle-to-wafer image map, and a schematic beam path whose mirrors
  obey the law of reflection.
- Adapters at the hand-overs, each with a validation check: reticle layout from
  wafer-frame rectangles with the inversion and magnification, removal of the rigid
  image shift before the resist. A 5 % band-integration error found at the source →
  collector hand-over was fixed in the collector engine itself (its 0.1.1) and vendored
  back, so no adapter is needed there.
- Scene description (`lithosim-scene/1`) with every object marked simulated,
  interpolated or decorative, and a browser viewer on three.js: orbit, exploded view,
  section cut, selection with the simulated facts of a part, timeline of the stages,
  local views of image, exposure, resist, wavefront and mirror temperature, energy
  bars, comparison with the previous run. Available served or as one self-contained
  HTML file.
- Local run service (Tornado): `POST /runs`, status, pause, resume, cancel, artifacts,
  scene, and progress over a WebSocket; one worker, a bounded queue, loopback only.
- CLI `lithosim {run, validate, info, serve, view}`; run folders with manifest, CSV,
  HDF5, checkpoint, scene, viewer and figures.
- Validation suite of the integration (components, contracts, frames, energy,
  exposure, thermal, scanner, scene) and `--engines` to re-run all seven engine suites
  on the vendored copies.
- Studies behind every README number, a ten-tab Streamlit app with the embedded
  viewer, tests (library, service, AppTest, Playwright) and CI.

### Known limitations
- Thin-mask model only in the coupled run; one heated mirror at an assumed pupil
  plane; the beam path is a schematic, not a lens design; one site of one field is
  exposed per wafer. See the README.
