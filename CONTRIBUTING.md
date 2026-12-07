# Contributing

Thanks for your interest. Bug reports, corrections to a hand-over between engines,
new couplings (with a check that they reduce to the uncoupled machine when switched
off), a real lens design for the beam path, measured data to compare against, viewer
improvements, new validation cases and documentation fixes are all welcome.

## Development setup

You need Python ≥ 3.11. Everything is pure Python (NumPy, SciPy, h5py, Pint, pandas,
matplotlib, PyYAML); the run service needs Tornado. The 3-D viewer is plain
JavaScript with a vendored copy of three.js and has no build step.

```bash
git clone https://github.com/CommonCapital/LithoSim.git
cd LithoSim
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Before you open a pull request

```bash
ruff check . && ruff format --check .        # lint and formatting
pytest                                        # library, service, CLI, AppTest
lithosim validate                             # hand-over, conservation and reproducibility checks
playwright install chromium && pytest -m e2e  # browser tests of the app and the viewer
```

## Ground rules

- **The engines are copies.** `src/lithosim/engines/` holds verbatim copies of seven
  independent projects, with a manifest of their hashes. Do not edit them here: fix
  the engine in its own repository, then run `python tools/vendor_engines.py`. A
  check fails when a copy differs from the manifest.
- **Adapters, not patches.** When two engines disagree at a hand-over, the fix goes
  into an adapter in `lithosim` with a validation check that shows the disagreement
  and its size, and the README says so.
- **Units.** Everything inside the package is SI. Unit strings such as `"32 nm"` are
  accepted only at the configuration boundary.
- **Every coupling can be switched off**, and with all of them off the run must
  print exactly what the cold, still machine prints.
- **Reproducibility.** Random numbers come only from generators seeded by the seed
  and the wafer index, so that a run restarted from a checkpoint continues bit for
  bit. Do not draw from a global generator.
- **Say what is simulated.** Every object in the 3-D view declares whether it is
  simulated, interpolated or decorative. Nothing decorative may look like a result.
- **Report numbers honestly.** If a change moves a README number, regenerate it with
  `make studies` and say so in the pull request, including when it gets worse.
- Update `CHANGELOG.md` under *Unreleased*.

By contributing you agree that your work is released under the MIT licence and that
you follow the [Code of Conduct](CODE_OF_CONDUCT.md).
