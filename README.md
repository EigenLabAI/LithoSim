# LithoSim

[![CI](https://github.com/CommonCapital/LithoSim/actions/workflows/ci.yml/badge.svg)](https://github.com/CommonCapital/LithoSim/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)

An open model of a whole **EUV exposure tool**: seven independently built and tested
physics engines advanced together, with an interactive 3-D view of the machine.

A laser pulse hits a tin droplet; the plasma radiates; a collector gathers the light;
an illuminator sends it to a reflective mask; six mirrors image the mask onto a wafer
that moves under a slit while the mask moves the other way; a resist turns the
exposure into a pattern. Each of those steps has its own simulator. LithoSim is what
happens between them:

* **Coupling.** The dose sets the scan speed; the scan speed sets how long the light
  is on; the absorbed light heats a mirror; the deformed mirror changes the image;
  the stages blur and displace it while pulse energies fluctuate; the resist prints
  what is left; an optional controller corrects the dose and closes the loop.
* **A multirate orchestrator** with the engines' own contract (`initialize`,
  `advance`, `observe`, `checkpoint`, `restore`): seconds for heat, 10 kHz for the
  stages, 50 kHz for the pulses, one macro step per wafer, a relaxed fixed-point
  iteration where a loop closes inside a wafer.
* **An energy ledger** that follows every watt from the laser to the wafer.
* **Explicit frames** (machine, mask, wafer, viewer) whose transforms carry their
  names and refuse to be mixed.
* **Reproducibility.** The same configuration and seed give the same numbers bit for
  bit, with or without the viewer, and a run restarts from a checkpoint bit for bit.
* **A 3-D viewer** in the browser (three.js) with a local run service: orbit, zoom,
  exploded view, section cut, click a part to see what was computed for it, change
  parameters and start, pause or cancel a run, replay the stages, compare two runs.

The model is **verified, not validated**. The hand-overs between engines, the
conservation of energy, exact limits and reproducibility are checked (106 checks
here, and 364 more in the engines' own suites, see [Validation](#validation)).
Nothing is compared with a measured scanner. Mirror counts, losses, stage parameters
and the beam path are illustrative, and **no number here is a claim about any
product**. The machine shown in the viewer is an original drawing for orientation:
its frame, vessels, cabinets and pipework are decorative and are labelled so (see
[Limitations](#limitations)).

<p align="center"><img src="docs/images/app_viewer.png" width="900" alt="The LithoSim viewer: a cut-open machine with the source vessel on the left, the violet beam through illuminator and projection mirrors, the wafer stage and the wafer handler, next to the run panel"></p>

## Contents

- [Headline results](#headline-results)
- [Quick start](#quick-start)
- [The viewer](#the-viewer)
- [Interactive app](#interactive-app)
- [How it is put together](#how-it-is-put-together)
- [Physics and mathematics](#physics-and-mathematics)
- [Results](#results)
- [What integration found](#what-integration-found)
- [Validation](#validation)
- [Project layout](#project-layout)
- [Limitations](#limitations)
- [Related projects](#related-projects)
- [References](#references)
- [Citing, contributing, licence](#citing-contributing-licence)

## Headline results

Default machine unless stated: 5 kW of drive laser at 50 kHz, a 4 + 6 mirror system at
NA 0.33 with dipole illumination, 16 nm lines at 32 nm pitch, a 26 × 2 mm slit, one
heated projection mirror of ULE at its zero crossing, three wafers of 96 fields.

1. **Five kilowatts of laser put a third of a watt on the wafer.** 4999.5 W of laser
   → 249.4 W of in-band EUV → 68.3 W in band at the intermediate focus → 0.364 W on
   the wafer through a clear mask (73 ppm), 0.115 W through the line pattern. The
   ledger closes to rounding.
2. **The dose fixes the machine's rhythm.** Dose to size is 21.9 mJ/cm², so the scan
   runs at 63.9 mm/s, a point is exposed for 31.3 ms by about 1565 pulses, and the lot
   moves at 55.7 wafers per hour.
3. **Small errors add; large ones do not.** On the default machine the CD error with
   stage, heating, dose noise and a 30 nm focus offset all on is 0.0584 nm, and the
   sum of the four single effects is 0.0577 nm. With a fused-silica mirror the same
   comparison gives 13.1 nm against 2.66 nm: heating and defocus multiply.
4. **The mirror substrate decides the lot.** Over 25 wafers the wavefront error grows
   to 0.058 nm rms on ULE at its zero crossing, 1.9 nm with the zero crossing 30 K low
   and 18.5 nm on fused silica, where the pattern stops printing after 11 wafers.
5. **Dose feedback is a fixed point, and it has limits.** Holding the CD on the
   fused-silica machine takes 3 iterations per wafer on average, keeps the CD within
   0.1 nm for ten wafers, fails to converge on three, and cannot save wafer 11.
6. **Averaging over pulses is not what sets the dose noise.** The source engine's
   pulse-to-pulse dose controller makes successive pulses anticorrelated, so the dose
   error of an exposure is 2.3 × 10⁻⁵, about 35 times below what 4.3 % per pulse
   over 1565 independent pulses would give.
7. **Integration found a real bug, now fixed at its source.** On the source engine's
   spectral grid the collector engine read the in-band power 5.0 % high (261.8 W for
   249.4 W sent). The collector engine was corrected (its version 0.1.1) and now reads
   249.5 W; a check here guards the hand-over.
8. **A whole lot in seconds.** 12 s of setup and 0.86 s per wafer on a laptop.

## Quick start

```bash
git clone https://github.com/CommonCapital/LithoSim.git
cd LithoSim
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

lithosim validate                                   # 106 checks, about 2 min
lithosim validate --engines                         # plus the seven engine suites
lithosim run --config configs/default.yaml --out runs/default
lithosim serve                                      # viewer on http://127.0.0.1:8765
make test                                           # library, service, CLI and app tests
make app                                            # Streamlit front end
make studies                                        # every table and figure below
```

`lithosim run` writes `manifest.json` (config, hash, seed, versions, engine hashes,
metrics), `wafers.csv`, `ledger.csv`, `scanner.h5` (images, exposure, resist, window,
wavefront), `checkpoint.json`, `scene.json`, `viewer.html` (the 3-D view of that run
as one self-contained file) and five figures. `lithosim run --resume
runs/default/checkpoint.json` continues a lot.

From Python:

```python
from lithosim import config, scene, viewer_export
from lithosim.scanner import Scanner

scanner = Scanner()
state = scanner.initialize(config.merged({"lot": {"wafers": 4}, "seed": 7}))
scanner.step(state)  # one wafer
snapshot = scanner.checkpoint(state)  # restart from here with scanner.restore
scanner.advance(state, {"focus_offset": 20e-9})  # the rest, 20 nm out of focus
for r in state.records:
    print(r["wafer"], r["cd_m"], r["placement_m"], r["wavefront_rms_m"], r["flags"])
print(scanner.observe(state)["wafers_per_hour"])
viewer_export.write("lot.html", scene.build(state))  # open in any browser
```

Configuration is YAML with unit strings (`"32 nm"`, `"22 mJ/cm^2"`); everything
inside is SI. Three configurations are included: `default.yaml`, `hold_cd.yaml` (hot
mirror with dose feedback) and `contacts.yaml` (24 nm holes with stochastic resist
trials).

## The viewer

`lithosim serve` starts a local service and opens the machine in the browser.

| | |
|---|---|
| Look | Drag to orbit, scroll or use + and − to zoom, double-click a part to fly to it; view presets for the whole machine, the source, the optics, the reticle and the wafer stage |
| Take apart | Exploded view, a section cut at the scan plane, machinery on or off, beam on or off |
| Ask | Click a part: what it is, which engine computed it, the numbers of this run |
| Run | Presets and parameters (pattern, pitch, illumination, NA, focus, mirror substrate and zero crossing, stage bandwidth, dose control, the three couplings, wafers, stochastic trials, seed); start, pause, resume, cancel; live progress |
| Replay | The stage record of the last wafer against machine time, with the exposure window |
| Compare | The previous run stays next to the new one in the summary and the lot chart; earlier runs can be reloaded |
| Local views | Aerial image, exposure, resist, pupil wavefront, mirror temperature, each with a scale bar and never at machine scale |

<p align="center"><img src="docs/images/app_viewer_optics.png" width="900" alt="Close view of the optics: mirror cells with actuators and the beam between them"></p>

Every object declares one of four fidelities, and "Colour by fidelity" paints the
machine by them:

| Fidelity | Meaning | Examples |
|---|---|---|
| simulated | computed by an engine | plasma, collector and its rays, mask, wafer, both stages, the heated mirror, the slit |
| interpolated | simulated values resampled for display | local views |
| schematic | optically consistent placement, not an optical design | the other mirrors, the beam envelope |
| decorative | for orientation only | frame, enclosure, vessels, mirror cells, cabinets, hoses, wafer handler |

The viewer holds no physics: it draws a scene description (`lithosim-scene/1`) that
the Python side writes, and the only thing it computes is linear interpolation of
stage poses between stored samples. The run service binds to the loopback interface,
runs one job at a time with a bounded queue, validates every configuration against
the model bounds, and serves artifacts by name only.

| Endpoint | |
|---|---|
| `POST /runs` | start a run from a JSON configuration (201, or 400/413/429) |
| `GET /runs`, `GET /runs/{id}` | list, status and metrics |
| `POST /runs/{id}/pause`, `/resume`, `/cancel` | control |
| `GET /runs/{id}/artifacts[/{name}]`, `/scene` | results |
| `WS /runs/{id}/events` | setup, phase, wafer and state events with machine time |

## Interactive app

`make app` (or `streamlit run app/streamlit_app.py`) opens a ten-tab front end in
which every number is solved live from the sidebar.

| Tab | What it does |
|---|---|
| Overview | CD, placement, dose, scan speed, throughput, heating; the engines and their hashes |
| Energy | The ledger from laser to wafer as a chart and a table |
| Lot | CD, placement, wavefront and dose wafer by wafer; CSV download |
| Exposure | Aerial image, integrated exposure and printed resist; stochastic statistics |
| Stage window | Image motion, focus and pulse energy over one exposure window |
| Mirror heating | Temperature, wavefront map and Zernike terms handed to the optics |
| 3-D view | The viewer, embedded, for the run on the page |
| Validation | The committed checks; re-run three groups |
| Studies, Theory | Committed figures and tables; the equations |

<p align="center"><img src="docs/images/app_overview.png" width="900" alt="The Overview tab of the app"></p>

The app and the viewer are tested three ways: headlessly with Streamlit's `AppTest`
(7 tests), in a real browser with Playwright (8 tests, `make e2e`, including a
run started from the viewer and the stand-alone HTML opened from disk with the
network watched), and by hand.

## How it is put together

```
laser pulse ─► plasma ─► collector ─► illuminator ─► mask ─► projection ─► exposure ─► resist ─► CD, placement
  source        source    collector    (ledger)      mask    projection    lithosim    resist
                                                               ▲              ▲  ▲
                 vacuum ─► gas transmission ───────────────────┤              │  │
                 ledger ─► absorbed power ─► thermal ─► Zernike┘              │  │
                 stage engine ─► image motion and focus, 10 kHz ──────────────┘  │
                 source engine ─► pulse energies, 50 kHz ────────────────────────┘
                 printed CD ─► dose controller ─► dose ─► scan speed ─► (all of the above)
```

**The engines are copies.** `src/lithosim/engines/` holds verbatim copies of seven
independent projects (22 400 lines), made by `tools/vendor_engines.py` together with
a manifest of versions and hashes. `lithosim info` prints it, every run records it,
and a check fails if a copy has been edited. Nothing in an engine imports another
engine; they meet only in `lithosim`.

| Engine | Role here | Lines |
|---|---|---|
| `euv_source` | pulse energy balance, spectrum, angular emission, pulse train with jitter and dose control | 2692 |
| `euv_collector` | ray trace of the collector, power at the intermediate focus | 2263 |
| `euv_mask` | multilayer reflectance and the field reflected by the pattern | 3682 |
| `euv_projection` | partially coherent imaging with Zernike aberrations, throughput | 3533 |
| `euv_stage` | both stages in six degrees of freedom, image motion | 4362 |
| `stochastic_resist` | photons, acids, bake, development, metrology | 2206 |
| `thermal_vacuum` | mirror heating and deformation, reduced model, vacuum network | 3680 |

**Adapters, not patches.** Where two engines disagree at a hand-over, the fix is an
adapter in `lithosim` with a check that shows the disagreement and its size.

## Physics and mathematics

Each engine's physics is documented in its own repository. What follows is the part
that only exists once they are joined.

### 1. Energy ledger

Every element $k$ receives $P_k$ and passes $P_{k+1} = \eta_k P_k$; what it does not
pass is booked to a named sink. The ledger closes when

```math
P_\mathrm{laser} = P_\mathrm{wafer} + \sum_k \left(P_k - P_{k+1}\right).
```

Source and collector efficiencies come from their engines, the mask reflectance from
the mask engine, the fraction of the diffracted light that passes the pupil from the
projection engine, the gas transmission from the vacuum engine. The reflectance of
the ten mirrors (0.67 each), the spectral filter (0.8), the pellicle (0.83 per pass)
and the field and slit apertures (0.6) are assumed and marked illustrative.

### 2. Dose, scan speed, exposure time

With irradiance $I = P_\mathrm{wafer} / (w h)$ in a slit of width $w$ and height $h$,
a point is exposed while the slit passes over it:

```math
t_\mathrm{exp} = \frac{h}{v}, \qquad D = I\, t_\mathrm{exp} \quad\Rightarrow\quad v = \frac{I h}{D}.
```

The dose $D$ that prints the target CD on the cold, still machine is found by
bisection with the resist engine. It sets $v$, the number of pulses per point
$N = f_\mathrm{rep} t_\mathrm{exp}$, and the time per wafer.

### 3. Exposure of a moving image

Let stage sample $j$ in the exposure window of a point carry the image displacement
$\mathbf{e}_j$, focus error $z_j$, slit weight $w_j$ ($\sum_j w_j = 1$) and relative
pulse energy $q_j$. The resist receives

```math
E(\mathbf{x}) = \sum_j w_j\, q_j\, I(\mathbf{x} - \mathbf{e}_j;\, z_j).
```

The displacement is applied in Fourier space, $\hat I(\mathbf{k})\, e^{-i \mathbf{k}\cdot\mathbf{e}_j}$,
exact on a periodic tile; the focus dependence is interpolated linearly in a stack of
nine images over ±80 nm. The image displacement combines both stages through the
image map of section 6. The moving average $\mathrm{MA} = \sum_j w_j \mathbf{e}_j$
displaces the pattern; the moving standard deviation lowers the contrast of a grating
of pitch $p$ by

```math
\left| \sum_j w_j\, e^{2 \pi i\, e_j / p} \right| \approx \exp\left( - \frac{2 \pi^2\, \mathrm{MSD}^2}{p^2} \right).
```

Pulses are assigned to stage samples by their time stamps, so timing jitter and
energy noise of the source enter sample by sample.

### 4. Mirror heating and the wavefront

The power absorbed by the heated mirror is read from the ledger. Its temperature is
advanced in the thermal engine's reduced modal basis,

```math
\dot a_m = - \frac{a_m}{\tau_m} + b_m\, P_\mathrm{abs}(t),
```

with the light on during the exposures of a wafer and off during the exchange. The
footprint of the light on the mirror is the illumination pupil (the mirror is assumed
to sit at a pupil plane). The surface deformation $s$ becomes a wavefront error
$W = 2 s \cos\theta_i = \sum_j c_j Z_j$ in Noll-ordered Zernike polynomials; piston
and tilt are removed, the rest goes to the projection engine. For a material with a
zero crossing of its expansion, $\alpha(T) \approx \alpha' (T - T_\mathrm{zc})$, the
deformation is second order in the temperature rise at $T_\mathrm{zc}$. The image
stack is recomputed only when some coefficient has moved by more than a tolerance
(2 pm) since the last refresh.

### 5. Fixed point of a wafer under dose control

Holding the CD closes a loop inside one wafer:

```math
D \;\to\; v \;\to\; t_\mathrm{exp} \;\to\; P_\mathrm{abs}(t) \;\to\; c_j \;\to\; \mathrm{CD} \;\to\; D .
```

With $u = \ln (D / D_0)$ the step is a relaxed Newton iteration,

```math
u_{n+1} = u_n - \omega\, \frac{\mathrm{CD}(u_n) - \mathrm{CD}_\mathrm{target}}{\partial\, \mathrm{CD} / \partial u},
```

with the slope from the cold machine, $\omega$ halved whenever the residual grows, a
relative tolerance of 10⁻³, at most 8 iterations and a correction limited to between
0.5 and 2. A wafer that does not meet the tolerance is flagged
`fixed_point_not_converged`; one whose pattern no longer prints is flagged
`pattern_not_resolved` and leaves the correction where it was.

### 6. Frames

A transform $\mathbf{x}_b = R\, \mathbf{x}_a + \mathbf{t}$ carries the names of its two
frames; composing two whose names do not chain raises an error, as does a reflection.
The projection images the reticle onto the wafer four times smaller and inverted:

```math
\mathbf{x}_\mathrm{wafer} = - \tfrac14\, \mathbf{x}_\mathrm{mask}, \qquad \Delta z_\mathrm{wafer} = \tfrac{1}{16}\, \Delta z_\mathrm{mask}.
```

The beam path of the viewer is a chain of points from the intermediate focus to the
wafer; each mirror normal follows from the law of reflection,
$\hat{\mathbf{n}} \propto \hat{\mathbf{d}}_\mathrm{out} - \hat{\mathbf{d}}_\mathrm{in}$,
the chief ray meets the mask at 6° and the wafer along its normal.

### 7. Orchestration and reproducibility

One macro step is one wafer. Within it: thermal (seconds), optics (on demand), stage
(10 kHz), source (50 kHz), exposure and resist (once), feedback (iterated). Random
numbers come only from generators seeded by the seed and the wafer index
($s + 7919\,w$ for the stages, $s + 104729\,(w+1)$ for the pulses), never from a
shared stream, which is what makes a restart continue bit for bit. A cancel request
is honoured between phases.

## Results

All numbers come from `experiments/lithosim_studies.py` (`make studies`); tables are in
`results/`, the headline numbers in `results/summary.json`.

### Where the light goes

<p align="center"><img src="docs/images/ledger.png" width="820" alt="Power arriving at each element from the laser to the wafer, on a logarithmic axis"></p>

| Stage | Power [W] | Lost to |
|---|---|---|
| Drive laser on the droplet | 4999.5 | 1002 W not absorbed |
| Plasma | 3997.2 | 768 W ion kinetic energy, 29 W left in the plasma |
| Radiated | 3200.0 | 1810 W miss the collector |
| On the collector | 1389.7 | 1241 W in the coating |
| At the intermediate focus | 148.7 | 80.4 W out of band |
| In band at the intermediate focus | 68.3 | filter, four mirrors, apertures, pellicle |
| On the mask | 6.02 | 3.85 W in blank and absorber (line pattern) |
| After the first projection mirror | 1.32 | 0.47 W at the pupil stop |
| On the wafer | 0.115 | |

The heated mirror absorbs 0.653 W while exposing. Residual gas takes 0.18 %.

### Are the error sources additive?

A full 2⁴ factorial: stage motion, mirror heating, dose noise and a 30 nm focus
offset, each off or on, three seeds, third wafer of the lot.

<p align="center"><img src="docs/images/factorial.png" width="900" alt="CD error of the coupled run next to the sum of single effects for all fifteen combinations, on two machines"></p>

| Machine | All four on | Sum of the four single effects | Interaction |
|---|---|---|---|
| ULE at its zero crossing | 0.0584 nm | 0.0577 nm | 0.0007 nm |
| Fused silica | 13.13 nm | 2.66 nm | 10.48 nm |

On the default machine every effect is small against the process window, and the
largest interaction of any combination is 0.0013 nm: a budget that adds
contributions is accurate to about 2 %. On the hot machine the heating alone costs
2.6 nm and the focus offset alone 0.045 nm, but together 13.3 nm: the mirror has
already moved best focus, and the offset pushes the image down the steep side of the
focus curve. An additive budget is wrong there by a factor of five. Single effects on
the default machine: focus 0.045 nm, stage 0.013 nm (seed scatter 0.004 nm), dose
noise −0.0003 nm, heating −0.0002 nm. Placement follows the stage alone (−0.23 nm
for these seeds; 0.26 nm standard deviation over 16 sites).

### A lot on three mirrors

<p align="center"><img src="docs/images/lot.png" width="900" alt="Wavefront error, CD error and dose correction over 25 wafers for three mirror substrates and with dose feedback"></p>

| Mirror 1 substrate | Wavefront after 25 wafers | CD error | Wafers printed |
|---|---|---|---|
| ULE at its zero crossing | 0.058 nm rms | 0.0006 nm | 25 |
| ULE, zero crossing 30 K low | 1.90 nm rms | 0.025 nm | 25 |
| Fused silica | 18.5 nm rms | up to 9.4 nm | 11 |
| Fused silica, dose holds CD | 18.7 nm rms | within 0.1 nm for 10 wafers | 11 |

The mirror's peak temperature rises by 3.4 K in all cases; its slowest time constants
are 113, 13 and 4 minutes, so a lot never reaches steady state. What differs is how
much the substrate expands. Two details are worth knowing. First, 1.9 nm rms of
wavefront error costs only 0.025 nm of CD here: the dipole puts the two beams that
form a 32 nm pitch at mirror-image points of the pupil, where an even aberration has
the same phase, so the image hardly notices it. A different pitch or illumination
would. Second, the dose controller holds the CD as long as there is an image to
steer; on wafer 11 the contrast is gone and no dose brings the lines back. Three of
the first eleven wafers did not reach the tolerance in eight iterations, because the
slope the controller uses is that of the cold machine.

<p align="center"><img src="docs/images/wavefront.png" width="820" alt="Wavefront error in the pupil for the fused-silica mirror after six wafers, and its largest Zernike terms"></p>

### What one exposure sees

<p align="center"><img src="docs/images/window.png" width="820" alt="Image displacement, focus error and pulse energy over one exposure window"></p>
<p align="center"><img src="docs/images/exposure.png" width="900" alt="Aerial image, integrated exposure, printed resist and a cut through both"></p>

Over 16 sites (8 seeds, 2 wafers): moving standard deviation 0.88 nm in the scan
direction, CD error 0.031 ± 0.026 nm, placement scatter 0.26 nm, and the printed
placement equals the moving average of the image motion to 0.006 nm.

| Source | Pulse energy σ | Dose error of an exposure (σ over 40 windows) | $\sigma / \sqrt{N}$ | Lag-1 correlation |
|---|---|---|---|---|
| Dose control on (default) | 4.3 % | 2.3 × 10⁻⁵ | 1.1 × 10⁻³ | −0.41 |
| Dose control off | 3.3 % | 7.6 × 10⁻⁴ | 8.3 × 10⁻⁴ | 0.00 |

### Stochastic resist on the coupled exposure

| Case (24 trials per wafer) | Mean CD | CD σ between trials | LER (3σ) | LWR (3σ) |
|---|---|---|---|---|
| Machine still and cold | 19.82 nm | 0.28 nm | 4.53 nm | 6.47 nm |
| All couplings on | 19.94 nm | 0.32 nm | 4.60 nm | 6.60 nm |

At this dose the resist's own statistics dominate everything the machine adds. The
3.8 nm between the stochastic mean and the 16 nm of the deterministic model, and the
bridged spaces in most trials, are the bias the
[Stochastic Resist Simulator](https://github.com/CommonCapital/Stochastic-Resist-Simulator)
reports and explains on its own; it is not produced by the coupling.

### Holding the optics between refreshes

Default machine, 25 wafers, heating only:

| Refresh tolerance | Image stacks computed | Largest CD difference from exact | Wall time |
|---|---|---|---|
| 0 pm | 25 | 0 | 14.9 s |
| 2 pm (default) | 15 | 0.00004 nm | 14.0 s |
| 10 pm | 3 | 0.00017 nm | 12.7 s |
| 50 pm | 0 | 0.00057 nm | 12.5 s |

The approximation is harmless here and saves little: imaging is not what the time
goes on.

### Runtime

Apple M1, 8 GB, one process: source 3.8 s, collector 2.4 s, dose to size 5.0 s,
thermal model 0.6 s, then 0.86 s per wafer; 14.4 s for three wafers.

## What integration found

Putting independently validated engines together turned up things none of their own
suites could.

1. **A 5 % band-integration error at the source → collector hand-over.** The
   collector engine summed the whole quadrature weights of the spectral nodes inside
   the 2 % band, so each edge node also carried the half interval outside it. On its
   own uniform grid that cost 1.8 %; on the source engine's grid, fine inside the band
   and coarse outside, it read 261.8 W for 249.4 W. The fix was made in the
   [EUV Collector Simulator](https://github.com/CommonCapital/EUV-Collector-Simulator)
   (version 0.1.1 integrates over the band itself) and vendored back; the hand-over
   now agrees to 0.06 % (249.5 W, the rest being the two engines' different
   quadratures), and a check asserts that the result does not depend on where the
   grid has its nodes.
2. **Periodic optics, walled resist.** The projection engine images a periodic tile;
   the resist engine closes its tile with no-flux walls. A pattern displaced inside
   the tile therefore prints differently from the same pattern centred (0.02 nm of
   placement for a 2 nm shift). The scanner removes the rigid part of the motion
   before the resist and adds it to the measured positions afterwards, which is exact
   for a periodic pattern.
3. **Grid conventions.** Mask and resist engines place pixel centres differently and
   the image is inverted; `patterning.mask_layout` builds the reticle from
   wafer-frame rectangles, and a check prints an off-centre line where it was drawn
   (0.002 nm).
4. **The source's dose controller matters downstream** (table above): a dose budget
   built on independent pulses would overstate the noise 35 times.
5. **A controller needs an image.** The first long lot with dose feedback divided by
   a CD that no longer existed. The scanner now flags the wafer and holds the dose.

## Validation

`lithosim validate` runs 106 checks of the integration; `--engines` adds the seven
engine suites on the vendored copies (source 33, collector 25, mask 45, projection
78, stage 119, resist 26, thermal and vacuum 38: 364 checks, all passing). A value
must stay under its limit (`<=`) or reach it (`>=`).

| Group | Checks | What it establishes |
|---|---|---|
| components | 3 | the seven copies match their manifest; one wavelength everywhere |
| contracts | 18 | each hand-over agrees on quantity, unit, sign, frame and sampling |
| frames | 15 | proper rotations, refusal of mismatched frames, law of reflection, 6° at the mask, telecentric at the wafer |
| energy | 12 | the ledger closes and equals the projection engine's own throughput; dose = irradiance × time |
| exposure | 15 | still machine exact, whole-pixel shift exact, fading equals the closed form and the stage engine's own blur, pulse binning conserves energy |
| thermal | 10 | reduced model against full steady state, cooling, footprint, defocus moves best focus by $4\sqrt{3}\,c_4/\mathrm{NA}^2$ |
| scanner | 22 | identical records for identical seeds, bit-for-bit restart from disk, couplings off equals the cold still machine, fixed point converges, cancel, bounds |
| scene | 11 | every object declares a fidelity, local views decode, the stand-alone page loads nothing from the network |

<details>
<summary>All 106 checks (all passing)</summary>

| # | Check | Value | Limit |
|---|---|---|---|
| 1 | components: all seven engine copies match their manifest hash | 0 | ≤ 0 |
| 2 | components: seven engines are present | 7 | ≥ 7 |
| 3 | components: the four optical engines use the same wavelength [m] | 0 | ≤ 0 |
| 4 | source -> collector: in-band power received vs sent (relative) | 5.7e-04 | ≤ 0.002 |
| 5 | source -> collector: the band integral does not depend on where the source's grid has its nodes | 0 | ≤ 1.0e-12 |
| 6 | source -> collector: total radiated power received vs sent (relative) | 6.6e-05 | ≤ 0.001 |
| 7 | source -> collector: angular weight integrates to 1 over the sphere | 0 | ≤ 1.0e-09 |
| 8 | collector: power budget closes [W] | 2.3e-13 | ≤ 1.0e-09 |
| 9 | mask -> projection: an off-centre line is imaged where it was drawn [m] | 1.7e-24 | ≤ 2.0e-11 |
| 10 | mask -> projection: on the reticle the same line sits at -4 x (inverted, magnified) [m] | 0 | ≤ 5.0e-10 |
| 11 | mask -> projection: a mask drawn at the wrong magnification is refused | 1 | ≥ 1 |
| 12 | mask -> projection: a clear mask images to 1 (normalisation) | 2.2e-16 | ≤ 1.0e-12 |
| 13 | thermal -> projection: Zernike polynomials of the two engines agree, Noll 1-36 | 0 | ≤ 1.0e-12 |
| 14 | thermal -> projection: the polynomials are orthonormal (Monte Carlo mean square - 1) | 0.184 | ≤ 0.25 |
| 15 | stage -> exposure: magnification and inversion equal the frames' image map | 0 | ≤ 0 |
| 16 | projection -> resist: image and resist tile have the same shape | 0 | ≤ 0 |
| 17 | projection -> resist: pixel size handed over [m] | 0 | ≤ 1.0e-18 |
| 18 | projection -> resist: the still machine prints the drawn CD at dose to size [m] | 9.9e-15 | ≤ 1.0e-11 |
| 19 | projection -> resist: and places it where it was drawn [m] | 2.2e-12 | ≤ 1.0e-11 |
| 20 | vacuum -> optics: gas transmission lies in (0, 1] | 0.998 | ≤ 1 |
| 21 | vacuum -> optics: every link is in molecular flow (model validity) | 0 | ≤ 0 |
| 22 | frames: every transform is a proper rotation | 4.4e-16 | ≤ 1.0e-12 |
| 23 | frames: transform then inverse returns the point [m] | 3.9e-16 | ≤ 1.0e-12 |
| 24 | frames: composing transforms whose frames do not chain is refused | 1 | ≥ 1 |
| 25 | frames: source -> machine -> viewer puts the second focus on the intermediate focus [m] | 0 | ≤ 1.0e-12 |
| 26 | frames: collector rays in the machine frame have equal path plasma -> mirror -> focus (ellipse) [m] | 1.1e-15 | ≤ 1.0e-09 |
| 27 | frames: plasma to intermediate focus equals the collector's focal distance [m] | 0 | ≤ 1.0e-12 |
| 28 | frames: law of reflection at the mask and every schematic mirror | 2.2e-16 | ≤ 1.0e-12 |
| 29 | frames: chief ray meets the mask at 6 degrees [rad] | 4.4e-16 | ≤ 1.0e-12 |
| 30 | frames: mask normal points down the mask frame's z axis | 0 | ≤ 1.0e-12 |
| 31 | frames: chief ray reaches the wafer along the normal (telecentric) | 0 | ≤ 1.0e-12 |
| 32 | frames: largest incidence angle on a schematic mirror [deg] | 35.2 | ≤ 40 |
| 33 | frames: wafer -> mask -> wafer image map round trip [m] | 0 | ≤ 1.0e-18 |
| 34 | frames: longitudinal magnification is 1 / (Mx My) | 0 | ≤ 1.0e-15 |
| 35 | frames: stage pose transform, small rotation about z moves a point by r theta [m] | 1.7e-20 | ≤ 1.0e-12 |
| 36 | frames: a Transform refuses a reflection | 1 | ≥ 1 |
| 37 | energy: ledger power on the wafer vs the projection engine's product formula (relative) | 2.2e-16 | ≤ 1.0e-12 |
| 38 | energy: every watt of the laser is listed as lost somewhere or delivered (relative) | 0 | ≤ 1.0e-12 |
| 39 | energy: power that appears or vanishes at the source -> collector hand-over (relative) | 4.2e-05 | ≤ 1.0e-04 |
| 40 | energy: no element of the ledger gains power | -6.5e-04 | ≤ 0 |
| 41 | energy: pulse energy closure of the source engine's response table | 5.7e-12 | ≤ 1.0e-05 |
| 42 | energy: plasma channels do not exceed the absorbed laser power (relative excess) | 0 | ≤ 1.0e-06 |
| 43 | energy: the pupil passes no more than the mask reflects | 0.644 | ≤ 1 |
| 44 | energy: the patterned mask reflects no more than a clear one | 0.49 | ≤ 1 |
| 45 | energy: patterned / clear power on the wafer equals the mean of the aerial image | 1.1e-16 | ≤ 1.0e-12 |
| 46 | energy: irradiance x exposure time equals the dose [relative] | 0 | ≤ 1.0e-12 |
| 47 | energy: mask reflectance in the ledger is the mask engine's clear reflectance | 0 | ≤ 1.0e-15 |
| 48 | energy: wall-plug laser power to wafer, clear field (must be far below 1) | 7.3e-05 | ≤ 0.001 |
| 49 | exposure: a still machine reproduces the focal-plane image | 3.3e-16 | ≤ 1.0e-12 |
| 50 | exposure: a constant offset of 3 pixels is an exact shift | 4.4e-16 | ≤ 1.0e-12 |
| 51 | exposure: blurred image vs the stage engine's own blur of the same profile | 2.2e-16 | ≤ 1.0e-12 |
| 52 | exposure: loss of the fundamental equals /<exp(2 pi i e / p)>/ | 4.4e-16 | ≤ 1.0e-12 |
| 53 | exposure: focus interpolated in the stack vs an image computed at that focus | 5.4e-04 | ≤ 0.005 |
| 54 | exposure: no sample outside the stack for a focus inside it | 0 | ≤ 0 |
| 55 | exposure: samples beyond the stack are counted (flag) | 5 | ≥ 5 |
| 56 | exposure: 2 % more pulse energy gives 2 % more exposure | 6.7e-15 | ≤ 1.0e-12 |
| 57 | exposure: motion along the lines leaves a line pattern unchanged | 3.3e-16 | ≤ 1.0e-12 |
| 58 | exposure: pulses binned on stage samples, uniform train gives 1 everywhere | 0 | ≤ 1.0e-12 |
| 59 | exposure: binning conserves the pulse energy | 1.1e-13 | ≤ 1.0e-09 |
| 60 | exposure: window statistics, moving average of a constant offset [m] | 4.1e-25 | ≤ 1.0e-20 |
| 61 | exposure: window statistics, moving standard deviation of +-1 nm [m] | 0 | ≤ 1.0e-18 |
| 62 | exposure: a rigid 2.3 nm image shift prints as a 2.3 nm placement error [m] | 2.2e-12 | ≤ 1.0e-11 |
| 63 | exposure: without that step the resist tile's walls bias the placement [m] | 3.6e-11 | ≥ 5.0e-12 |
| 64 | thermal: reduced model vs full steady state, peak temperature rise (relative) | 0.00377 | ≤ 0.02 |
| 65 | thermal: reduced model vs full steady state, wavefront rms (relative) | 0.00804 | ≤ 0.03 |
| 66 | thermal: no absorbed power, no wavefront error [m] | 2.0e-38 | ≤ 1.0e-15 |
| 67 | thermal: the mirror cools after the light goes off [K] | 0.679 | ≥ 0 |
| 68 | thermal: a state does not depend on which other times are asked for [K] | 0 | ≤ 1.0e-09 |
| 69 | thermal: truncating the schedule removes later entries | 0 | ≤ 0 |
| 70 | thermal: the unit footprint integrates to 1 W | 9.3e-11 | ≤ 0.002 |
| 71 | thermal: dipole-x illumination heats the mirror on the x axis, not on the y axis | 4.8e+32 | ≥ 100 |
| 72 | thermal: slowest time constant is longer than a wafer (so the lot drifts) [s] | 6.78e+03 | ≥ 60 |
| 73 | thermal -> projection: 20 pm of Zernike defocus moves best focus by 4 sqrt(3) a / NA^2 (relative, sign free) | 0.026 | ≤ 0.1 |
| 74 | scanner: the same configuration and seed give identical records | 0 | ≤ 0 |
| 75 | scanner: another seed gives another stage record [m] | 1.4e-10 | ≥ 1.0e-12 |
| 76 | scanner: restart from a checkpoint written to disk continues bit for bit | 0 | ≤ 0 |
| 77 | scanner: machine time after the restart equals the uninterrupted run [s] | 0 | ≤ 0 |
| 78 | scanner: all couplings off prints the cold, still machine's CD [m] | 7.6e-23 | ≤ 1.0e-15 |
| 79 | scanner: all couplings off leaves the placement of the still machine [m] | 1.7e-24 | ≤ 1.0e-15 |
| 80 | scanner: scan speed x dose = irradiance x slit height (relative) | 0 | ≤ 1.0e-12 |
| 81 | scanner: placement error follows the moving average of the image motion [m] | 3.4e-12 | ≤ 5.0e-11 |
| 82 | scanner: machine time advances by one wafer per step [s] | 0 | ≤ 0 |
| 83 | scanner: dose error of a wafer is within 6 sigma of pulse statistics | 0.0233 | ≤ 6 |
| 84 | scanner: a fused-silica mirror moves the CD (the feedback has something to do) [m] | 1.5e-09 | ≥ 5.0e-10 |
| 85 | scanner: hold_cd fixed point ends within the residual tolerance | 7.5e-04 | ≤ 0.001 |
| 86 | scanner: and needs more than one iteration to get there | 4 | ≥ 2 |
| 87 | scanner: the fixed point converged on every wafer (no flag) | 0 | ≤ 0 |
| 88 | scanner: a 5 pm refresh tolerance recomputes the optics less often | 0 | ≥ 0 |
| 89 | scanner: and changes the printed CD by less than [m] | 0 | ≤ 2.0e-11 |
| 90 | scanner: a cancel request stops the run between phases | 1 | ≥ 1 |
| 91 | scanner: progress events cover setup, phases and wafers | 3 | ≥ 3 |
| 92 | scanner: event machine time never runs backwards [s] | 0 | ≤ 0 |
| 93 | scanner: a numerical aperture outside the model bounds is refused | 1 | ≥ 1 |
| 94 | scanner: a pattern below the diffraction limit is refused | 1 | ≥ 1 |
| 95 | scanner: an unknown configuration section is refused | 1 | ≥ 1 |
| 96 | scene: every object declares a fidelity that is in the legend | 0 | ≤ 0 |
| 97 | scene: every object has a description | 0 | ≤ 0 |
| 98 | scene: all object coordinates are finite | 0 | ≤ 0 |
| 99 | scene: every local view decodes to its declared shape | 0 | ≤ 0 |
| 100 | scene: every local view carries a unit and an extent | 0 | ≤ 0 |
| 101 | scene: no local view is drawn at machine scale (aerial image extent in nm) | 128 | ≤ 1e+03 |
| 102 | scene: stage timeline is increasing in time | 9.0e-04 | ≥ 0 |
| 103 | scene: the reticle moves -4 times the wafer along the scan | 1.1e-04 | ≤ 0.001 |
| 104 | scene: simulated objects include collector, mask, wafer and the heated mirror | 4 | ≥ 4 |
| 105 | viewer: the standalone page loads nothing from the network | 0 | ≤ 0 |
| 106 | viewer: the scene survives embedding (JSON round trip) | 0 | ≤ 0 |

</details>

Verified: hand-overs, conservation, exact limits, reproducibility. **Not validated:**
no measured scanner stands behind any of these numbers.

## Project layout

```
src/lithosim/
  engines/            seven vendored engines and COMPONENTS.json (do not edit here)
  config.py           defaults, units, model bounds, hashes
  frames.py           named transforms, image map, schematic beam path
  chain.py            source, collector, vacuum, throughput, energy ledger
  patterning.py       mask → projection → resist for one pattern, metrology
  exposure.py         exposure window, pulse binning, scan integration
  thermal.py          lens heating and the wavefront it causes
  scanner.py          the orchestrator
  scene.py            scene description for the viewer
  viewer/             viewer.js, machine.js, client.js, index.html, vendored three.js
  viewer_export.py    self-contained HTML of a run
  service.py          local run service
  run.py, plotting.py, validation.py, __main__.py
app/                  Streamlit front end and its theory page
configs/              default, hold_cd, contacts
experiments/          lithosim_studies.py
tests/                library, service, AppTest, Playwright
tools/                vendor_engines.py
results/, docs/images/
```

## Limitations

- **Not validated.** No comparison with a measured tool. Parameters are illustrative.
- **The beam path is a schematic.** Mirror positions obey the law of reflection but
  are not a lens design; aberrations of the design, flare, polarisation and
  apodisation of real coatings are absent. The illuminator is four flat losses.
- **The machine in the viewer is decorative** apart from the parts marked simulated
  or schematic. It is an original drawing, not a model of any manufacturer's product.
- **One heated mirror** at an assumed pupil plane; the mask, the other mirrors and
  the wafer do not heat. Only piston and tilt are corrected: there is no focus
  levelling or lens manipulator against thermal drift, which is why the fused-silica
  case runs away. The sign convention of the wavefront between the thermal and the
  projection engine is assumed equal, not derived from a common design.
- **Thin-mask imaging** in the coupled run; the rigorous mask model of the mask
  engine is not used, so mask 3-D effects are absent.
- **One site per wafer.** The stage is simulated over the configured fields but the
  resist is developed for one point of one field; there is no wafer map.
- **Stage thermal drift, wafer heating, contamination, source debris and tin
  deposition on the collector over a lot** are not modelled; the collector's
  reflectance is constant.
- **Dose controller.** Newton step with the cold slope; it is a demonstration of the
  fixed point, not a production controller.
- **Service.** Local use only: no authentication, one job at a time, loopback
  interface.

## Related projects

Each engine is its own repository and none of them depends on this one.

- [EUV Collector Simulator](https://github.com/CommonCapital/EUV-Collector-Simulator):
  ray trace and multilayer coating of the collector.
- [Stochastic Resist Simulator](https://github.com/CommonCapital/Stochastic-Resist-Simulator):
  photon shot noise and resist chemistry.
- [EUV Thermal Vacuum Simulator](https://github.com/CommonCapital/EUV-Thermal-Vacuum-Simulator):
  mirror heating, deformation and the vacuum network.
- The EUV source, EUV mask, EUV projection and EUV stage simulators of the same
  series: laser-produced plasma and its pulse train, multilayer mask diffraction,
  partially coherent imaging, and stage dynamics with control.
- Earlier work on the same themes:
  [Optical Diffraction Simulator](https://github.com/CommonCapital/Optical-Diffraction-Simulator),
  [FDTD Electromagnetic Solver](https://github.com/CommonCapital/FDTD-Electromagnetic-Solver),
  [Computational Lithography Simulator](https://github.com/CommonCapital/Computational-Lithography-Simulator),
  [Wafer Stage Motion Control](https://github.com/CommonCapital/Wafer-Stage-Motion-Control)
  and the [Systematic OPC–ILT comparison](https://github.com/CommonCapital/Systematic-OPC-ILT-comparison-Reaserch).

## References

1. H. J. Levinson, *Principles of Lithography*, 4th ed., SPIE Press (2019).
2. C. Mack, *Fundamental Principles of Optical Lithography*, Wiley (2007).
3. V. Bakshi (ed.), *EUV Lithography*, 2nd ed., SPIE Press (2018).
4. H. Butler, "Position control in lithographic equipment," *IEEE Control Systems*
   **31**(5), 28 (2011).
5. R. J. Noll, "Zernike polynomials and atmospheric turbulence," *J. Opt. Soc. Am.*
   **66**, 207 (1976).
6. three.js, https://threejs.org (MIT licence; a copy is vendored in
   `src/lithosim/viewer/vendor/`).

## Citing, contributing, licence

Cite with [CITATION.cff](CITATION.cff). Contributions are welcome: see
[CONTRIBUTING.md](CONTRIBUTING.md), the [Code of Conduct](CODE_OF_CONDUCT.md) and
[SECURITY.md](SECURITY.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

MIT licence, © CommonCapital. See [LICENSE](LICENSE).
# LithoSim
