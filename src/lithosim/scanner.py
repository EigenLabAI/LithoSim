"""The scanner: seven engines advanced together, wafer by wafer.

``Scanner`` follows the same time-stepping contract as the engines
(``initialize / advance / observe / checkpoint / restore``). Its macro step is one
wafer, and within it every engine runs at its own rate:

1. *Thermal and vacuum* (slow, seconds): the heated mirror is advanced by the wafer's
   exposure time with the power the ledger says it absorbed; the deformation becomes a
   wavefront error.
2. *Optics* (on demand): the through-focus image stack is recomputed only when that
   wavefront has moved by more than a tolerance since the last refresh.
3. *Stage* (10 kHz): both stages are simulated over the configured fields at the scan
   speed the dose requires; the image motion over the exposure window of one site is
   taken from that record.
4. *Source* (50 kHz): the pulses that fall in the window are binned onto the stage
   samples by their time stamps.
5. *Exposure and resist* (once): the image is integrated over the window, with its
   displacement, focus error and pulse energy sample by sample, then developed.
6. *Feedback* (optional): with ``dose.control = hold_cd`` the dose is corrected until
   the printed CD is on target. The dose sets the scan speed, the scan speed the time
   the light is on, that the heat, the heat the aberration and the aberration the CD,
   so the step is repeated as a relaxed fixed-point iteration to a residual tolerance.

Random numbers are drawn from generators seeded by ``(seed, wafer index)`` only, so a
run restarted from a checkpoint continues bit for bit.
"""

from __future__ import annotations

import copy
import time as _time
from dataclasses import dataclass, field

import numpy as np

from . import chain as ch
from . import config as cf
from . import exposure as ex
from .engines.euv_stage import exposure as stage_exposure
from .engines.euv_stage import run as stage_run
from .engines.euv_stage.common.units import to_si
from .engines.euv_stage.engine import StageEngine
from .patterning import Patterning
from .thermal import ASSUMPTIONS, LensHeating

DOSE_CORRECTION_RANGE = (0.5, 2.0)  # authority of the dose controller, relative to dose to size


class Cancelled(RuntimeError):
    """Raised between phases when the caller asked the run to stop."""


@dataclass
class Setup:
    """Everything fixed for the lot: the built engines and the cold, still machine."""

    config: dict
    hash: str
    warnings: list[str]
    source: ch.SourceModel
    collector: object
    vacuum: ch.Vacuum
    patterning: Patterning
    heating: LensHeating
    dose_nominal: float
    target_cd: float
    throughput: object
    ledger_clear: list[dict]
    ledger_pattern: list[dict]
    pupil_passed: float
    baseline: dict
    baseline_image: np.ndarray
    baseline_phi: np.ndarray
    timings: dict
    cd_slope: float | None = None  # d CD / d ln(dose)


@dataclass
class State:
    setup: Setup
    time: float = 0.0
    wafer: int = 0
    dose_correction: float = 1.0
    records: list[dict] = field(default_factory=list)
    last: dict = field(default_factory=dict)  # arrays of the latest wafer, for display
    flags: list[str] = field(default_factory=list)
    wall: float = 0.0

    @property
    def done(self) -> bool:
        return self.wafer >= int(self.setup.config["lot"]["wafers"])


def _emit(on_event, **kw) -> None:
    if on_event:
        on_event({"wall": _time.time(), **kw})


def _check(cancel) -> None:
    if cancel is not None and (cancel() if callable(cancel) else cancel.is_set()):
        raise Cancelled("run cancelled")


class Scanner:
    name = "lithosim"

    # ------------------------------------------------------------ initialise
    def initialize(self, config: dict | None = None, on_event=None, cancel=None) -> State:
        c = cf.merged(config)
        warn = cf.validate(c)
        tm, t0 = {}, _time.perf_counter()

        def lap(name):
            nonlocal t0
            now = _time.perf_counter()
            tm[name] = now - t0
            t0 = now
            _emit(on_event, kind="setup", phase=name, t_sim=0.0)
            _check(cancel)

        o = c["optics"]
        wl = to_si(o["wavelength"], "length")
        source = ch.build_source(c["source"], int(c["seed"]))
        lap("source")
        coll = ch.cached(
            ("collector", cf.sub_hash(c["collector"], c["source"], c["seed"])),
            lambda: ch.run_collector(c["collector"], source.spectral),
        )
        lap("collector")
        vac = ch.run_vacuum(c["vacuum"], wl)
        lap("vacuum")
        pat = Patterning.build(c)
        stack, _ = pat.aerial({})
        mid = len(pat.focus) // 2
        lap("mask and projection")
        if c["dose"]["target"] == "auto":
            dose = pat.dose_to_size()
        else:
            dose = cf.dose_si(c["dose"]["target"])
        r = pat.develop(stack[mid], dose)
        base = pat.measure(r.phi)
        lap("resist (dose to size)")
        heating = LensHeating.build(c["thermal"], c["illumination"])
        lap("thermal model")
        gas = vac.gas.transmission
        p_if = coll.efficiency["inband_delivered_W"]
        thr = ch.throughput(o, c["lot"], p_if, pat.mask_reflectance, gas, dose)
        f_refl = pat.pattern_reflected
        f_pupil = float(np.mean(stack[mid]) / f_refl)
        setup = Setup(
            c,
            cf.config_hash(c),
            warn,
            source,
            coll,
            vac,
            pat,
            heating,
            dose,
            pat.pattern.cd if hasattr(pat.pattern, "cd") else pat.pattern.size,
            thr,
            ch.ledger(source, coll, o, pat.mask_reflectance, gas),
            ch.ledger(source, coll, o, pat.mask_reflectance, gas, f_refl, min(f_pupil, 1.0)),
            f_pupil,
            base,
            stack[mid].copy(),
            r.phi,
            tm,
        )
        flags = list(warn) + list(vac.flags)
        if f_pupil > 1 + 1e-9:
            flags.append("pupil passes more than the mask reflects: check the image normalisation")
        return State(setup, flags=flags)

    # --------------------------------------------------------------- pieces
    def _kinematics(self, S: Setup, dose: float) -> dict:
        """Scan speed and times that follow from the dose."""
        c, T = S.config, S.throughput
        v = T.irradiance * T.slit_height / dose
        v_max = float(c["stage"]["max_speed"])
        limited = v > v_max
        v = min(v, v_max)
        t_field = (T.field_height + T.slit_height) / v
        t_exp = int(c["lot"]["fields_per_wafer"]) * t_field
        return {
            "scan_speed": v,
            "exposure_time": T.slit_height / v,
            "t_light": t_exp,
            "t_wafer": t_exp + to_si(c["lot"]["overhead"], "time"),
            "speed_limited": limited,
            # at the speed limit the slit delivers more than was asked for
            "dose": T.irradiance * T.slit_height / v,
        }

    def _stage(self, S: Setup, kin: dict, wafer: int, inputs: dict):
        """Run the stage engine over the configured fields; return its image motion."""
        c = S.config
        st = c["stage"]
        o = c["optics"]
        over = {
            "scan": {
                **(st.get("scan") or {}),
                "fields": int(st["fields"]),
                "speed": kin["scan_speed"],
                "slit_height": to_si(o["slit_height"], "length"),
                "field_length": to_si(o["field_height"], "length"),
                "field_width": to_si(o["slit_width"], "length"),
            },
            "wafer": st.get("wafer") or {},
            "mask": st.get("mask") or {},
            "seed": int(c["seed"]) + 7919 * wafer,
        }
        B = stage_run.build(over)
        eng = StageEngine()
        state = eng.initialize(B["engine_cfg"])
        if inputs.get("wafer_wrench") is not None or inputs.get("mask_wrench") is not None:
            eng.advance(state, inputs, (state.plan.t.size - state.k) * state.plan.dt)
        else:
            eng.run(state)
        pose = eng.observe(state)
        return pose, eng.image(state), state.plan

    def _window(self, S: Setup, kin: dict, wafer: int, motion, plan, use_dose_noise: bool):
        c = S.config
        if motion is not None:
            ok = np.flatnonzero(motion.valid & (plan.field[: motion.valid.size] == 0))
            if ok.size == 0:
                raise RuntimeError("no stage sample has its whole exposure window in the gate")
            centre = int(ok[int(round(float(c["stage"]["site"]) * (ok.size - 1)))])
            win = ex.window(motion, centre, stage_run.merged(None)["scan"]["slit_shape"])
            dt = float(motion.time[1] - motion.time[0])
            t_start = float(win.time[0])
        else:
            dt = 1e-4
            n = max(int(round(kin["exposure_time"] / dt)), 1) | 1
            win, t_start, centre = ex.still(n), 0.0, n // 2
        if use_dose_noise:
            n = win.weight.size
            n_p = int(np.ceil(n * dt * S.source.rep_rate)) + 8
            tp, ep = S.source.pulses(n_p, int(c["seed"]) + 104729 * (wafer + 1))
            win.energy = ex.bin_pulses(tp + t_start, ep, t_start, dt, n)
        return win, centre

    def _expose(self, S: Setup, win: ex.Window, stack, inputs: dict):
        """Integrate with the rigid part of the motion taken out; return the map, the
        shift to add back and the count of out-of-stack focus samples.

        The resist engine closes its tile with no-flux walls while the optics are
        periodic. A pattern displaced inside the tile would therefore sit unevenly
        between the walls and print slightly differently. The moving average of the
        motion displaces the whole pattern rigidly, so it is removed before the resist
        runs and added to the measured positions afterwards, which is exact for a
        periodic pattern."""
        pat = S.patterning
        ma = win.ma
        w2 = copy.copy(win)
        w2.ex, w2.ey = win.ex - ma[0], win.ey - ma[1]
        E, outside = ex.integrate(
            stack, pat.focus, pat.grid.pixel, w2, float(inputs.get("focus_offset", 0.0))
        )
        return np.maximum(E, 0.0), (float(ma[0]), float(ma[1])), outside

    def cd_slope(self, S: Setup) -> float:
        """``d CD / d ln(dose)`` of the cold, still machine (two deterministic runs)."""
        if S.cd_slope is None:
            pat, h = S.patterning, 0.02
            cds = [
                pat.measure(pat.develop(S.baseline_image, S.dose_nominal * f).phi)["cd"]
                for f in (1 - h, 1 + h)
            ]
            S.cd_slope = float((cds[1] - cds[0]) / (np.log(1 + h) - np.log(1 - h)))
        return S.cd_slope

    # ----------------------------------------------------------- macro step
    def step(self, state: State, inputs: dict | None = None, on_event=None, cancel=None) -> dict:
        """Process one wafer and return its record."""
        S, c = state.setup, state.setup.config
        ci = c.get("inputs") or {}
        inputs = {
            "focus_offset": to_si(ci.get("focus_offset", 0.0), "length"),
            "heat": to_si(ci.get("heat", 0.0), "power"),
            "dose_scale": float(ci.get("dose_scale", 1.0)),
            **(inputs or {}),
        }
        cp, w, t0 = c["couplings"], state.wafer, state.time
        pat, heat = S.patterning, S.heating
        hold = c["dose"]["control"] == "hold_cd"
        tol, max_it = float(c["dose"]["tolerance"]), int(c["dose"]["max_iterations"])
        relax, corr = 1.0, state.dose_correction
        flags, residual, history = [], np.nan, []
        stage_cache = None
        p_abs0 = ch.absorbed_in(S.ledger_pattern, c["thermal"]["element"])
        tic = _time.perf_counter()

        for it in range(max_it if hold else 1):
            _check(cancel)
            kin = self._kinematics(S, S.dose_nominal * corr * float(inputs.get("dose_scale", 1.0)))
            dose = kin["dose"]
            # 1. thermal: light on for the exposure block, off for the exchange
            p_abs = (p_abs0 if cp["thermal"] else 0.0) + float(inputs.get("heat", 0.0))
            heat.truncate(t0)
            heat.set_power(t0, p_abs)
            heat.set_power(t0 + kin["t_light"], 0.0)
            wf = heat.wavefront(heat.states([t0 + kin["t_light"] / 2])[0])
            _emit(on_event, kind="phase", phase="thermal", wafer=w, t_sim=t0 + kin["t_light"] / 2)
            # 2. optics: refresh the image stack if the wavefront moved
            stack, refreshed = pat.aerial(wf["applied"] if (cp["thermal"] or p_abs) else {})
            _emit(on_event, kind="phase", phase="optics", wafer=w, t_sim=t0 + kin["t_light"] / 2)
            _check(cancel)
            # 3. stage, at the speed this dose needs (kept while the speed is within 1 %)
            if cp["stage"]:
                if stage_cache is None or abs(stage_cache[0] / kin["scan_speed"] - 1) > 0.01:
                    stage_cache = (kin["scan_speed"], *self._stage(S, kin, w, inputs))
                _, pose, motion, plan = stage_cache
            else:
                pose = motion = plan = None
            _emit(on_event, kind="phase", phase="stage", wafer=w, t_sim=t0 + kin["t_light"] / 2)
            # 4. source pulses in the window; 5. exposure and resist
            win, centre = self._window(S, kin, w, motion, plan, cp["dose_noise"])
            E, shift, outside = self._expose(S, win, stack, inputs)
            r = pat.develop(E, dose)
            m = pat.measure(r.phi, shift)
            _emit(on_event, kind="phase", phase="resist", wafer=w, t_sim=t0 + kin["t_light"] / 2)
            residual = (m["cd"] - S.target_cd) / S.target_cd
            history.append(
                {"iteration": it, "dose_correction": corr, "cd": m["cd"], "residual": residual}
            )
            if not np.isfinite(m["cd"]):
                # nothing measurable printed: the dose cannot be steered on this wafer
                flags.append("pattern_not_resolved")
                corr = history[-2]["dose_correction"] if len(history) > 1 else corr
                break
            if not hold or abs(residual) <= tol:
                break
            # 6. fixed point: Newton step on ln(dose) with the cold slope, relaxed
            step = -(m["cd"] - S.target_cd) / self.cd_slope(S)
            if len(history) > 1 and abs(residual) > abs(history[-2]["residual"]):
                relax *= 0.5  # the residual grew: halve the step
            new = corr * float(np.exp(relax * step))
            lo, hi = DOSE_CORRECTION_RANGE
            if not lo <= new <= hi:
                # the controller's authority ends here; the wafer keeps the limit
                if corr in (lo, hi):
                    flags.append("dose_correction_limited")
                    break
                new = min(max(new, lo), hi)
            corr = new
        else:
            flags.append("fixed_point_not_converged")

        if kin["speed_limited"]:
            flags.append("scan_speed_limited")
        if outside:
            flags.append("focus_outside_stack")
        if pose is not None and "actuator_saturation" in pose.meta.flags:
            flags.append("actuator_saturation")
        # stochastic trials of the resist on the same exposure
        trials = []
        for k in range(int(c["resist"]["stochastic"])):
            _check(cancel)
            rs = pat.develop(E, dose, seed=int(c["seed"]) + 1000003 * (w + 1) + k)
            trials.append(pat.measure(rs.phi, shift))
        b = S.baseline
        rec = {
            "wafer": w,
            "t_start_s": t0,
            "t_mid_s": t0 + kin["t_light"] / 2,
            "t_end_s": t0 + kin["t_wafer"],
            "dose_J_m2": dose,
            "dose_correction": corr,
            "scan_speed_m_s": kin["scan_speed"],
            "exposure_time_s": kin["exposure_time"],
            "absorbed_W": p_abs,
            "duty": kin["t_light"] / kin["t_wafer"],
            "mirror_peak_rise_K": wf["peak_rise"],
            "wavefront_rms_m": wf["rms_applied"],
            "optics_refreshed": bool(refreshed),
            "ma_x_m": float(win.ma[0]),
            "ma_y_m": float(win.ma[1]),
            "focus_ma_m": float(win.ma[2]),
            "msd_x_m": float(win.msd[0]),
            "msd_y_m": float(win.msd[1]),
            "focus_msd_m": float(win.msd[2]),
            "dose_error": win.dose_error,
            "cd_m": m["cd"],
            "cd_error_m": m["cd"] - b["cd"],
            "placement_m": m["placement"],
            "placement_y_m": m["placement_y"],
            "epe_max_m": m["epe_max"],
            "defects": int(m["defects"]),
            "iterations": len(history),
            "residual": float(residual),
            "flags": ";".join(flags),
            "wall_s": _time.perf_counter() - tic,
        }
        if trials:
            for key in ("cd", "ler", "lwr", "placement"):
                v = np.array([t.get(key, np.nan) for t in trials], float)
                v = v[np.isfinite(v)]  # a metric the pattern does not have stays NaN
                rec[f"mc_{key}_mean_m"] = float(v.mean()) if v.size else np.nan
                rec[f"mc_{key}_sd_m"] = float(v.std(ddof=1)) if v.size > 1 else np.nan
            rec["mc_defect_trials"] = int(sum(t["defects"] > 0 for t in trials))
            rec["mc_trials"] = len(trials)
        state.records.append(rec)
        state.last = {
            "wafer": w,
            "exposure": E,
            "phi": r.phi,
            "shift": shift,
            "window": win,
            "window_centre": centre,
            "zernike": wf["applied"],
            "zernike_all": wf["all"],
            "surface": wf["surface"],
            "stack": stack,
            "pose": pose,
            "motion": motion,
            "plan": plan,
            "history": history,
            "kinematics": kin,
            "stochastic_phi": rs.phi if trials else None,
        }
        state.dose_correction = corr if hold else state.dose_correction
        state.flags += [f for f in flags if f not in state.flags]
        state.time = t0 + kin["t_wafer"]
        state.wafer = w + 1
        _emit(on_event, kind="wafer", wafer=w, t_sim=state.time, record=rec)
        return rec

    # ------------------------------------------------------ engine contract
    def advance(self, state: State, inputs: dict | None = None, dt: float | None = None, **kw):
        """Process wafers until ``dt`` seconds of machine time have passed (at least
        one wafer; all remaining ones if ``dt`` is None). ``inputs`` are held over the
        interval: ``heat`` [W] added to the mirror, ``wafer_wrench`` and
        ``mask_wrench`` (6,) on the stages, ``focus_offset`` [m], ``dose_scale``."""
        t_stop = np.inf if dt is None else state.time + dt
        tic = _time.perf_counter()
        first = True
        while not state.done and (first or state.time < t_stop - 1e-9):
            self.step(state, inputs, **kw)
            first = False
        state.wall += _time.perf_counter() - tic
        return state

    def run(self, config: dict | None = None, on_event=None, cancel=None) -> State:
        state = self.initialize(config, on_event, cancel)
        return self.advance(state, None, None, on_event=on_event, cancel=cancel)

    def observe(self, state: State) -> dict:
        """Summary of the lot so far (numbers only; arrays are in ``state.last``)."""
        S, rec = state.setup, state.records
        T = S.throughput
        out = {
            "config_hash": S.hash,
            "wafers_done": state.wafer,
            "machine_time_s": state.time,
            "dose_to_size_J_m2": S.dose_nominal,
            "target_cd_m": S.target_cd,
            "baseline_cd_m": S.baseline["cd"],
            "laser_power_W": S.ledger_clear[0]["in_W"],
            "inband_emitted_W": S.collector.efficiency["inband_emitted_W"],
            "power_if_W": S.collector.efficiency["inband_delivered_W"],
            "power_wafer_clear_W": ch.wafer_power(S.ledger_clear),
            "power_wafer_pattern_W": ch.wafer_power(S.ledger_pattern),
            "wall_plug_to_wafer": ch.wafer_power(S.ledger_clear) / S.ledger_clear[0]["in_W"],
            "ledger_closure": ch.closure(S.ledger_clear),
            "gas_transmission": S.vacuum.gas.transmission,
            "mask_reflectance": S.patterning.mask_reflectance,
            "pattern_reflected": S.patterning.pattern_reflected,
            "pupil_passed": S.pupil_passed,
            "irradiance_W_m2": T.irradiance,
            "scan_speed_m_s": T.scan_speed,
            "exposure_time_s": T.exposure_time,
            "wafers_per_hour": T.wafers_per_hour,
            "pulses_per_exposure": T.exposure_time * S.source.rep_rate,
            "pulse_energy_sigma": S.source.energy_sigma,
            "optics_refreshes": S.patterning.refreshes,
            "flags": list(state.flags),
            "assumptions": list(ASSUMPTIONS),
        }
        if rec:
            cd = np.array([r["cd_m"] for r in rec])
            pl = np.array([r["placement_m"] for r in rec])
            out.update(
                cd_mean_m=float(cd.mean()),
                cd_drift_m=float(cd[-1] - cd[0]),
                cd_worst_error_m=float(np.abs(cd - S.baseline["cd"]).max()),
                placement_worst_m=float(np.abs(pl).max()),
                epe_worst_m=float(max(r["epe_max_m"] for r in rec)),
                wavefront_rms_last_m=rec[-1]["wavefront_rms_m"],
                mirror_rise_last_K=rec[-1]["mirror_peak_rise_K"],
                defects=int(sum(r["defects"] for r in rec)),
                wall_per_wafer_s=float(np.mean([r["wall_s"] for r in rec])),
            )
        return out

    def checkpoint(self, state: State) -> dict:
        S = state.setup
        return {
            "engine": self.name,
            "config": copy.deepcopy(S.config),
            "config_hash": S.hash,
            "time": state.time,
            "wafer": state.wafer,
            "dose_correction": state.dose_correction,
            "records": copy.deepcopy(state.records),
            "flags": list(state.flags),
            "schedule": (list(S.heating.times), list(S.heating.powers)),
            "held_zernike": S.patterning.held_zernike,
            "refreshes": S.patterning.refreshes,
            "cd_slope": S.cd_slope,
        }

    def restore(self, cp: dict) -> State:
        """Rebuild the engines from the configuration (deterministic) and put back
        what depends on history: the heat schedule and the held image stack."""
        state = self.initialize(cp["config"])
        S = state.setup
        if S.hash != cp["config_hash"]:
            raise ValueError("checkpoint was written for a different configuration")
        S.heating.times, S.heating.powers = list(cp["schedule"][0]), list(cp["schedule"][1])
        pat = S.patterning
        pat._stack, pat._zernike = None, {}
        pat.aerial(cp["held_zernike"])
        pat._zernike = dict(cp["held_zernike"])
        pat.refreshes = cp["refreshes"]
        S.cd_slope = cp["cd_slope"]
        state.time, state.wafer = cp["time"], cp["wafer"]
        state.dose_correction = cp["dose_correction"]
        state.records = copy.deepcopy(cp["records"])
        state.flags = list(cp["flags"])
        return state


def stage_summary(motion) -> dict:
    """Overlay and fading statistics of a stage record (the stage engine's own)."""
    return stage_exposure.summary(motion)
