"""Library and CLI tests of the coupled scanner."""

import json

import numpy as np
import pytest

from lithosim import chain as ch
from lithosim import config as cf
from lithosim import engines, scene, validation, viewer_export
from lithosim import exposure as ex
from lithosim.__main__ import main
from lithosim.frames import ImageMap, Layout, Transform
from lithosim.run import load_checkpoint, run
from lithosim.scanner import Cancelled, Scanner

NM = 1e-9
FAST = {"lot": {"wafers": 2}}


# ----------------------------------------------------------------- components
def test_vendored_engines_are_intact():
    ok = engines.intact()
    assert len(ok) == 7 and all(ok.values())
    comp = engines.components()
    assert {"euv_source", "euv_collector", "euv_mask", "euv_projection", "euv_stage"} <= set(comp)
    assert all(c["files"] > 0 and len(c["sha256_16"]) == 16 for c in comp.values())


# ----------------------------------------------------------------------- config
def test_config_defaults_and_hash():
    a, b = cf.merged(None), cf.merged({"seed": 1})
    assert cf.config_hash(a) == cf.config_hash(b)
    assert cf.config_hash(cf.merged({"seed": 2})) != cf.config_hash(a)
    assert cf.merged({"lot": {"wafers": 5}})["lot"]["overhead"] == a["lot"]["overhead"]


@pytest.mark.parametrize(
    "bad",
    [
        {"optics": {"na": 0.9}},
        {"pattern": {"pitch": "16 nm", "cd": "8 nm"}},
        {"pattern": {"model": "rigorous"}},
        {"dose": {"control": "magic"}},
        {"pattern": {"kind": "spiral"}},
    ],
)
def test_config_outside_the_model_is_refused(bad):
    with pytest.raises(ValueError):
        cf.validate(cf.merged(bad))


# ----------------------------------------------------------------------- frames
def test_frames_chain_and_refuse():
    F = Layout().frames()
    p = np.array([0.1, 0.2, 0.3])
    T = F["viewer"] @ F["mask"]
    assert np.allclose(T.inverse().point(T.point(p)), p, atol=1e-14)
    with pytest.raises(ValueError):
        _ = F["source"] @ F["mask"]
    with pytest.raises(ValueError):
        Transform("mask", "machine", np.diag([1.0, 1.0, -1.0]), np.zeros(3))


def test_image_map_inverts_and_demagnifies():
    M = ImageMap()
    assert np.allclose(M.to_wafer([4e-3, -8e-3]), [-1e-3, 2e-3])
    assert M.longitudinal == pytest.approx(1 / 16)


def test_schematic_mirrors_obey_reflection():
    for m in Layout().mirrors():
        out = m["incoming"] - 2 * (m["incoming"] @ m["normal"]) * m["normal"]
        assert np.allclose(out, m["outgoing"], atol=1e-12)
        assert np.degrees(m["incidence"]) < 40


# ----------------------------------------------------------------------- energy
def test_ledger_closes_and_matches_the_throughput(lot):
    _, st = lot
    S = st.setup
    assert ch.closure(S.ledger_clear) < 1e-12
    assert ch.wafer_power(S.ledger_clear) == pytest.approx(S.throughput.power_wafer, rel=1e-12)
    assert ch.wafer_power(S.ledger_pattern) < ch.wafer_power(S.ledger_clear)
    assert 0.2 < ch.wafer_power(S.ledger_clear) < 0.6
    assert S.source.power["inband"] == pytest.approx(249.4, abs=1.0)


def test_collector_reads_the_band_the_source_sent(lot):
    _, st = lot
    S = st.setup
    assert S.collector.efficiency["inband_emitted_W"] == pytest.approx(
        S.source.power["inband"], rel=2e-3
    )


# --------------------------------------------------------------------- exposure
def test_still_exposure_is_the_focal_image(lot):
    _, st = lot
    pat = st.setup.patterning
    stack, _ = pat.aerial({})
    E, outside = ex.integrate(stack, pat.focus, pat.grid.pixel, ex.still())
    assert np.abs(E - stack[len(pat.focus) // 2]).max() < 1e-12 and outside == 0


def test_bin_pulses_conserves_energy():
    rng = np.random.default_rng(0)
    t = (np.arange(500) + 0.5) / 50e3
    e = 1 + 0.05 * rng.standard_normal(500)
    a = ex.bin_pulses(t, e, 0.0, 1e-4, 100)
    assert a.sum() * 5 == pytest.approx(e.sum(), rel=1e-12)


# ---------------------------------------------------------------------- scanner
def test_default_lot_numbers(lot):
    sc, st = lot
    o = sc.observe(st)
    r = st.records
    assert len(r) == 2 and st.done
    assert o["dose_to_size_J_m2"] == pytest.approx(219.3, rel=0.01)
    assert r[0]["scan_speed_m_s"] == pytest.approx(0.0639, rel=0.01)
    assert 1400 < o["pulses_per_exposure"] < 1700
    assert all(abs(x["cd_error_m"]) < 0.2 * NM for x in r)
    assert all(abs(x["placement_m"] - x["ma_x_m"]) < 0.05 * NM for x in r)
    assert r[1]["mirror_peak_rise_K"] > r[0]["mirror_peak_rise_K"] > 0
    assert r[1]["t_start_s"] == r[0]["t_end_s"]
    assert not st.flags


def test_same_seed_reproduces_bit_for_bit(lot):
    _, a = lot
    b = Scanner().run(cf.merged(FAST))
    assert validation._records_differ(a.records, b.records) == 0


def test_checkpoint_restart_continues_bit_for_bit(lot, tmp_path):
    from lithosim.engines.euv_stage.common.provenance import _json

    _, a = lot
    sc = Scanner()
    s1 = sc.initialize(cf.merged(FAST))
    sc.step(s1)
    p = tmp_path / "cp.json"
    p.write_text(json.dumps(sc.checkpoint(s1), default=_json))
    s2 = sc.restore(load_checkpoint(p))
    sc.advance(s2)
    assert validation._records_differ(a.records, s2.records) == 0


def test_couplings_off_is_the_cold_still_machine():
    st = Scanner().run(
        cf.merged(
            {
                "lot": {"wafers": 1},
                "couplings": {"stage": False, "thermal": False, "dose_noise": False},
            }
        )
    )
    r, b = st.records[0], st.setup.baseline
    assert r["cd_m"] == pytest.approx(b["cd"], abs=1e-15)
    assert r["ma_x_m"] == 0 and r["wavefront_rms_m"] < 1e-20 and abs(r["dose_error"]) < 1e-12


def test_focus_offset_input_changes_the_print():
    sc = Scanner()
    quiet = {
        "lot": {"wafers": 1},
        "couplings": {"stage": False, "thermal": False, "dose_noise": False},
    }
    a = sc.initialize(cf.merged(quiet))
    sc.advance(a, {"focus_offset": 0.0})
    b = sc.initialize(cf.merged(quiet))
    sc.advance(b, {"focus_offset": 40 * NM})
    assert abs(b.records[0]["cd_m"] - a.records[0]["cd_m"]) > 0.05 * NM


def test_dose_feedback_holds_the_cd_of_a_hot_mirror():
    hot = {
        "thermal": {"mirror": {"material": "fused silica"}},
        "lot": {"wafers": 2},
        "couplings": {"stage": False, "dose_noise": False},
    }
    free = Scanner().run(cf.merged(hot))
    held = Scanner().run(cf.merged({"dose": {"control": "hold_cd"}}, hot))
    assert abs(free.records[-1]["cd_error_m"]) > 0.5 * NM
    assert all(abs(r["residual"]) <= 1e-3 for r in held.records)
    assert max(r["iterations"] for r in held.records) >= 2
    assert held.records[-1]["dose_correction"] != 1.0


def test_cancel_stops_the_run():
    n = {"k": 0}

    def stop():
        n["k"] += 1
        return n["k"] > 2

    with pytest.raises(Cancelled):
        Scanner().run(cf.merged(FAST), cancel=stop)


def test_events_are_emitted_in_order():
    ev = []
    Scanner().run(cf.merged({"lot": {"wafers": 1}}), on_event=ev.append)
    kinds = [e["kind"] for e in ev]
    assert {"setup", "phase", "wafer"} <= set(kinds) and kinds[-1] == "wafer"
    assert np.all(np.diff([e["t_sim"] for e in ev]) >= 0)


# ------------------------------------------------------------- scene and viewer
def test_scene_and_standalone_viewer(lot):
    _, st = lot
    s = scene.build(st)
    assert s["schema"] == "lithosim-scene/1"
    legend = {e["fidelity"] for e in s["legend"]}
    assert legend == {"simulated", "interpolated", "schematic", "decorative"}
    assert all(o["fidelity"] in legend and o["description"] for o in s["objects"])
    assert {"aerial", "exposure", "resist"} <= set(s["maps"])
    json.dumps(s)  # serialisable
    html = viewer_export.standalone(s)
    assert "lithosim-scene/1" in html and 'src="http' not in html and "<!--BOOT-->" not in html


# ---------------------------------------------------------------- run and CLI
def test_run_writes_a_complete_folder(tmp_path):
    out = run({"lot": {"wafers": 1}}, tmp_path / "r", plots=True)
    names = {p.name for p in (tmp_path / "r").iterdir()}
    assert {
        "wafers.csv",
        "ledger.csv",
        "scanner.h5",
        "checkpoint.json",
        "scene.json",
        "viewer.html",
        "manifest.json",
        "ledger.png",
        "exposure.png",
    } <= names
    man = json.loads((tmp_path / "r" / "manifest.json").read_text())
    assert man["metrics"]["schema"] == "lithosim/1" and all(
        c["intact"] for c in man["metrics"]["components"].values()
    )
    assert out["metrics"]["wafers_done"] == 1
    # continue the same lot to two wafers from its checkpoint
    more = run(
        {"lot": {"wafers": 2}},
        tmp_path / "r2",
        plots=False,
        resume=tmp_path / "r" / "checkpoint.json",
    )
    assert more["metrics"]["wafers_done"] == 2


def test_cli_info_and_view(tmp_path, capsys):
    assert main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["schema"] == "lithosim/1" and len(info["engines"]) == 7
    assert (
        main(
            ["run", "--out", str(tmp_path / "c"), "--no-plots", "--config", "configs/contacts.yaml"]
        )
        == 0
    )
    capsys.readouterr()
    assert main(["view", str(tmp_path / "c"), "--out", str(tmp_path / "v.html")]) == 0
    assert (tmp_path / "v.html").stat().st_size > 500_000


@pytest.mark.parametrize("group", ["components", "frames", "exposure", "energy"])
def test_validation_groups_pass(group):
    rows = validation.run([group])
    assert rows and all(r["pass"] for r in rows), [r["check"] for r in rows if not r["pass"]]


def test_validation_refuses_an_unknown_group():
    with pytest.raises(ValueError):
        validation.run(["nonsense"])
