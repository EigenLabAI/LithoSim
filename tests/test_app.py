"""Front-end tests with Streamlit's AppTest (runs the script headlessly)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
TABS = [
    "Overview",
    "Energy",
    "Lot",
    "Exposure",
    "Stage window",
    "Mirror heating",
    "3-D view",
    "Validation",
    "Studies",
    "Theory",
]


@pytest.fixture
def at():
    a = AppTest.from_file(APP, default_timeout=600)
    a.run()
    assert not a.exception, a.exception
    return a


def _metric(at, label):
    for m in at.metric:
        if m.label == label:
            return m.value
    raise AssertionError(f"metric {label!r} not found; have {[m.label for m in at.metric]}")


def _num(s, i=0):
    return float(str(s).replace(",", "").replace("%", "").replace("+", "").split()[i].split("/")[0])


def _table(at, column):
    for d in at.dataframe:
        if column in d.value.columns:
            return d.value
    raise AssertionError(f"no table with column {column!r}")


def _set(at, kind, key, value):
    getattr(at, kind)(key=key).set_value(value).run()
    assert not at.exception, at.exception
    return at


def test_default_page(at):
    assert not at.error and not at.warning
    assert [t.label for t in at.tabs] == TABS
    assert _num(_metric(at, "Printed CD, last wafer")) == pytest.approx(16.0, abs=0.2)
    assert _num(_metric(at, "Dose to size")) == pytest.approx(21.9, abs=0.3)
    assert _num(_metric(at, "Scan speed")) == pytest.approx(63.9, abs=1.0)
    assert _num(_metric(at, "Exposure time of a point")) == pytest.approx(31.3, abs=0.5)
    assert _num(_metric(at, "Laser power")) == pytest.approx(5000, abs=5)
    assert _num(_metric(at, "In-band EUV emitted")) == pytest.approx(249, abs=2)
    assert any("Pipeline." in m.value for m in at.markdown)
    eng = _table(at, "sha256_16")
    assert len(eng) == 7 and eng["intact"].all()
    wafers = _table(at, "cd_error_m")
    assert len(wafers) == 3
    ledger = _table(at, "lost_to")
    assert {"clear", "patterned"} == set(ledger["field"])


def test_couplings_off_gives_a_still_cold_machine(at):
    for key in ("c_stage", "c_thermal", "c_noise"):
        _set(at, "checkbox", key, False)
    assert _num(_metric(at, "Worst placement error")) == pytest.approx(0.0, abs=0.01)
    assert _num(_metric(at, "Wavefront error, last wafer")) == 0
    assert any("stage coupling is off" in i.value for i in at.info)
    assert any("thermal coupling is off" in i.value for i in at.info)


def test_focus_offset_and_hot_mirror_move_the_cd(at):
    cd0 = _num(_metric(at, "Printed CD, last wafer"))
    _set(at, "slider", "focus", 40)
    assert abs(_num(_metric(at, "Printed CD, last wafer")) - cd0) > 0.05
    _set(at, "slider", "focus", 0)
    _set(at, "selectbox", "mirror", "fused silica")
    assert _num(_metric(at, "Wavefront error, last wafer")) > 1000
    assert _num(_metric(at, "Worst CD error in the lot")) > 0.5


def test_dose_control_holds_the_cd(at):
    _set(at, "selectbox", "mirror", "fused silica")
    _set(at, "slider", "wafers", 2)
    _set(at, "selectbox", "control", "hold_cd")
    assert _num(_metric(at, "Worst CD error in the lot")) < 0.05
    assert _table(at, "iterations")["iterations"].max() >= 2


def test_contacts_and_stochastic_trials(at):
    _set(at, "selectbox", "pattern", "24 nm contacts, 48 nm pitch")
    assert not at.error
    assert _num(_metric(at, "Printed CD, last wafer")) == pytest.approx(24.0, abs=0.6)
    _set(at, "slider", "trials", 4)
    assert _num(_metric(at, "Stochastic CD, σ between trials")) > 0
    assert _metric(at, "Trials with a defect").endswith("/4")


def test_outside_the_model_is_reported_not_crashed(at):
    _set(at, "slider", "na", 0.25)
    _set(at, "selectbox", "shape", "disc")
    # 32 nm pitch at NA 0.25 with a disc source is at or beyond the limit of the model
    assert at.error or _num(_metric(at, "Printed CD, last wafer")) > 0


def test_validation_button(at):
    at.button(key="run_val").click().run(timeout=600)
    assert not at.exception
    v = _metric(at, "Checks passed")
    a, b = v.split("/")
    assert a == b and int(a) > 30
    assert _num(_metric(at, "Failed")) == 0
