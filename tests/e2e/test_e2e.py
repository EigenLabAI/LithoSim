"""Browser end-to-end tests of the Streamlit front end (Playwright).

These start the real app server, open it in a browser and use it the way a person
would: read the page, pick a preset, press buttons, switch tabs.

The second half starts the run service and drives the 3-D viewer itself.

Run:  pytest -m e2e                            (Chromium from `playwright install`)
      pytest -m e2e --browser-channel chrome   (a local Google Chrome)
Set SAVE_SCREENSHOTS=docs/images to refresh the README screenshots.
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import Page, expect  # noqa: E402

pytestmark = pytest.mark.e2e
ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(__file__).parent / "artifacts"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def app_url():
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "app" / "streamlit_app.py"),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/_stcore/health", timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError("Streamlit server did not start")
    yield url
    proc.terminate()
    proc.wait(timeout=10)


def _shot(page: Page, name: str) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(ARTIFACTS / f"{name}.png"), full_page=True)
    target = os.environ.get("SAVE_SCREENSHOTS")
    if target:
        (ROOT / target).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(ROOT / target / f"app_{name}.png"), full_page=False)


def _wait_idle(page: Page) -> None:
    """Wait until Streamlit has finished rerunning the script."""
    page.wait_for_timeout(300)
    expect(page.get_by_test_id("stStatusWidget")).to_have_count(0, timeout=120_000)


def _tab(page: Page, name: str) -> None:
    page.get_by_role("tab", name=name).click()
    _wait_idle(page)


def _metric(page: Page, label: str):
    return (
        page.get_by_test_id("stMetric")
        .filter(has=page.get_by_text(label, exact=True))
        .get_by_test_id("stMetricValue")
    )


@pytest.fixture
def app(page: Page, app_url: str) -> Page:
    page.set_viewport_size({"width": 1500, "height": 950})
    page.goto(app_url)
    expect(page.get_by_text("Pipeline.")).to_be_visible(timeout=120_000)
    _wait_idle(page)
    return page


def _select(page: Page, label: str, option: str) -> None:
    """Pick ``option`` in the selectbox labelled ``label`` (an ARIA combobox)."""
    box = page.get_by_role("combobox", name=label)
    box.scroll_into_view_if_needed()
    box.click()
    page.keyboard.type(option)
    page.get_by_role("option", name=option, exact=True).click()
    _wait_idle(page)


def test_overview(app: Page):
    expect(app.get_by_text("Pipeline.")).to_be_visible()
    expect(_metric(app, "Printed CD, last wafer")).to_have_text(re.compile(r"1[56]\.\d+ nm"))
    expect(_metric(app, "Dose to size")).to_contain_text("mJ/cm²")
    expect(app.get_by_text("Each engine is a copy of an independent project")).to_be_visible()
    _shot(app, "overview")


def test_energy_and_lot(app: Page):
    _tab(app, "Energy")
    expect(_metric(app, "Laser power")).to_have_text(re.compile(r"\d{4} W"))
    expect(app.get_by_role("tabpanel", name="Energy").locator("img").first).to_be_visible(
        timeout=60_000
    )
    _shot(app, "energy")
    _tab(app, "Lot")
    expect(app.get_by_role("tabpanel", name="Lot").locator("img").first).to_be_visible(
        timeout=60_000
    )
    expect(app.get_by_role("button", name="Download wafers.csv")).to_be_visible()
    _shot(app, "lot")


def test_exposure_and_stage_window(app: Page):
    _tab(app, "Exposure")
    expect(app.get_by_role("tabpanel", name="Exposure").locator("img").first).to_be_visible(
        timeout=60_000
    )
    _shot(app, "exposure")
    _tab(app, "Stage window")
    expect(_metric(app, "Moving standard deviation x")).to_contain_text("nm")
    _shot(app, "stage_window")


def test_hot_mirror_changes_the_print(app: Page):
    _select(app, "Projection mirror 1 substrate", "fused silica")
    _tab(app, "Mirror heating")
    expect(_metric(app, "Peak temperature rise")).to_contain_text("K")
    expect(app.get_by_role("tabpanel", name="Mirror heating").locator("img").first).to_be_visible(
        timeout=60_000
    )
    _shot(app, "mirror_heating")
    _tab(app, "Overview")
    expect(_metric(app, "Wavefront error, last wafer")).to_have_text(
        re.compile(r"\d{4,}\.\d pm rms")
    )


def test_embedded_3d_view(app: Page):
    _tab(app, "3-D view")
    frame = app.frame_locator("iframe").first
    expect(frame.locator("#view canvas")).to_be_visible(timeout=60_000)
    expect(frame.locator("#legend")).to_contain_text("simulated")
    frame.locator("#fidelity").check()
    app.wait_for_timeout(800)
    _shot(app, "view3d")


def test_validation_studies_and_theory(app: Page):
    _tab(app, "Validation")
    expect(_metric(app, "Checks passed")).to_have_text(re.compile(r"(\d+)/\1"), timeout=60_000)
    _shot(app, "validation")
    _tab(app, "Studies")
    expect(app.get_by_text("Are the error sources additive?")).to_be_visible()
    _tab(app, "Theory")
    expect(app.get_by_text("Fixed point of a wafer with dose control")).to_be_visible()


# ------------------------------------------------------- the viewer and its service
@pytest.fixture(scope="session")
def service_url(tmp_path_factory):
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "lithosim",
            "serve",
            "--port",
            str(port),
            "--runs",
            str(tmp_path_factory.mktemp("runs")),
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/health", timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError("service did not start")
    yield url
    proc.terminate()
    proc.wait(timeout=10)


def test_viewer_runs_a_lot_and_shows_it(page: Page, service_url: str):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_viewport_size({"width": 1400, "height": 850})
    page.goto(service_url)
    expect(page.locator("#view canvas")).to_be_visible(timeout=30_000)
    page.locator("#f_wafers").fill("2")
    page.locator("#run_start").click()
    expect(page.locator("#run_cancel")).to_be_enabled(timeout=10_000)
    expect(page.locator("#status")).to_contain_text("done", timeout=180_000)
    expect(page.locator("#summary")).to_contain_text("nm")
    expect(page.locator("#maps canvas").first).to_be_visible()
    expect(page.locator("#legend")).to_contain_text("decorative")
    # the decorative machinery is there, declared as such, and can be switched off
    ids = page.evaluate("window.lithosimViewer.ids()")
    assert {"enclosure", "source_vessel", "wafer_handler", "beam", "collector"} <= set(ids)
    page.evaluate("window.lithosimViewer.select('wafer_handler')")
    expect(page.locator("#info")).to_contain_text("decorative")
    d0 = page.evaluate(
        "window.lithosimViewer.camera.position.distanceTo(window.lithosimViewer.controls.target)"
    )
    page.locator("#zoom_in").click()
    page.locator("#zoom_in").click()
    d1 = page.evaluate(
        "window.lithosimViewer.camera.position.distanceTo(window.lithosimViewer.controls.target)"
    )
    assert d1 < 0.6 * d0
    page.locator("#viewsel").select_option("optics")
    page.wait_for_timeout(1200)
    _shot(page, "viewer_optics")
    page.locator("#reset").click()
    page.wait_for_timeout(1200)
    # select a simulated part through the viewer's own API and read what it says
    page.evaluate("window.lithosimViewer.select('collector')")
    expect(page.locator("#info")).to_contain_text("simulated")
    page.wait_for_timeout(600)
    _shot(page, "viewer")
    page.locator("#explode").fill("1")
    page.locator("#explode").dispatch_event("input")
    page.locator("#fidelity").check()
    page.wait_for_timeout(600)
    _shot(page, "viewer_exploded")
    page.locator("#play").click()
    page.wait_for_timeout(500)
    assert not errors, errors


def test_standalone_viewer_opens_from_a_file(page: Page, tmp_path):
    out = tmp_path / "run"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lithosim",
            "run",
            "--out",
            str(out),
            "--no-plots",
            "--config",
            str(ROOT / "configs" / "default.yaml"),
        ],
        check=True,
        cwd=ROOT,
        capture_output=True,
    )
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url))
    page.goto((out / "viewer.html").as_uri())
    expect(page.locator("#view canvas")).to_be_visible(timeout=30_000)
    expect(page.locator("#summary")).to_contain_text("nm")
    expect(page.locator("#runpanel")).to_be_hidden()
    assert not errors, errors
    assert not [u for u in requests if u.startswith("http")], requests
