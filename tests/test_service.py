"""The local run service, driven over HTTP and a WebSocket like the viewer does."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

pytest.importorskip("tornado")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    port = _free_port()
    root = tmp_path_factory.mktemp("service")
    proc = subprocess.Popen(
        [sys.executable, "-m", "lithosim", "serve", "--port", str(port), "--runs", str(root)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(base + "/health", timeout=1)
            break
        except OSError:
            time.sleep(0.25)
    else:
        proc.kill()
        raise RuntimeError("service did not start")
    yield base
    proc.terminate()
    proc.wait(timeout=10)


def _get(url, raw=False):
    with urllib.request.urlopen(url, timeout=30) as r:
        body = r.read()
        return body if raw else json.loads(body)


def _post(url, obj=None, data=None):
    req = urllib.request.Request(
        url, data=data if data is not None else json.dumps(obj or {}).encode(), method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _wait(url, run_id, want=("done", "failed", "cancelled"), timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = _get(f"{url}/runs/{run_id}")
        if s["status"] in want:
            return s
        time.sleep(0.5)
    raise AssertionError(f"run still {s['status']} after {timeout} s")


def test_health_and_index(url):
    h = _get(url + "/health")
    assert h["status"] == "ok" and h["model"] == "lithosim/1"
    page = _get(url + "/", raw=True).decode()
    assert "<canvas" in page or "viewer.js" in page
    assert "http://" not in page.replace(url, "") and "https://" not in page


def test_bad_requests_are_refused(url):
    assert _post(url + "/runs", data=b"{not json")[0] == 400
    assert _post(url + "/runs", data=b"[1, 2]")[0] == 400
    code, body = _post(url + "/runs", {"optics": {"na": 0.9}})
    assert code == 400 and "na" in body["error"]
    assert _post(url + "/runs", data=b" " * 300_000)[0] == 413
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(url + "/runs/doesnotexist")
    assert e.value.code == 404


def test_run_with_live_events_artifacts_and_scene(url):
    from tornado.websocket import websocket_connect

    code, body = _post(url + "/runs", {"lot": {"wafers": 1}})
    assert code == 201
    rid = body["run_id"]

    async def listen():
        ws = await websocket_connect(url.replace("http", "ws") + f"/runs/{rid}/events")
        kinds = []
        while True:
            msg = await asyncio.wait_for(ws.read_message(), 240)
            if msg is None:
                break
            ev = json.loads(msg)
            kinds.append(ev.get("kind"))
            if ev.get("kind") == "state" and ev.get("status") in ("done", "failed", "cancelled"):
                kinds.append(ev["status"])
                break
        ws.close()
        return kinds

    kinds = asyncio.run(listen())
    assert {"setup", "phase", "wafer"} <= set(kinds) and kinds[-1] == "done"
    s = _wait(url, rid)
    assert s["status"] == "done" and s["fraction"] == 1.0
    assert s["metrics"]["wafers_done"] == 1
    names = {a["name"] for a in _get(f"{url}/runs/{rid}/artifacts")["artifacts"]}
    assert {"wafers.csv", "scene.json", "manifest.json", "viewer.html"} <= names
    csv = _get(f"{url}/runs/{rid}/artifacts/wafers.csv", raw=True).decode()
    assert csv.startswith("wafer,") and len(csv.splitlines()) == 2
    sc = _get(f"{url}/runs/{rid}/scene")
    assert sc["schema"] == "lithosim-scene/1" and len(sc["objects"]) > 10
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(f"{url}/runs/{rid}/artifacts/..%2F..%2Fpyproject.toml")
    assert e.value.code == 404
    assert rid in {r["run_id"] for r in _get(url + "/runs")["runs"]}


def test_cancel(url):
    _, body = _post(url + "/runs", {"lot": {"wafers": 8}, "seed": 5})
    rid = body["run_id"]
    _wait(url, rid, want=("running", "done"), timeout=60)
    _post(f"{url}/runs/{rid}/cancel")
    assert _wait(url, rid, timeout=120)["status"] == "cancelled"
