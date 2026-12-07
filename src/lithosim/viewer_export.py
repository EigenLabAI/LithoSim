"""The viewer as one self-contained HTML file.

``standalone(scene)`` returns a page with the scene, the viewer and Three.js inlined,
so it opens from disk or inside an iframe with no server and no network. The
libraries are turned into module URLs in the page (``Blob``), which is why nothing
has to be fetched.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent / "viewer"


@lru_cache(maxsize=1)
def _sources() -> dict[str, str]:
    return {
        "core": (HERE / "vendor" / "three.core.min.js").read_text(),
        "three": (HERE / "vendor" / "three.module.min.js").read_text(),
        "orbit": (HERE / "vendor" / "OrbitControls.js").read_text(),
        "room": (HERE / "vendor" / "RoomEnvironment.js").read_text(),
        "machine": (HERE / "machine.js").read_text(),
        "viewer": (HERE / "viewer.js").read_text(),
    }


def _embed(id_: str, text: str) -> str:
    # JSON inside a script element: only "</" and "<!--" could end or confuse it
    body = json.dumps(text).replace("</", "<\\/").replace("<!--", "<\\!--")
    return f'<script type="application/json" id="{id_}">{body}</script>'


BOOT_STANDALONE = """
<script type="module">
const txt = (id) => JSON.parse(document.getElementById(id).textContent);
const url = (s) => URL.createObjectURL(new Blob([s], { type: 'text/javascript' }));
const core = url(txt('src-core'));
const three = url(txt('src-three').replaceAll('./three.core.min.js', core));
const orbit = url(txt('src-orbit').replace(/from 'three'/g, `from '${three}'`));
const THREE = await import(three);
const { OrbitControls } = await import(orbit);
const room = url(txt('src-room').replace(/from 'three'/g, `from '${three}'`));
const { RoomEnvironment } = await import(room);
const { buildMachine } = await import(url(txt('src-machine')));
const { start } = await import(url(txt('src-viewer')));
const api = start(THREE, OrbitControls, document.body, { RoomEnvironment, buildMachine });
api.setScene(txt('scene'));
</script>
"""

BOOT_SERVICE = """
<script type="importmap">{"imports": {"three": "/static/vendor/three.module.min.js"}}</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/OrbitControls.js';
import { RoomEnvironment } from '/static/vendor/RoomEnvironment.js';
import { buildMachine } from '/static/machine.js';
import { start } from '/static/viewer.js';
import { connect } from '/static/client.js';
const api = start(THREE, OrbitControls, document.body, { RoomEnvironment, buildMachine });
const client = connect(api, document.body);
const latest = await (await fetch('/runs')).json();
const done = latest.runs.filter((r) => r.status === 'done');
if (done.length) await client.load(done[done.length - 1].run_id);
else document.getElementById('status').textContent = 'no run yet: press Start';
</script>
"""


def page(boot: str) -> str:
    return (HERE / "index.html").read_text().replace("<!--BOOT-->", boot)


def standalone(scene: dict) -> str:
    s = _sources()
    parts = [_embed(f"src-{k}", v) for k, v in s.items()]
    # the scene is embedded as a JSON string of JSON and unwrapped once in the page
    parts.append(_embed("scene", json.dumps(scene)))
    boot = BOOT_STANDALONE.replace(
        "api.setScene(txt('scene'))", "api.setScene(JSON.parse(txt('scene')))"
    )
    return page("\n".join(parts) + boot)


def write(path: Path | str, scene: dict) -> Path:
    path = Path(path)
    path.write_text(standalone(scene), encoding="utf-8")
    return path
