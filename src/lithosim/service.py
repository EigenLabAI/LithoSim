"""Local run service for the viewer: REST for runs, WebSocket for progress.

    POST /runs                      validated configuration -> {run_id}
    GET  /runs                      all runs with their status
    GET  /runs/{id}                 status, summary, flags
    POST /runs/{id}/cancel          request cancellation (takes effect between phases)
    POST /runs/{id}/pause | resume  hold or continue between phases
    GET  /runs/{id}/artifacts       files of the run; /artifacts/{name} downloads one
    GET  /runs/{id}/scene           the 3-D scene
    WS   /runs/{id}/events          time-stamped progress messages
    GET  /                          the viewer

One run computes at a time; a bounded queue holds the rest and a full queue answers
429. Every message carries ``schema``. The service binds to 127.0.0.1 unless told
otherwise, accepts JSON bodies up to 256 kB and rejects a configuration outside the
declared model bounds with the reason.
"""

from __future__ import annotations

import collections
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config as cf
from . import viewer_export
from .engines.euv_stage.common.provenance import _json
from .scanner import Cancelled

SERVICE_SCHEMA = "lithosim-service/1"
MAX_BODY = 256 * 1024
SETUP_PHASES = 6
SETUP_SHARE = 0.3


class Job:
    def __init__(self, config: dict, out: Path):
        self.id = uuid.uuid4().hex[:12]
        self.config, self.out = config, out
        self.status = "queued"
        self.error = ""
        self.created = time.time()
        self.events: collections.deque = collections.deque(maxlen=500)
        self.cancel = threading.Event()
        self.resume = threading.Event()
        self.resume.set()
        self.metrics: dict = {}
        self.fraction = 0.0
        self._setup = 0

    def should_stop(self) -> bool:
        """Polled by the scanner between phases: blocks while paused."""
        while not self.resume.wait(0.1):
            if self.cancel.is_set():
                break
        return self.cancel.is_set()

    def summary(self) -> dict:
        return {
            "schema": SERVICE_SCHEMA,
            "run_id": self.id,
            "status": self.status,
            "error": self.error,
            "fraction": self.fraction,
            "created": self.created,
            "metrics": self.metrics,
        }


class Manager:
    def __init__(self, root: Path | str = "runs/service", max_queued: int = 4):
        self.root = Path(root)
        self.max_queued = max_queued
        self.jobs: dict[str, Job] = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lithosim")
        self.listeners: dict[str, set] = collections.defaultdict(set)
        self.loop = None
        self._adopt()

    def _adopt(self) -> None:
        """Finished runs already on disk (from an earlier session) stay available."""
        if not self.root.is_dir():
            return
        for d in sorted(self.root.iterdir(), key=lambda p: p.stat().st_mtime):
            man = d / "manifest.json"
            if len(d.name) != 12 or not man.is_file() or not (d / "scene.json").is_file():
                continue
            try:
                m = json.loads(man.read_text())
            except json.JSONDecodeError:
                continue
            job = Job(m.get("config", {}), d)
            job.id, job.status, job.fraction = d.name, "done", 1.0
            job.metrics = m.get("metrics", {})
            self.jobs[job.id] = job

    # ------------------------------------------------------------ lifecycle
    def submit(self, config: dict) -> Job:
        c = cf.merged(config)
        cf.validate(c)  # raises ValueError with the reason
        waiting = sum(j.status == "queued" for j in self.jobs.values())
        if waiting >= self.max_queued:
            raise OverflowError("the run queue is full")
        job = Job(config, self.root)
        job.out = self.root / job.id
        self.jobs[job.id] = job
        self.pool.submit(self._work, job)
        return job

    def _publish(self, job: Job, event: dict) -> None:
        event = {"schema": SERVICE_SCHEMA, "run_id": job.id, "fraction": job.fraction, **event}
        event.pop("record", None)  # the wafer record is in wafers.csv; keep messages small
        job.events.append(event)
        msg = json.dumps(event, default=_json)
        for h in list(self.listeners[job.id]):
            if self.loop is not None:
                self.loop.add_callback(h.send, msg)

    def _on_event(self, job: Job, event: dict) -> None:
        wafers = int(cf.merged(job.config)["lot"]["wafers"])
        if event.get("kind") == "setup":
            job._setup += 1
            job.fraction = SETUP_SHARE * min(job._setup / SETUP_PHASES, 1.0)
        elif event.get("kind") == "wafer":
            job.fraction = SETUP_SHARE + (1 - SETUP_SHARE) * (event["wafer"] + 1) / wafers
        self._publish(job, event)

    def _work(self, job: Job) -> None:
        from .run import run

        if job.cancel.is_set():
            job.status = "cancelled"
            self._publish(job, {"kind": "state", "status": job.status, "wall": time.time()})
            return
        job.status = "running"
        self._publish(job, {"kind": "state", "status": job.status, "wall": time.time()})
        try:
            res = run(
                job.config,
                job.out,
                plots=False,
                on_event=lambda e: self._on_event(job, e),
                cancel=job.should_stop,
            )
            job.metrics = json.loads(json.dumps(res["metrics"], default=_json))
            job.fraction, job.status = 1.0, "done"
        except Cancelled:
            job.status = "cancelled"
        except Exception as exc:  # reported to the client, not swallowed
            job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
        self._publish(
            job, {"kind": "state", "status": job.status, "error": job.error, "wall": time.time()}
        )

    def artifacts(self, job: Job) -> list[dict]:
        if not job.out.is_dir():
            return []
        return [
            {"name": p.name, "bytes": p.stat().st_size}
            for p in sorted(job.out.iterdir())
            if p.is_file()
        ]


def make_app(manager: Manager):
    import tornado.web
    import tornado.websocket

    static = viewer_export.HERE

    class Base(tornado.web.RequestHandler):
        def set_default_headers(self):
            self.set_header("Cache-Control", "no-store")
            self.set_header("X-Content-Type-Options", "nosniff")

        def reply(self, obj, status=200):
            self.set_status(status)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"schema": SERVICE_SCHEMA, **obj}, default=_json))

        def fail(self, status, message):
            self.reply({"error": message}, status)

        def job(self, run_id) -> Job | None:
            j = manager.jobs.get(run_id)
            if j is None:
                self.fail(404, f"no run {run_id}")
            return j

    class Index(Base):
        def get(self):
            self.set_header("Content-Type", "text/html; charset=utf-8")
            self.finish(viewer_export.page(viewer_export.BOOT_SERVICE))

    class Health(Base):
        def get(self):
            from . import SCHEMA, __version__

            self.reply({"status": "ok", "version": __version__, "model": SCHEMA})

    class Runs(Base):
        def get(self):
            self.reply({"runs": [j.summary() for j in manager.jobs.values()]})

        def post(self):
            if len(self.request.body) > MAX_BODY:
                return self.fail(413, f"body larger than {MAX_BODY} bytes")
            try:
                cfg = json.loads(self.request.body or b"{}")
            except json.JSONDecodeError as e:
                return self.fail(400, f"not JSON: {e}")
            if not isinstance(cfg, dict):
                return self.fail(400, "the configuration must be a JSON object")
            try:
                job = manager.submit(cfg)
            except OverflowError as e:
                return self.fail(429, str(e))
            except (ValueError, KeyError, TypeError) as e:
                return self.fail(400, f"invalid configuration: {e}")
            self.reply({"run_id": job.id, "status": job.status}, 201)

    class OneRun(Base):
        def get(self, run_id):
            if j := self.job(run_id):
                self.reply(j.summary())

    class Action(Base):
        def post(self, run_id, action):
            j = self.job(run_id)
            if not j:
                return
            if action == "cancel":
                j.cancel.set()
            elif action == "pause" and j.status == "running":
                j.resume.clear()
                j.status = "paused"
            elif action == "resume" and j.status == "paused":
                j.status = "running"
                j.resume.set()
            self.reply(j.summary())

    class Artifacts(Base):
        def get(self, run_id, name=None):
            j = self.job(run_id)
            if not j:
                return
            files = manager.artifacts(j)
            if not name:
                return self.reply({"run_id": j.id, "artifacts": files})
            if name not in {f["name"] for f in files}:  # also refuses any path trick
                return self.fail(404, f"no artifact {name}")
            self.set_header("Content-Type", "application/octet-stream")
            self.set_header("Content-Disposition", f'attachment; filename="{name}"')
            self.finish((j.out / name).read_bytes())

    class Scene(Base):
        def get(self, run_id):
            j = self.job(run_id)
            if not j:
                return
            p = j.out / "scene.json"
            if not p.is_file():
                return self.fail(409, f"run is {j.status}: no scene yet")
            self.set_header("Content-Type", "application/json")
            self.finish(p.read_bytes())

    class Events(tornado.websocket.WebSocketHandler):
        def open(self, run_id):
            self.run_id = run_id
            j = manager.jobs.get(run_id)
            if j is None:
                self.close(1008, "no such run")
                return
            manager.listeners[run_id].add(self)
            for e in list(j.events):  # replay what was missed
                self.send(json.dumps(e, default=_json))

        def send(self, msg):
            try:
                self.write_message(msg)
            except tornado.websocket.WebSocketClosedError:
                manager.listeners[self.run_id].discard(self)

        def on_close(self):
            manager.listeners[getattr(self, "run_id", "")].discard(self)

    class Static(tornado.web.StaticFileHandler):
        def set_extra_headers(self, path):
            # a local tool that is edited in place: never serve a stale viewer
            self.set_header("Cache-Control", "no-store")

    rid = r"([0-9a-f]{12})"
    return tornado.web.Application(
        [
            (r"/", Index),
            (r"/health", Health),
            (r"/runs", Runs),
            (rf"/runs/{rid}", OneRun),
            (rf"/runs/{rid}/(cancel|pause|resume)", Action),
            (rf"/runs/{rid}/artifacts", Artifacts),
            (rf"/runs/{rid}/artifacts/([A-Za-z0-9_.\-]+)", Artifacts),
            (rf"/runs/{rid}/scene", Scene),
            (rf"/runs/{rid}/events", Events),
            (r"/static/(.*)", Static, {"path": str(static)}),
        ],
        max_body_size=MAX_BODY,
    )


def serve(host: str = "127.0.0.1", port: int = 8765, root: str = "runs/service") -> None:
    import tornado.ioloop

    manager = Manager(root)
    app = make_app(manager)
    app.listen(port, address=host)
    manager.loop = tornado.ioloop.IOLoop.current()
    print(f"LithoSim service on http://{host}:{port}  (runs in {root})", flush=True)
    manager.loop.start()
