"""Custom (non-Gradio) web frontend for the curator — a thin FastAPI layer over CuratorEngine.

Gradio's per-interaction round-trip + full DOM reconciliation does not scale to 25k+ instances (every
click re-serialises/re-renders the whole component tree). This serves WINDOWED JSON + LAZY per-instance
crop images, so the browser only ever fetches what is on screen, mutations are targeted, and the
partition/instance count stops driving responsiveness. All curation logic is reused from CuratorEngine
unchanged — this is purely a transport + UI swap.

Run:  python -m chevron.server --project DIR [--port 7870]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

# module level, not inside create_app: with postponed annotations FastAPI resolves `request: Request`
# against the module's globals, and an unresolved name silently becomes a required query parameter
from starlette.requests import Request

from .device import describe as device_info
from .device import resolve_device
from .engine import CuratorEngine

WEB = Path(__file__).parent / "web"


def _png_bytes(arr) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


def _names(raw) -> str | list[str] | None:
    """One backend name, or several ("a,b" or ["a", "b"]) — whose re-mask candidates get pooled."""
    names = [str(n).strip() for n in (raw if isinstance(raw, list) else str(raw or "").split(","))]
    names = list(dict.fromkeys(n for n in names if n))
    return None if not names else names[0] if len(names) == 1 else names


def _png_data_uri(arr) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(arr)).decode("ascii")


def _png_gray_uri(arr) -> str:
    """Encode a single-channel uint8 array as a grayscale PNG data-URI (for the mask-editor prefill)."""
    import cv2
    ok, buf = cv2.imencode(".png", arr)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _clf_report(eng, rep: dict) -> dict:
    """JSON-safe summary of a classifier-train report (drops the heavy numpy PR curves)."""
    if rep.get("error"):
        return {"ok": False, "error": rep["error"], "skipped": rep.get("skipped_names", []),
                "dropped_nan": rep.get("dropped_nan_features", [])}
    clf = getattr(eng, "_clf", None)
    classes = [eng.state.class_name(c) for c in getattr(clf, "classes", [])]
    youden = {}
    for cid, cv in ((rep.get("pr") or {}).get("curves") or {}).items():
        if cv.get("youden") is not None:
            youden[eng.state.class_name(cid)] = round(float(cv["youden"]), 2)
    return {"ok": True, "algo": rep.get("algo"), "n_classes": rep.get("n_classes", len(classes)),
            "classes": classes, "skipped": rep.get("skipped_names", []), "youden": youden,
            "dropped_nan": rep.get("dropped_nan_features", [])}


def _partition_rows(eng: CuratorEngine, query: str = "", kind: str = "all"):
    """Formatted partition rows (full list; the API windows with offset/limit). `kind` scopes the list so
    FINCH partitions aren't crowded out of the first page by many class pseudo-partitions (classes sort
    first): 'all' | 'part' (FINCH clusters only) | 'class' (assigned-class pseudo-partitions only)."""
    rows = [{"pid": str(r["pid"]), "size": int(r["size"]),
             "score": r["mean_score"], "cls": r["majority_class"] or "", "final": bool(r.get("final"))}
            for r in eng.partition_view()]
    if kind == "part":
        rows = [r for r in rows if not r["pid"].startswith("class:")]
    elif kind == "class":
        rows = [r for r in rows if r["pid"].startswith("class:")]
    q = (query or "").strip().lower()
    if q:
        rows = [r for r in rows if q in r["pid"].lower() or q in r["cls"].lower()]
    return rows


class NoProjectOpen(Exception):
    """The request needs a project and its tab/session has none (or it was deleted meanwhile)."""


def _make_engine_proxy(active, http_exc):
    """A stand-in for `eng` that always resolves to the currently-open engine.

    The endpoint bodies below capture `eng` once, at app-construction time, so swapping projects has
    to happen BEHIND that reference — hence a proxy rather than an `_eng()` accessor threaded through
    ~180 call sites. Access is read-only here (verified: no endpoint assigns to `eng.*`), and with no
    project open every access raises 409 rather than AttributeError-ing into a 500.
    """

    class _EngineProxy:
        __slots__ = ()

        def __getattr__(self, name):
            eng = active.engine
            if eng is None:
                raise NoProjectOpen("no project is open — open one from the launcher at /")
            return getattr(eng, name)

    return _EngineProxy()


def create_app(project: str | None = None, *, engine: CuratorEngine | None = None,
               root: str | None = None, data_root: str | None = None, max_open: int = 3,
               idle_minutes: float = 30, detach_after: float = 20.0):
    """Build the app.

    Either single-project mode (`project` / `engine`, where `/` serves the curator UI directly) or
    multi-project mode (`root`, where `/` serves the launcher and `/app` the curator UI).

    `data_root` (with `root`) makes it HOSTED: sign-in required, a view and an open project per
    browser session, up to `max_open` resident projects (idle ones closed after `idle_minutes`), and
    every client-supplied path confined to `data_root` and `root`. See chevron.hosting.
    """
    from fastapi import Body, FastAPI, HTTPException, Response
    from fastapi.responses import HTMLResponse

    from .context import StaleCluster
    from .hosting import (COOKIE, Hosting, PathGuardMiddleware, SessionMiddleware, SessionProjects,
                          UsingMiddleware, client_ip, is_https, session_cookie)
    from .jobs import DetachMiddleware
    from .pool import ProjectPool

    registry = None
    if root is not None:
        from .projects import ProjectRegistry
        registry = ProjectRegistry(root)

    users = sessions = guard = None
    hosted = data_root is not None
    if hosted:
        if registry is None:
            raise ValueError("hosted mode (data_root) needs a projects root")
        from .auth import SessionStore, Throttle, UserStore
        from .pathguard import PathGuard
        users, sessions = UserStore(registry.root), SessionStore(registry.root)
        guard = PathGuard([data_root, registry.root])
        # per name AND address: a cap per name alone would let anyone lock any account (the admin too)
        throttle = Throttle(5, 600)
    # locally two: a second tab may show another project without reloading one per request
    pool = ProjectPool(registry, max_open=max_open if hosted else 2,
                       idle=idle_minutes * 60 if hosted else None, single_user=not hosted)
    hosting = Hosting(pool=pool, registry=registry, users=users, sessions=sessions, guard=guard)
    active = SessionProjects(hosting)
    if engine is not None:
        active.adopt(engine)
    elif project is not None:
        active.adopt(CuratorEngine(project))

    eng = _make_engine_proxy(active, HTTPException)
    app = FastAPI(title="Chevron")
    app.state.active = active
    app.state.registry = registry
    app.state.eng = eng
    app.state.hosting = hosting
    # added innermost first: Session -> PathGuard -> Detach -> Using -> app
    app.add_middleware(UsingMiddleware, hosting=hosting)
    app.add_middleware(DetachMiddleware, after=detach_after, holder=hosting.jobs,
                       heavy=None if hosted else frozenset())   # locally, runs need not take turns
    app.add_middleware(PathGuardMiddleware, hosting=hosting)
    app.add_middleware(SessionMiddleware, hosting=hosting)

    def _user():
        from .context import current
        c = current()
        return getattr(c, "user", None) if c else None

    def _need_admin():
        if hosted and not (_user() and _user().is_admin):
            raise HTTPException(403, "only an admin can do that")

    # A missing backend is a CONFIGURATION problem the user can act on ("no qseg checkout
    # configured"), not a server fault. Answering 400 with the message beats a bare 500 that tells a
    # newcomer nothing about why sampling did not work.
    from ._bootstrap import BackendUnavailable
    from fastapi.responses import JSONResponse

    @app.exception_handler(BackendUnavailable)
    def _backend_unavailable(request, exc):
        return JSONResponse({"detail": str(exc), "error": str(exc)}, status_code=400)

    # Someone re-clustered since this browser loaded its partitions: acting on a partition id now
    # would hit a different group of instances. The client reloads its partitions instead.
    from .engine import InstanceGone

    @app.exception_handler(InstanceGone)
    def _instance_gone(request, exc):
        return JSONResponse({"detail": str(exc), "error": str(exc), "code": "instance_gone"}, status_code=400)

    @app.exception_handler(NoProjectOpen)
    def _no_project(request, exc):
        return JSONResponse({"detail": str(exc), "error": str(exc), "code": "no_project"}, status_code=409)

    from .pool import ProjectClosing

    @app.exception_handler(ProjectClosing)
    def _project_closing(request, exc):
        return JSONResponse({"detail": str(exc), "error": str(exc), "code": "no_project"}, status_code=409)

    @app.exception_handler(StaleCluster)
    def _stale_cluster(request, exc):
        return JSONResponse({"detail": str(exc), "error": str(exc), "code": "stale_cluster"}, status_code=409)

    # Slow-request log: an endpoint that is fast alone but slow in the app is waiting on something else
    # (a heavy request hogging the threadpool/GIL). Name it: print each slow request with what was in flight.
    import itertools
    import sys
    import time as _time
    _inflight: dict[int, tuple[str, float]] = {}
    _rid = itertools.count()
    _SLOW_S = 1.0

    @app.middleware("http")
    async def _slow_log(request, call_next):
        k, t0 = next(_rid), _time.perf_counter()
        _inflight[k] = (request.url.path, t0)
        try:
            return await call_next(request)
        finally:
            _inflight.pop(k, None)
            dt = _time.perf_counter() - t0
            if dt > _SLOW_S and request.url.path.startswith("/api/"):
                now = _time.perf_counter()
                busy = ", ".join(f"{p} ({now - s:.1f}s)" for p, s in sorted(_inflight.values(), key=lambda x: x[1])[:6])
                print(f"[chevron] slow {request.url.path} {dt:.2f}s" + (f" · in flight: {busy}" if busy else ""),
                      file=sys.stderr, flush=True)

    _NOCACHE = {"Cache-Control": "no-store, must-revalidate"}   # always serve fresh page/JS (no stale UI)

    def _page(name: str) -> HTMLResponse:
        return HTMLResponse((WEB / name).read_text(), headers=_NOCACHE)

    @app.get("/", response_class=HTMLResponse)
    def index():
        # Multi-project installs land on the launcher; a --project install goes straight to work.
        return _page("launcher.html" if registry is not None else "index.html")

    @app.get("/app", response_class=HTMLResponse)
    def curator_page():
        return _page("index.html")

    @app.get("/app.js")
    def appjs():
        return Response((WEB / "app.js").read_text(), media_type="application/javascript", headers=_NOCACHE)

    @app.get("/map3d.js")
    def map3d_js():
        """The 3D view, imported on demand — three.js is not paid for unless 3D is opened."""
        return Response((WEB / "map3d.js").read_text(), media_type="application/javascript",
                        headers=_NOCACHE)

    @app.get("/vendor/{name}")
    def vendor(name: str):
        """Vendored ESM (three.js + OrbitControls). Serving them ourselves is what keeps the frontend
        bundler-free AND free of any runtime CDN dependency."""
        p = (WEB / "vendor" / name).resolve()
        if p.parent != (WEB / "vendor").resolve() or not p.is_file():
            raise HTTPException(404, f"no vendored asset {name!r}")
        return Response(p.read_text(), media_type="application/javascript",
                        headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/account.js")
    def accountjs():
        return Response((WEB / "account.js").read_text(), media_type="application/javascript",
                        headers=_NOCACHE)

    @app.get("/launcher.js")
    def launcherjs():
        return Response((WEB / "launcher.js").read_text(), media_type="application/javascript",
                        headers=_NOCACHE)

    # ---- accounts (hosted mode) ---------------------------------------------
    @app.get("/login", response_class=HTMLResponse)
    def login_page():
        return _page("login.html")

    def _need_hosted():
        if not hosted:
            raise HTTPException(400, "this server has no accounts (start it with --data-root)")

    @app.get("/api/auth/me")
    def auth_me():
        u = _user()
        return {"hosted": hosted, "user": u.name if u else None, "role": u.role if u else None}

    @app.post("/api/auth/login")
    def auth_login(request: Request, body: dict = Body(...)):
        _need_hosted()
        name = str(body.get("username") or "").strip().lower()
        key = f"{name}|{client_ip(request.scope)}"
        if not throttle.allowed(key):
            raise HTTPException(429, "Too many attempts. Try again in a few minutes.")
        user = users.verify(name, str(body.get("password") or ""))
        if user is None:
            throttle.fail(key)
            raise HTTPException(401, "Wrong username or password.")
        throttle.reset(key)
        resp = JSONResponse({"ok": True, "user": user.name, "role": user.role})
        resp.headers.append("set-cookie", session_cookie(sessions.create(user.name), secure=is_https(request.scope),
                                                         max_age=int(sessions.ttl)))
        return resp

    @app.post("/api/auth/logout")
    def auth_logout(request: Request):
        tok = request.cookies.get(COOKIE)
        if hosted and tok:
            sess = sessions.get(tok)
            if sess is not None:
                hosting.drop_views(sess.id)
            sessions.revoke(tok)
        resp = JSONResponse({"ok": True})
        resp.headers.append("set-cookie", f"{COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax")
        return resp

    @app.post("/api/auth/password")
    def auth_password(body: dict = Body(...)):
        _need_hosted()
        u = _user()
        if users.verify(u.name, str(body.get("current") or "")) is None:
            raise HTTPException(400, "The current password is wrong.")
        try:
            users.set_password(u.name, str(body.get("new") or ""))
        except ValueError as e:
            raise HTTPException(400, str(e))
        sessions.revoke_user(u.name, keep=active.session.id)     # signed out everywhere else
        return {"ok": True}

    @app.get("/api/admin/users")
    def admin_users():
        _need_hosted(); _need_admin()
        return {"users": users.list(), "me": _user().name}

    @app.post("/api/admin/users")
    def admin_user_add(body: dict = Body(...)):
        _need_hosted(); _need_admin()
        try:
            u = users.add(str(body.get("name") or ""), str(body.get("password") or ""),
                          role=str(body.get("role") or "member"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "user": {"name": u.name, "role": u.role}}

    @app.post("/api/admin/users/{name}")
    def admin_user_edit(name: str, body: dict = Body(...)):
        _need_hosted(); _need_admin()
        try:
            if body.get("password"):
                users.set_password(name, str(body["password"]))
                sessions.revoke_user(name)                       # a reset signs them out everywhere
            if body.get("role"):
                users.set_role(name, str(body["role"]))
        except KeyError:
            raise HTTPException(404, f"no such user: {name}")
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    @app.delete("/api/admin/users/{name}")
    def admin_user_remove(name: str):
        _need_hosted(); _need_admin()
        try:
            users.remove(name)
        except KeyError:
            raise HTTPException(404, f"no such user: {name}")
        except ValueError as e:
            raise HTTPException(400, str(e))
        sessions.revoke_user(name.strip().lower())
        return {"ok": True}

    @app.get("/api/presence")
    def presence():
        """Who else has this project open right now (Google Docs-style avatars)."""
        return {"users": hosting.presence(active.pid, active.session)}

    # ---- projects (multi-project mode only) --------------------------------
    def _need_registry():
        if registry is None:
            raise HTTPException(400, "server is in single-project mode (started with --project)")
        return registry

    @app.get("/api/session")
    def session():
        """What the shell needs on load: whether a launcher exists, and what is open."""
        info = None
        if registry is not None and active.pid:
            info = registry.summarize(active.pid).to_dict()
        return {"multi_project": registry is not None, "active": active.pid, "project": info}

    @app.get("/api/projects")
    def projects_list():
        reg = _need_registry()
        return {"root": str(reg.root), "active": active.pid,
                "projects": [p.to_dict() for p in reg.list()]}

    @app.post("/api/projects")
    def projects_create(body: dict = Body(...)):
        reg = _need_registry()
        name = str(body.get("name") or "").strip()
        if not name:
            raise HTTPException(400, "name is required")
        info = reg.create(name, body.get("config") or {})
        if body.get("open", True):
            active.open(info.id, reg.path_for(info.id))     # CuratorEngine.__init__ opens it
        return {"ok": True, "project": info.to_dict(), "active": active.pid}

    @app.post("/api/projects/scan")
    def projects_scan(body: dict = Body(...)):
        """List existing projects at a path the user typed. Registers nothing — this only answers
        "what is here?", so the picker can show what it found before anything is adopted."""
        reg = _need_registry()
        raw = str(body.get("path") or "").strip()
        if not raw:
            raise HTTPException(400, "path is required")
        zp = Path(raw).expanduser()
        from . import bundle
        # a project bundle — the .zip, or the folder a browser unpacked it into — is offered for IMPORT
        if (zp.is_file() and zp.suffix.lower() == ".zip") or bundle.is_bundle_dir(zp):
            try:
                m = bundle.read_manifest(zp)
            except Exception as e:
                raise HTTPException(400, str(e))
            return {"path": str(zp), "found": [{
                "path": str(zp), "name": m.get("name") or zp.stem, "bundle": True, "known_as": None,
                "n_images": m.get("n_images", len(m.get("images") or {})), "exported": m.get("exported"),
                "left_out": sorted((m.get("left_out") or {}).keys())}]}
        try:
            found = reg.discover(raw)
        except OSError as e:                                 # missing, not a dir, unreadable
            raise HTTPException(400, str(e))
        return {"path": str(Path(raw).expanduser()), "found": found}

    @app.post("/api/projects/link")
    def projects_link(body: dict = Body(...)):
        """Adopt an existing project directory in place — it keeps living where the user put it."""
        reg = _need_registry()
        raw = str(body.get("path") or "").strip()
        if not raw:
            raise HTTPException(400, "path is required")
        name = str(body.get("name") or "").strip() or None
        try:
            info = reg.link(raw, name)
        except (OSError, ValueError) as e:
            raise HTTPException(400, str(e))
        if body.get("open", False):
            active.open(info.id, reg.path_for(info.id))
        return {"ok": True, "project": info.to_dict(), "active": active.pid}

    @app.post("/api/projects/{pid}/unlink")
    def projects_unlink(pid: str):
        """Drop a linked project from the launcher. The directory itself is left alone."""
        reg = _need_registry()
        _need_admin()
        with active.closed_for_everyone(pid) as ok:
            if not ok:
                raise HTTPException(409, "a job is still running on this project")
            try:
                reg.unlink(pid)
            except KeyError:
                raise HTTPException(404, f"no linked project: {pid}")
        return {"ok": True, "active": active.pid}

    @app.post("/api/projects/{pid}/open")
    def projects_open(pid: str):
        reg = _need_registry()
        if not reg.exists(pid):
            raise HTTPException(404, f"no such project: {pid}")
        active.open(pid, reg.path_for(pid))                  # CuratorEngine.__init__ opens it
        return {"ok": True, "active": active.pid, "project": reg.summarize(pid).to_dict()}

    @app.post("/api/projects/close")
    def projects_close():
        _need_registry()
        active.close()
        return {"ok": True, "active": None}

    @app.post("/api/projects/{pid}/rename")
    def projects_rename(pid: str, body: dict = Body(...)):
        reg = _need_registry()
        name = str(body.get("name") or "").strip()
        if not name:
            raise HTTPException(400, "name is required")
        try:
            return {"ok": True, "project": reg.rename(pid, name).to_dict()}
        except KeyError:
            raise HTTPException(404, f"no such project: {pid}")

    @app.delete("/api/projects/{pid}")
    def projects_delete(pid: str):
        reg = _need_registry()
        _need_admin()
        with active.closed_for_everyone(pid) as ok:              # handles go before the dir
            if not ok:
                raise HTTPException(409, "a job is still running on this project")
            try:
                reg.delete(pid)
            except KeyError:
                raise HTTPException(404, f"no such project: {pid}")
            except ValueError as e:                          # linked: unlink, never rmtree
                raise HTTPException(400, str(e))
        return {"ok": True, "active": active.pid}

    @app.get("/api/projects/{pid}/bundle")
    def projects_bundle(pid: str):
        """The project as ONE zip — state, masks, history, snapshots AND its images and source COCO
        files — for another machine to import and carry on from (chevron.bundle). An open project is
        flushed first so the zip holds its latest state."""
        import tempfile
        from starlette.background import BackgroundTask
        from fastapi.responses import FileResponse
        reg = _need_registry()
        if not reg.exists(pid):
            raise HTTPException(404, f"no such project: {pid}")
        if pool.peek(pid) is not None:
            pool.peek(pid).flush()
        tmpdir = Path(tempfile.mkdtemp(prefix="chevron-bundle-"))
        out = tmpdir / f"{pid}-{_time.strftime('%Y%m%d')}.chevron.zip"
        reg.export_bundle(pid, out)
        import shutil
        return FileResponse(out, media_type="application/zip", filename=out.name,
                            background=BackgroundTask(shutil.rmtree, tmpdir, ignore_errors=True))

    @app.post("/api/projects/import")
    def projects_import(body: dict = Body(...)):
        """Unpack a project bundle (a path on this machine) as a new project, images included."""
        reg = _need_registry()
        raw = str(body.get("path") or "").strip()
        if not raw:
            raise HTTPException(400, "path is required")
        zp = Path(raw).expanduser()
        if not zp.exists():
            raise HTTPException(404, f"no such file: {zp}")
        try:
            info = reg.import_bundle(zp, body.get("name"))
        except (ValueError, FileExistsError, OSError) as e:
            raise HTTPException(400, str(e))
        except Exception as e:                               # a corrupt zip: BadZipFile etc.
            raise HTTPException(400, f"{type(e).__name__}: {e}")
        return {"ok": True, "project": info.to_dict()}

    @app.get("/api/state")
    def state():
        cl = eng._cluster
        return {
            "stats": eng.stats(),
            "clustered": cl is not None,
            "rev": cl.token() if cl else None,
            "level": cl["level"] if cl else None,
            "levels": [{"i": i, "n": int(c)} for i, c in enumerate(cl["counts"])] if cl else [],
            "classes": eng.state.class_names(),
            "features": eng.available_features(),
            "feature_nan": sorted(eng.feature_nan_methods()),   # NaN/inf features -> classifier marks them unusable
            "model_config": eng.state.config.get("model", {}).get("config_name"),
            "model_ckpt": eng.state.config.get("model", {}).get("ckpt"),
            "model_overrides": eng.state.config.get("model", {}).get("overrides"),
            "model_train_json": eng.state.config.get("model", {}).get("train_json"),
            # Where this project's images live. Set-up step 1 shows it: pointing at a folder is the one
            # thing the user did before any of this, and a root that resolves to nothing is the usual
            # reason a project looks empty after a proposal run that reported success.
            "image_root": eng.state.image_root(),
            # Project mode + what it supports. The UI gates mask-only tools (refine/merge/substructure)
            # off `capabilities` rather than re-deriving them from `mode` in each view.
            "mode": eng.state.mode(),
            "modality": eng.state.modality(),
            "primary_extractor": eng.state.primary_extractor(),
            "capabilities": eng.state.capabilities(),
        }

    @app.get("/api/device")
    def device():
        """Which accelerator the model work will land on, plus the alternatives and autocast dtype.

        Deliberately NOT folded into `/api/state`: answering imports torch, and `/api/state` is
        polled. A session that only reviews and exports an existing project should never pay for a
        torch import it does not need — so this is asked for, not pushed.
        """
        return device_info()

    # ---- proposal backends: where instances come from -----------------------
    @app.post("/api/project_query")
    def project_query(body: dict = Body(...)):
        """Place a new point on the map: an existing instance, a phrase, or an uploaded image."""
        img = None
        if body.get("image_b64"):
            import cv2
            import numpy as np
            buf = np.frombuffer(base64.b64decode(str(body["image_b64"]).split(",")[-1]), np.uint8)
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is None:
                raise HTTPException(400, "could not decode the uploaded image")
            img = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
        res = eng.project_query(body.get("spec"), iuid=body.get("iuid"), text=body.get("text"), image_rgb=img,
                                extractor=body.get("extractor"), k=int(body.get("k", 12)),
                                method=str(body.get("method", "hnne")), dims=int(body.get("dims", 2)))
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return res

    @app.get("/api/extractors")
    def extractors():
        """The embedding-model dropdown, with availability and install hints."""
        from .extractors.base import list_extractors
        return {"extractors": list_extractors(),
                "present": eng.available_features(), "primary": eng.state.primary_extractor()}

    @app.post("/api/compute_features")
    def compute_features(body: dict = Body(default={})):
        """Add an extractor's features to the current collection (no re-detection)."""
        try:
            res = eng.compute_features(str(body.get("extractor") or "raddino"),
                                       force=bool(body.get("force", False)),
                                       pool=str(body.get("pool", "mask")))
        except KeyError as e:
            raise HTTPException(400, str(e))
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return res

    @app.get("/api/backends")
    def backends():
        """Every proposer with its availability, so the UI can offer what is installable rather than
        only what is installed."""
        from .backends import list_backends
        return {"backends": list_backends()}

    @app.post("/api/image_root")
    def set_image_root(body: dict = Body(...)):
        """Point the project at a different folder of images (`""` clears it).

        The folder is chosen when a project is created, but it is the one setting a user is most
        likely to get wrong first — a typo, a moved drive, a share that was not mounted yet — and a
        wrong root is invisible: proposals just find nothing. Correcting it must not mean editing
        `state.json` by hand or making a second project."""
        res = eng.set_image_root(body.get("root"))
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return res

    @app.post("/api/propose")
    def propose(body: dict = Body(...)):
        """Ingest proposals from a backend. Works on an EMPTY project — this is how a project starts
        without qseg."""
        name = str(body.get("backend") or "").strip()
        if not name:
            raise HTTPException(400, "`backend` is required (see GET /api/backends)")
        try:
            res = eng.propose_instances(
                name, paths=body.get("paths"), image_root=body.get("image_root"),
                coco_path=body.get("coco_path"), limit=body.get("limit"),
                score_thresh=float(body.get("score_thresh", 0.0)),
                nms_iou=body.get("nms_iou", 0.8), source=body.get("source"),
                remask_with=_names(body.get("remask_with")),
                box_pad=float(body.get("box_pad", 0.1)), min_iou=float(body.get("min_iou", 0.3)),
                assign_categories=bool(body.get("assign_categories", False)),
                **(body.get("cfg") or {}))
        except ModuleNotFoundError as e:
            # an optional model package importing something it never declared — a setup problem the
            # user can fix, not a server fault
            raise HTTPException(400, f"missing Python package {e.name!r} — `pip install {e.name}`")
        except KeyError as e:
            raise HTTPException(400, str(e))
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return {**res, "stats": eng.stats(), "sources": eng.sources()}

    @app.post("/api/remask")
    def remask(body: dict = Body(...)):
        """Box-guided re-masking of the project's own instances: each one's box goes to `backend`
        (box prompts for SAM/MedSAM, best-matching prediction inside the box otherwise)."""
        names = _names(body.get("backend")) or []
        names = [names] if isinstance(names, str) else names
        if not names:
            raise HTTPException(400, "`backend` is required (see GET /api/backends)")
        try:
            res = eng.remask_instances(
                names[0] if len(names) == 1 else names, iuids=body.get("iuids"), source=body.get("source") or None,
                box_pad=float(body.get("box_pad", 0.1)), min_iou=float(body.get("min_iou", 0.3)),
                k=int(body.get("k", 5)), only_box=bool(body.get("only_box", False)),
                **(body.get("cfg") or {}))
        except ModuleNotFoundError as e:
            # an optional model package importing something it never declared — a setup problem the
            # user can fix, not a server fault
            raise HTTPException(400, f"missing Python package {e.name!r} — `pip install {e.name}`")
        except KeyError as e:
            raise HTTPException(400, str(e))
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return {**res, "stats": eng.stats()}

    # ---- pick one mask per box (several generated masks of one source box) ----
    @app.get("/api/boxes")
    def boxes(cls: str = "", todo: int = 1, offset: int = 0, limit: int = 30, sort: str = "class"):
        return eng.boxes(cls=cls or None, todo=bool(todo), offset=offset, limit=limit, sort=sort)

    @app.get("/api/box_crop")
    def box_crop(key: str, i: int, max_side: int = 180, mask: int = 1):
        from . import context as _context
        with _context.masks(bool(mask)):                   # an <img> URL: the switch comes as a parameter
            crops = eng.box_choice_crops(key, max_side=int(max_side))
        if not 0 <= i < len(crops):
            raise HTTPException(404, "no such choice")
        return Response(_png_bytes(crops[i]), media_type="image/png")

    @app.post("/api/box_pick")
    def box_pick(body: dict = Body(...)):
        """Keep one choice for a box (reviewed), reject its other instances. review=false only collapses
        the box to that instance — the mask stays a prediction (draw on it next)."""
        r = eng.pick_box_choice(str(body.get("key", "")), int(body.get("index", -1)),
                                review=bool(body.get("review", True)))
        if r.get("error"):
            raise HTTPException(400, r["error"])
        return {**r, "stats": eng.stats()}

    @app.post("/api/box_reject")
    def box_reject(body: dict = Body(...)):
        r = eng.reject_box(str(body.get("key", "")))
        if r.get("error"):
            raise HTTPException(400, r["error"])
        return {**r, "stats": eng.stats()}

    @app.post("/api/box_collapse")
    def box_collapse(body: dict = Body(...)):
        """Every to-do box with several instances keeps its best-ranked one, unreviewed; apply=false counts."""
        r = eng.collapse_boxes(body.get("cls") or None, apply=bool(body.get("apply", False)))
        return {**r, "stats": eng.stats()} if body.get("apply") else r

    @app.post("/api/box_accept_agree")
    def box_accept_agree(body: dict = Body(...)):
        """Accept the best mask of every to-do box that >= min_agree generators agree on; apply=false counts."""
        r = eng.accept_agreeing_boxes(body.get("cls") or None, min_agree=int(body.get("min_agree", 2)),
                                      apply=bool(body.get("apply", False)))
        return {**r, "stats": eng.stats()} if body.get("apply") else r

    @app.get("/api/mask_candidates")
    def mask_candidates(only_unreviewed: int = 0, offset: int = 0, limit: int = 100):
        """The re-mask review queue: instances that have alternative masks to choose from."""
        return eng.mask_candidates(only_unreviewed=bool(only_unreviewed), offset=offset, limit=limit)

    @app.post("/api/mask_candidates/view")
    def mask_candidates_view(body: dict = Body(...)):
        """Every choice for one instance as same-framed thumbnails — index 0 is its original mask."""
        u = body.get("iuid")
        if u not in eng.state.meta or u not in eng._mask_cands:
            raise HTTPException(400, "this instance has no re-mask candidates")
        c = eng._mask_cands[u]
        thumbs = eng.candidate_crops(u, max_side=int(body.get("max_side", 220)))
        return {"iuid": u, "backend": c["backend"], "reviewed": c["reviewed"],
                "original_box_only": bool(c.get("original_box_only", False)),
                "current": eng._current_candidate(u),
                "scores": [None] + [round(x["score"], 3) for x in c["cands"]],
                "by": [None] + [x.get("by") or [c["backend"]] for x in c["cands"]],
                "thumbs": [_png_data_uri(t) for t in thumbs]}

    @app.post("/api/mask_candidates/pick")
    def mask_candidates_pick(body: dict = Body(...)):
        """Make one choice the instance's mask (0 = original; omitted = keep the current one) and mark
        it reviewed."""
        idx = body.get("index")
        res = eng.pick_mask_candidate(str(body.get("iuid") or ""), None if idx is None else int(idx))
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return {**res, "stats": eng.stats()}

    @app.get("/api/kinds")
    def kinds():
        return eng.kinds()

    @app.post("/api/kind_filter")
    def kind_filter(body: dict = Body(default={})):
        return eng.set_kind_filter(granularity=body.get("granularity"), modality=body.get("modality"))

    @app.post("/api/cluster")
    def cluster(body: dict = Body(default={})):
        feats = body.get("features") or ["decoder"]
        try:
            info = eng.cluster({m: 1.0 for m in feats})
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"ok": True, **info, "rev": eng._cluster.token() if eng._cluster else None}

    @app.post("/api/level")
    def set_level(body: dict = Body(...)):
        eng.set_level(int(body["level"]))
        return {"ok": True, "rev": eng._cluster.token() if eng._cluster else None}

    @app.get("/api/statistics")
    def statistics():
        return eng.statistics()

    @app.get("/api/activity")
    def activity(bins: int = 48, session_gap_s: float = 1800.0):
        """Read-only curation-activity timeline from the append-only logs — for the Activity tab."""
        return eng.activity_summary(bins=int(bins), session_gap_s=float(session_gap_s))

    @app.post("/api/import_proposals")
    def import_proposals(body: dict = Body(...)):
        """Ingest an external model's proposals (a COCO on the project's images) as a tagged SOURCE, so they
        join the shared embedding/cluster/Map space and become filterable by source in every tab."""
        path, source = (body.get("path") or "").strip(), (body.get("source") or "").strip()
        if not path or not source:
            raise HTTPException(400, "both `path` (COCO json) and `source` (model label) are required")
        res = eng.import_proposals_coco(path, source=source, with_raddino=body.get("with_raddino"))
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return {**res, "stats": eng.stats(), "sources": eng.sources()}

    @app.get("/api/version")
    def version():
        """Monotonic state stamp for multi-session live-refresh: clients poll this and, when `serial` jumps
        past what their own actions produced, another session changed the shared data -> offer a refresh."""
        return {"serial": eng._mutation_serial, "coll_version": eng.state.coll_version,
                "scope": eng._scope_id, "scope_token": eng._scope_token}

    @app.get("/api/sources")
    def sources():
        """Distinct proposal sources (which model proposed each instance) + counts + the active facet."""
        return eng.sources()

    @app.post("/api/source_filter")
    def source_filter(body: dict = Body(default={})):
        """Show only instances from `sources` (multi-select facet; None/[]/'all' = all). Composes with scope;
        respected in every tab via the shared view predicate."""
        res = (eng.set_method_filter(body.get("methods")) if "methods" in body
               else eng.set_source_filter(body.get("sources")))
        return {**res, "stats": eng.stats()}

    @app.get("/api/projection_points")
    def projection_points(method: str = "hnne", dims: int = 2):
        """Latent-space Map: 2D/3D projection of in-scope instances + per-point color fields (state / class /
        partition / score). Label-independent, cached; recomputes on ingest / re-cluster / scope change."""
        res = eng.projection_points(method=str(method), dims=int(dims))
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return res

    @app.get("/api/partitions")
    def partitions(offset: int = 0, limit: int = 100, query: str = "", kind: str = "all"):
        rows = _partition_rows(eng, query, kind)
        cl = eng._cluster
        return {"total": len(rows), "rows": rows[offset:offset + limit], "rev": cl.token() if cl else None}

    def _items(iuids):
        # image_id is a 56-bit hash (> 2^53) -> emit as a STRING so JS doesn't round it (a rounded id
        # round-trips to a non-existent image -> "no instances on this image"). JS passes it back verbatim.
        return [{"iuid": u, "caption": eng._caption(u), "image_id": str(int(eng.state.meta[u].image_id)),
                 "mr": eng.mask_reviewed(u)} for u in iuids]

    @app.get("/api/instances")
    def instances(pid: str, offset: int = 0, limit: int = 60,
                  pred: str | None = None, gate_mult: float = 1.0):
        # pred (a class name | "reject" | "none") restricts to the partition members the 1-NN classifier
        # predicts as that label, at the given gate — backs the clickable class/reject subset filter.
        iu = (eng.partition_iuids_predicted(pid, label=pred, gate_mult=float(gate_mult))
              if pred is not None else eng.partition_iuids(pid))
        return {"total": len(iu), "items": _items(iu[offset:offset + limit])}

    @app.get("/api/partition_suggestion")
    def partition_suggestion(pid: str, gate_mult: float = 1.0, thr: float | None = None):
        """1-NN 'most likely class' (+ reject likelihood, + 'no likely class' gate) for the selected
        partition. Read-only; n/a and error cases come back as JSON (not HTTP errors)."""
        return eng.partition_class_suggestion(pid, gate_mult=float(gate_mult),
                                              thr=(float(thr) if thr is not None else None))

    @app.get("/api/partition_predictions")
    def partition_predictions(pid: str, gate_mult: float = 1.0, thr: float | None = None):
        """Per-member 1-NN predictions for the partition (items map + threshold/has_reject + n_total/truncated)
        — the per-crop gate markers + clickable class/reject subset for the Partitions tab. Read-only; n/a and
        error cases come back as JSON, not HTTP errors."""
        mp = eng._partition_member_preds(pid, gate_mult=float(gate_mult),
                                         thr=(float(thr) if thr is not None else None))
        return {k: mp[k] for k in ("pid", "items", "threshold", "has_reject", "n_classes",
                                   "n_total", "truncated", "verdict", "top_class", "spec",
                                   "dropped_features") if k in mp} | (
                   {"error": mp["error"]} if "error" in mp else {}) | (
                   {"note": mp["note"]} if "note" in mp else {})

    @app.post("/api/accept_partition_subset")
    def accept_partition_subset(body: dict = Body(...)):
        """One-click APPLY of a predicted bucket: assign the members predicted as a class to that class, or
        reject those predicted 'reject'. Skips already-categorized members."""
        out = eng.accept_partition_subset(str(body["pid"]), label=str(body["label"]),
                                          gate_mult=float(body.get("gate_mult", 1.0)),
                                          thr=(float(body["thr"]) if body.get("thr") is not None else None))
        return {"ok": True, **out, "stats": eng.stats(), "classes": eng.state.class_names()}

    @app.get("/api/image_suggestion")
    def image_suggestion(image_id: int, gate_mult: float = 1.0, thr: float | None = None):
        """The 1-NN classifier applied to EVERY instance of an image: per-instance predicted class/reject/none
        + a per-label summary (In-image analog of /api/partition_suggestion). Read-only."""
        return eng.image_class_suggestion(int(image_id), gate_mult=float(gate_mult),
                                          thr=(float(thr) if thr is not None else None))

    @app.post("/api/accept_partition_suggestion")
    def accept_partition_suggestion(body: dict = Body(...)):
        """One-click APPLY the partition recommendation: assign the whole partition to the most-likely class,
        reject it, or do nothing ('no likely class')."""
        out = eng.accept_partition_suggestion(str(body["pid"]), gate_mult=float(body.get("gate_mult", 1.0)),
                                              thr=(float(body["thr"]) if body.get("thr") is not None else None))
        return {"ok": True, **out, "stats": eng.stats(), "classes": eng.state.class_names()}

    @app.post("/api/accept_image_predictions")
    def accept_image_predictions(body: dict = Body(...)):
        """One-click APPLY every instance of an image to its predicted class / reject ('no likely class' left)."""
        out = eng.accept_image_predictions(int(body["image_id"]), gate_mult=float(body.get("gate_mult", 1.0)),
                                           thr=(float(body["thr"]) if body.get("thr") is not None else None))
        return {"ok": True, **out, "stats": eng.stats(), "classes": eng.state.class_names()}

    @app.get("/api/instance_peers")
    def instance_peers(iuid: str, limit: int = 120):
        """Partition peers of an instance — the same-partition samples of the Refine tab's currently
        previewed instance (NOT a global search). Falls back to the instance alone when it has no
        partition (rejected / merged-away / not clustered)."""
        if iuid not in eng.state.meta:
            raise HTTPException(404, "unknown iuid")
        pid = eng.partition_of(iuid)
        iu = eng.partition_iuids(pid) if pid is not None else [iuid]
        label = (None if pid is None else f"class {eng.state.class_name(pid[6:])}" if str(pid).startswith("class:")
                 else f"cluster {pid}")
        return {"pid": (str(pid) if pid is not None else None), "label": label, "total": len(iu),
                "items": _items(iu[:limit])}

    @app.get("/api/crop")
    def crop(iuid: str, mask: int = 1, max_side: int = 256, context: int = 0):
        if iuid not in eng.state.meta:
            raise HTTPException(404, "unknown iuid")
        arr = eng.crop(iuid, mask_overlay=bool(mask), max_side=int(max_side), context=bool(context))
        # content-stable per (iuid,mask,context) — unless the image could not be read: a black stand-in
        # must not stick in the browser for a year
        cc = "max-age=31536000" if eng.image_ok(iuid) else "no-store"
        return Response(_png_bytes(arr), media_type="image/png", headers={"Cache-Control": cc})

    @app.post("/api/crops")
    def crops(body: dict = Body(...)):
        """Batch crop thumbnails: a whole grid page of crops as data-URIs in ONE request (vs one GET per
        cell). Per-crop work is the same server-cached eng.crop(); this collapses the round-trips + the
        browser's 6-connections-per-host cap so a set of instances renders together at scale."""
        mask, ctx, ms = bool(body.get("mask", 1)), bool(body.get("context", 0)), int(body.get("max_side", 256))
        iuids = [u for u in (body.get("iuids") or [])[:200] if u in eng.state.meta]
        # Render SERIALLY (eng.crop touches the lock-free _IMG_CACHE/_CROP_CACHE), then encode PNG+base64 in
        # PARALLEL — cv2.imencode releases the GIL and encoding touches no shared cache, so the per-crop encode
        # (the dominant cost of a grid page) overlaps across threads instead of serializing on the request thread.
        arrs = [eng.crop(u, mask_overlay=mask, max_side=ms, context=ctx) for u in iuids]
        if len(arrs) <= 2:
            uris = [_png_data_uri(a) for a in arrs]
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(8, len(arrs))) as ex:
                uris = list(ex.map(_png_data_uri, arrs))
        return {"crops": dict(zip(iuids, uris))}

    @app.get("/api/images")
    def images(query: str = "", limit: int = 100, pid: str | None = None):
        """Windowed image-id list (most-populated first) + per-image instance count, respecting the
        active ingest scope — so the file picker never ships thousands of options. `pid` (the rail's
        class/partition) narrows it to the images holding that scope."""
        return eng.image_counts(query=query, limit=limit, pid=pid)

    @app.get("/api/image_ranking")
    def image_ranking(order: str = "easy", gate_mult: float = 1.0, query: str = "", limit: int = 200,
                      diversity: float = 0.0, pid: str | None = None):
        """Image picker ordered by ESTIMATED MANUAL WORK LEFT from the trained 1-NN classifier (order='easy'
        -> quick wins first, 'hard' -> most-work first). `diversity` (0..1) class-variety re-ranks the head so
        it spans many predicted classes instead of repeating the over-represented ones (counters labeling bias).
        Each item carries work_est / n_auto / n_none / top_class / done so the picker can annotate residual
        effort + class. Read-only; falls back to most-populated order with no labels."""
        return eng.image_workload_ranking(order=order, gate_mult=gate_mult, query=query, limit=limit,
                                          diversity=diversity, pid=pid)

    @app.get("/api/ingests")
    def ingests():
        """List recorded (re)inference runs + the active scope, for the 'Scope: latest ingest' selector."""
        return {"ingests": eng.list_ingests(), "scope": eng._scope_id}

    @app.post("/api/scope")
    def scope(body: dict = Body(default={})):
        """Restrict the cluster pool + image picker to one ingest's instances (ingest_id=None/'all' = clear)."""
        res = eng.set_scope(body.get("ingest_id"))
        return {**res, "stats": eng.stats()}

    @app.post("/api/reset")
    def reset(body: dict = Body(default={})):
        """Drop EVERYTHING (full reset) — every instance + all curation + classes + ingest/merge/history
        logs; keeps only the project config. IRREVERSIBLE: requires {"confirm": true}."""
        if not body.get("confirm"):
            raise HTTPException(400, "reset requires confirm=true")
        _need_admin()
        mw = hosting.jobs.get("mw")
        if mw is not None and active.pid and mw.running_for(active.pid):
            raise HTTPException(409, "a job is still running on this project")
        return {"ok": True, "stats": eng.reset(keep_config=True)}

    @app.post("/api/assign")
    def assign(body: dict = Body(...)):
        iuids, cls = body.get("iuids") or [], (body.get("cls") or "").strip()
        if iuids and cls:
            eng.assign(iuids, cls)
        return {"ok": True, "stats": eng.stats(), "classes": eng.state.class_names()}

    @app.post("/api/reject")
    def reject(body: dict = Body(...)):
        if body.get("iuids"):
            eng.set_background(body["iuids"])
        return {"ok": True, "stats": eng.stats()}

    @app.post("/api/accept_masks")
    def accept_masks(body: dict = Body(...)):
        """Accept the current masks as reviewed: `iuids`, or a whole scope by `pid`."""
        iu = body.get("iuids") or (eng.partition_iuids(str(body["pid"])) if body.get("pid") is not None else [])
        return {"ok": True, "n": eng.accept_masks(list(iu)), "stats": eng.stats()}

    @app.post("/api/reject_partition")
    def reject_partition(body: dict = Body(...)):
        """Reject a WHOLE partition (every instance -> background) by pid, server-side (no iuid round-trip)."""
        n = eng.reject_partition(str(body["pid"])) if body.get("pid") else 0
        return {"ok": True, "n": n, "stats": eng.stats()}

    @app.post("/api/dedup_scope")
    def dedup_scope(body: dict = Body(...)):
        """Duplicates in a rail scope (by `pid`, or explicit `iuids` for client-only scopes), per image, by
        mask/box-IoU or mask overlap NMS: reviewed masks win (anchor even from outside the scope; only
        another reviewed one removes them), then the highest score, then the larger mask. `apply` false = preview; true = reject them (one undoable step)."""
        metric = str(body.get("metric", "overlap"))
        if metric not in ("mask", "box", "overlap"):
            raise HTTPException(400, "metric must be 'overlap', 'mask' or 'box'")
        iuids = body.get("iuids") or (eng.partition_iuids(str(body["pid"])) if body.get("pid") else [])
        res = eng.scope_duplicates(list(iuids), float(body.get("thresh", 0.8)), metric=metric,
                                   prefer=body.get("prefer"), same_class=bool(body.get("same_class")))
        if body.get("apply") and res["reject"]:
            eng.set_background(res["reject"])
        return {"ok": True, "n": len(res["reject"]), "n_images": res["n_images"], "n_scope": len(iuids),
                "reject": res["reject"], "applied": bool(body.get("apply")), "stats": eng.stats()}

    @app.post("/api/unassign")
    def unassign(body: dict = Body(...)):
        if body.get("iuids"):
            eng.remove_from_class(body["iuids"])
        return {"ok": True, "stats": eng.stats()}

    @app.post("/api/merge")
    def merge(body: dict = Body(...)):
        iuids = body.get("iuids") or []
        n = eng.merge_instances(iuids, mode=body.get("mode", "union")) if len(iuids) >= 2 else 0
        return {"ok": True, "n_groups": int(n), "stats": eng.stats()}

    @app.post("/api/export")
    def export(body: dict = Body(default={})):
        # Sample-mode items have no masks, so COCO has nothing to encode — export the classification
        # manifest instead of writing empty segmentations.
        if not eng.state.capabilities()["coco_export"]:
            res = eng.export_manifest(include_rejected=bool(body.get("include_rejected", False)))
            if res.get("error"):
                raise HTTPException(400, res["error"])
            return {**res, "kind": "manifest", "stats": eng.stats()}
        if not (eng.collection and eng.collection.get("records")):
            raise HTTPException(400, "Nothing to export yet: get masks for this project first.")
        held = eng.release_held_images()
        path = eng.export_coco(partial_labels=bool(body.get("partial", False)),
                               class_agnostic=bool(body.get("class_agnostic", False)))
        return {"ok": True, "path": str(path), "partial": bool(body.get("partial", False)),
                "class_agnostic": bool(body.get("class_agnostic", False)), "stats": eng.stats(),
                "release_policy": eng.state.release_policy, "held_back": len(held)}

    @app.get("/api/exports/{name}")
    def export_download(name: str):
        """One file of the open project's exports/, as a download: on a hosted server the path an
        export reports is on the server, where the person who made it cannot open it."""
        from fastapi.responses import FileResponse
        d = Path(eng.store.export_dir).resolve()
        p = (d / name).resolve()
        if p.parent != d or not p.is_file():
            raise HTTPException(404, f"no such export: {name}")
        return FileResponse(p, filename=p.name)

    @app.post("/api/assign_coco_categories")
    def assign_coco_categories(body: dict = Body(default={})):
        """Label the project's existing instances with a COCO file's categories."""
        res = eng.assign_coco_categories(body.get("coco_path") or None,
                                         overwrite=bool(body.get("overwrite", False)),
                                         source=body.get("source") or None)
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return {**res, "stats": eng.stats(), "classes": eng.state.class_names()}

    @app.post("/api/export_patched")
    def export_patched(body: dict = Body(default={})):
        """The source COCO with only the changed masks (segmentation / area / bbox) rewritten."""
        res = eng.export_patched_coco(body.get("coco_path") or None)
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return res

    # ---- Phase 2: undo/redo, in-image, classifier, refine, rejected, sampling ----
    def _undo_redo(fn):
        op = fn()
        res = {"ok": True, "op": op, "stats": eng.stats(), "classes": eng.state.class_names()}
        if op is None and eng.undo_conflict:
            res.update(ok=False, error=f"Can't {fn.__name__}: {eng.undo_conflict}.")
        return res

    @app.post("/api/undo")
    def undo(body: dict = Body(default={})):
        return _undo_redo(eng.undo)

    @app.post("/api/redo")
    def redo(body: dict = Body(default={})):
        return _undo_redo(eng.redo)

    @app.get("/api/image_instances")
    def image_instances(image_id: int, offset: int = 0, limit: int = 120):
        iu = eng.image_instance_iuids(int(image_id))
        return {"total": len(iu), "items": _items(iu[offset:offset + limit])}

    @app.post("/api/add_instance")
    def add_instance(body: dict = Body(...)):
        """A NEW instance on an image from a box the user drew (`box` in image pixels, or `box_frac` in
        fractions of the image): `method` "samhq" / "sam" segments it, "box" fills it (then refine it in
        the mask editor). Optional `cls` (a name) or `cid` assigns it."""
        cls = (str(body.get("cls") or "").strip() or None)
        if not cls and body.get("cid") in eng.state.taxonomy:   # the rail's class scope, by id
            cls = eng.state.class_name(body["cid"])
        res = eng.add_instance(int(body["image_id"]), box=body.get("box"), box_frac=body.get("box_frac"),
                               method=str(body.get("method") or "samhq"), cls=cls)
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return {**res, "stats": eng.stats()}

    @app.get("/api/image_classes")
    def image_classes(image_id: int):
        """Per-class instance counts on one image (the rail's "N here" in the Image view)."""
        return {"classes": eng.image_class_counts(int(image_id))}

    @app.get("/api/image_info")
    def image_info(image_id: int):
        """The image's file name and the annotator's note (Image view)."""
        i = int(image_id)
        return {"image_id": i, "file_name": eng.image_file_names().get(i, ""),
                "note": eng.store.load_notes().get(str(i), "")}

    @app.get("/api/image_notes")
    def image_notes():
        """Every image note: {image_id: {note, file_name}}."""
        return {"notes": eng.image_notes()}

    @app.post("/api/image_note")
    def image_note(body: dict = Body(...)):
        """Set the note of one image ({image_id, note}; an empty note removes it)."""
        res = eng.set_image_note(int(body["image_id"]), body.get("note") or "")
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return res

    @app.get("/api/image_overlay")
    def image_overlay(image_id: int, color_by: str = "partition", masks: int = 1, max_side: int = 900,
                      focus: str = ""):
        arr = eng.image_overlay(int(image_id), color_by=color_by, show_masks=bool(masks), max_side=int(max_side),
                                focus=[u for u in focus.split(",") if u])
        return Response(_png_bytes(arr), media_type="image/png")

    # ---- image-level release gate ----
    @app.get("/api/release_images")
    def release_images(filter: str = "all", offset: int = 0, limit: int = 24):
        """Windowed list of FINAL images (fully categorized, >1 instance) + gate stats, for the Release tab."""
        return eng.release_view(filter=filter, offset=int(offset), limit=int(limit))

    @app.post("/api/release_policy")
    def release_policy(body: dict = Body(...)):
        """Choose what the export does with the gate: "off" (default — export everything curated),
        "exclude_rejected", or "accepted_only". The gate itself is always usable as a review aid; this
        is the only thing that makes a missing sign-off withhold an image."""
        return {"ok": True, "policy": eng.set_release_policy(str(body.get("policy", "off"))),
                "stats": eng.release_stats()}

    @app.post("/api/release_set")
    def release_set(body: dict = Body(...)):
        """Accept/reject whole images FOR RELEASE (image-level gate; not instance reject). status in
        {accepted, rejected, pending} (pending clears)."""
        ids = body.get("image_ids") or ([body["image_id"]] if body.get("image_id") is not None else [])
        n = eng.set_release([int(i) for i in ids], str(body.get("status", "")))
        return {"ok": True, "n": n, "stats": eng.release_stats()}

    @app.post("/api/match_image")
    def match_image(body: dict = Body(...)):
        """Find the partition whose instance is closest to an uploaded reference image, in the chosen
        feature space (default roialign). Image sent as a base64 data-URI (no multipart dep)."""
        import cv2
        import numpy as np
        b64 = (body.get("image") or "").split(",")[-1]
        if not b64:
            raise HTTPException(400, "no image")
        arr = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            raise HTTPException(400, "could not decode image")
        res = eng.match_image(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB),
                              feature=body.get("feature", "raddino"), k=int(body.get("k", 12)))
        if "error" not in res:
            for key in ("matches", "matches_class", "matches_pool"):
                for m in res.get(key, []):
                    m["crop"] = _png_data_uri(eng.crop(m["iuid"], max_side=160))
        return res

    @app.get("/api/progress")
    def progress():
        """Live progress of the running inference/RAD-DINO job (polled by the UI; served from another worker
        thread while the blocking inference POST runs — torch releases the GIL so this stays responsive).
        `queue`: the server-wide heavy-job slot, so a run waiting behind someone else's says so."""
        mw = hosting.jobs.get("mw")
        return {**eng.progress(), "queue": mw.heavy_state() if mw else None}

    @app.get("/api/features")
    def features():
        """Feature methods present in the collection (the selectors' source of truth) + whether RAD-DINO
        (mask-pooled, the best fine-device feature) has been extracted."""
        avail = eng.available_features()
        return {"available": avail, "has_raddino": "raddino" in avail,
                "nan": sorted(eng.feature_nan_methods())}      # features with NaN/inf -> not classifier-selectable

    @app.post("/api/scaled_pseudolabel")
    def scaled_pseudolabel(body: dict = Body(default={})):
        """Train-on-sample, propagate-at-scale: shard the seg model over a folder (or the processed pool),
        propagate labels (classifier | reference | raw), write per-shard COCO + a merged COCO. RAM-bounded."""
        st, nms = _thr(body)
        rep = eng.scaled_pseudolabel(
            directory=(body.get("dir") or "").strip() or None, out_dir=(body.get("out_dir") or "").strip() or None,
            shard_size=int(body.get("shard_size", 2000)), method=body.get("method", "classifier"),
            thresh=float(body.get("thresh", 0.5)), score_thresh=st, nms_iou=nms,
            pool=body.get("pool", "bbox"), class_agnostic=bool(body.get("class_agnostic", False)),
            limit=(int(body["limit"]) if body.get("limit") else None))
        if rep.get("error"):
            raise HTTPException(400, rep["error"])
        return rep

    @app.post("/api/compute_raddino")
    def compute_raddino(body: dict = Body(default={})):
        """Extract mask-pooled RAD-DINO embeddings for every instance (no re-detection) -> 'raddino' becomes
        a selectable feature for clustering / classifier / substructure / merge-rec / reference suggest."""
        rep = eng.compute_raddino(force=bool(body.get("force", False)), pool=body.get("pool", "mask"))
        if rep.get("error"):
            raise HTTPException(400, rep["error"])
        return rep

    @app.post("/api/recompute_shape")
    def recompute_shape(body: dict = Body(default={})):
        """Recompute the mask-derived shape features (`shape` + `shapecoord`) from each instance's current
        mask, sanitizing NaN/inf (degenerate masks made fitEllipse NaN) -> `shape` is properly stored and
        selectable again. No re-detection."""
        rep = eng.recompute_shape_features()
        if rep.get("error"):
            raise HTTPException(400, rep["error"])
        return rep

    # ---- reference exemplar bank (suggest a fine class for unassigned instances) ----
    @app.post("/api/reference/load")
    def reference_load(body: dict = Body(...)):
        """Build/load the RAD-DINO reference bank from a labeled COCO + bootstrap the taxonomy."""
        path = (body.get("coco_path") or "").strip()
        if not path or not Path(path).exists():
            raise HTTPException(400, f"reference coco not found: {path}")
        rep = eng.load_reference_bank(path, rebuild=bool(body.get("rebuild", False)),
                                      image_root=(body.get("image_root") or "").strip() or None)
        if rep.get("error"):
            raise HTTPException(400, rep["error"])
        return {"ok": True, "class_names": eng.state.class_names(), "n_classes": rep["classes"],
                "exemplars": rep["exemplars"], "added_classes": rep["added_classes"],
                "image_root": rep.get("image_root"), "exemplars_ok": rep.get("exemplars_ok")}

    @app.get("/api/reference/classes")
    def reference_classes():
        return {"loaded": getattr(eng, "_ref_bank", None) is not None, "rows": eng.reference_classes(),
                "last_coco_path": eng.state.config.get("last_reference_coco", "")}

    @app.get("/api/fs/suggest")
    def fs_suggest(path: str = "", limit: int = 40):
        """Filesystem path completions for a path input (Tab-complete + datalist). Lists the children of
        `path` when it ends in '/', else siblings in its directory whose name prefix-matches. Dirs get a
        trailing '/'; only dirs + .json files are surfaced (the reference bank wants a coco.json)."""
        from pathlib import Path as _P
        p = (path or "").strip()
        # a "dir/" lists dir itself, anything else lists its parent: that listed folder must be allowed
        if guard is not None and not guard.allowed(p if p.endswith("/") else str(_P(p or "/").parent)):
            # hosted: outside the data folder there is nothing to list, so offer the folders you MAY use
            return {"items": [r.rstrip("/") + "/" for r in guard.roots if (r.rstrip("/") + "/").startswith(p)][:int(limit)]}
        base = _P(p) if (p.endswith("/") or p == "") else _P(p).parent
        stem = "" if (p.endswith("/") or p == "") else _P(p).name
        base = base if str(base) else _P(".")
        try:
            entries = sorted(base.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
        except (OSError, PermissionError):
            return {"items": []}
        out = []
        for e in entries:
            if stem and not e.name.startswith(stem):
                continue
            if guard is not None and e.name.startswith("."):   # hosted: the server's own files stay unlisted
                continue
            if e.is_dir():
                out.append(str(e) + "/")
            elif e.suffix.lower() == ".json":
                out.append(str(e))
            if len(out) >= int(limit):
                break
        return {"items": out}

    @app.get("/api/reference/exemplars")
    def reference_exemplars(cls: str = "", limit: int = 8):
        bank = getattr(eng, "_ref_bank", None)
        if bank is None:
            return {"items": []}
        return {"items": [{"file_name": e["file_name"], "bbox": e.get("bbox")}
                          for e in bank.exemplars_for(cls, int(limit))]}

    @app.get("/api/reference/exemplar")
    def reference_exemplar(file_name: str = "", x: int = -1, y: int = -1, w: int = -1, h: int = -1):
        bbox = [x, y, w, h] if w > 0 else None
        arr = eng.reference_exemplar(file_name, bbox)
        if arr is None:
            raise HTTPException(404, "exemplar not found")
        return Response(_png_bytes(arr), media_type="image/png")

    @app.post("/api/reference/suggest")
    def reference_suggest(body: dict = Body(...)):
        """Top-k reference classes per instance (for a partition or an explicit iuid list)."""
        ius = body.get("iuids")
        if not ius and body.get("pid"):
            ius = eng.partition_iuids(str(body["pid"]))
        rep = eng.reference_suggest(list(ius or [])[:int(body.get("cap", 120))],
                                    topk=int(body.get("topk", 5)), use_csls=bool(body.get("csls", False)))
        if rep.get("error"):
            raise HTTPException(400, rep["error"])
        return rep

    @app.post("/api/reference/find")
    def reference_find(body: dict = Body(...)):
        """Reverse retrieval: rank the collection's instances/partitions by similarity to a reference CLASS,
        across ALL present instances — no partition preselect needed."""
        cls = str(body.get("cls", "")).strip()
        if not cls:
            raise HTTPException(400, "cls required")
        rep = eng.reference_find_instances(cls, k=int(body.get("k", 24)), knn=int(body.get("knn", 8)),
                                           use_csls=bool(body.get("csls", False)),
                                           dedup_partition=bool(body.get("dedup_partition", True)))
        if rep.get("error"):
            raise HTTPException(400, rep["error"])
        return rep

    @app.post("/api/reference/add")
    def reference_add(body: dict = Body(...)):
        """Self-improving: add confirmed in-domain instances to the bank."""
        return eng.add_to_reference_bank(body.get("iuids") or [])

    @app.post("/api/merge_preview")
    def merge_preview(body: dict = Body(...)):
        iuids = body.get("iuids") or []
        if not iuids:
            return {"img": None}
        arr = eng.merge_result_preview(iuids, body.get("mode", "union"), max_side=320)
        return {"img": _png_data_uri(arr)}

    # ---- learned merge recommender (train on past merges -> suggest new ones) ----
    @app.post("/api/train_merge_recommender")
    def train_merge_recommender(body: dict = Body(...)):
        feats = body.get("features") or ["decoder"]
        rep = eng.train_merge_recommender({m: 1.0 for m in feats}, algo=body.get("algo", "logreg"))
        if rep.get("error"):
            return {"ok": False, "error": rep["error"]}
        return {"ok": True, "n_pos": int(rep.get("n_pos", 0)), "n_neg": int(rep.get("n_neg", 0)),
                "n_merge_events": int(rep.get("n_merge_events", 0)), "youden": round(float(rep.get("youden", 0.5)), 3),
                "n_rejected_neg": int(rep.get("n_rejected_neg", 0)), "undertrained": bool(rep.get("undertrained"))}

    @app.get("/api/recommend_merges")
    def recommend_merges(thresh: float = 0.5, image_id: str = "", max_groups: int = 50):
        """Candidate merge groups (connected components of pair P(merge) >= thresh) — globally, or scoped
        to one image when image_id is given (the In-image-tab in-context suggestions)."""
        if image_id:
            cands = eng.recommend_merges_for_image(int(image_id), float(thresh), max_groups=int(max_groups))
        else:
            cands = eng.recommend_merges(float(thresh), max_groups=int(max_groups))
        return {"trained": getattr(eng, "_merge_clf", None) is not None,
                "groups": [{"iuids": list(c["iuids"]), "image_id": str(int(c["image_id"])),
                            "prob": round(float(c["prob"]), 3), "n": len(c["iuids"])} for c in cands]}

    @app.get("/api/overlap_merges")
    def overlap_merges(image_id: str, thresh: float = 0.5, metric: str = "mask"):
        """Model-free In-image merge candidates: connected components of pairs with mask/box IoU >= thresh."""
        if metric not in ("mask", "box"):
            raise HTTPException(400, "metric must be 'mask' or 'box'")
        cands = eng.overlap_merge_groups(int(image_id), float(thresh), metric=metric)
        return {"groups": [{"iuids": list(c["iuids"]), "image_id": str(int(c["image_id"])),
                            "prob": round(float(c["prob"]), 3), "n": len(c["iuids"])} for c in cands]}

    @app.get("/api/merge_result")
    def merge_result(iuids: str = "", mode: str = "union", max_side: int = 220):
        """PNG of the would-be merged mask (per mode) for a candidate group — lazy <img> for the cards."""
        ius = [u for u in iuids.split(",") if u and u in eng.state.meta]
        if len(ius) < 2:
            raise HTTPException(400, "need >=2 valid iuids")
        arr = eng.merge_result_preview(ius, mode, max_side=int(max_side))
        return Response(_png_bytes(arr), media_type="image/png")

    @app.post("/api/accept_merge")
    def accept_merge(body: dict = Body(...)):
        iuids = body.get("iuids") or []
        if len(iuids) >= 2:
            eng.accept_merge(iuids, mode=body.get("mode", "union"), source=body.get("source", "recommended"))      # logs a positive merge event
        return {"ok": True, "stats": eng.stats(), "classes": eng.state.class_names()}

    @app.post("/api/accept_merge_groups")
    def accept_merge_groups(body: dict = Body(...)):
        n = eng.accept_merge_groups(body.get("groups") or [], mode=body.get("mode", "union"),
                                    source=body.get("source", "overlap"))
        return {"ok": True, "n": n, "stats": eng.stats(), "classes": eng.state.class_names()}

    @app.post("/api/reject_merge")
    def reject_merge(body: dict = Body(...)):
        iuids = body.get("iuids") or []
        if len(iuids) >= 2:
            eng.reject_merge(iuids, source=body.get("source", "recommended"))   # logs a negative (no state change)
        return {"ok": True}

    @app.post("/api/train_classifier")
    def train_classifier(body: dict = Body(...)):
        feats = body.get("features") or ["decoder"]
        rep = eng.train_classifier({m: 1.0 for m in feats}, algo=body.get("algo", "logreg"),
                                   use_unassigned_negatives=bool(body.get("openset", True)),
                                   knn_k=int(body.get("knn_k", 5)), knn_metric=body.get("knn_metric", "cosine"),
                                   knn_weights=body.get("knn_weights", "distance"))
        return _clf_report(eng, rep)

    def _ingest_mode(body, default):
        mode = str(body.get("mode") or default)
        if mode not in CuratorEngine.INGEST_MODES:
            raise HTTPException(400, f"mode must be one of {', '.join(CuratorEngine.INGEST_MODES)}")
        return mode

    def _class_filter(name):
        """`only_class` by name; an unknown name is an error, never silently "every class"."""
        if not name:
            return None
        cid = eng.state.class_id_by_name(str(name))
        if cid is None:
            raise HTTPException(400, f"no class named {name!r}")
        return cid

    @app.get("/api/predict")
    def predict(thresh: float = 0.5, only_class: str = "", offset: int = 0, limit: int = 60):
        cid = _class_filter(only_class)
        preds = sorted(eng.predict_and_threshold(float(thresh), only_class=cid), key=lambda t: -t[2])
        page = preds[offset:offset + limit]
        items = [{"iuid": u, "cls": eng.state.class_name(c), "conf": round(float(conf), 3),
                  "image_id": str(int(eng.state.meta[u].image_id))} for u, c, conf in page]
        return {"total": len(preds), "items": items}

    @app.post("/api/apply_predictions")
    def apply_predictions(body: dict = Body(...)):
        cid = _class_filter(body.get("only_class"))
        n, _ = eng.apply_predictions(float(body.get("thresh", 0.5)), only_class=cid,
                                     exclude=set(body.get("exclude") or []))
        return {"ok": True, "n": n, "stats": eng.stats(), "classes": eng.state.class_names()}

    @app.get("/api/recommend_rejections")
    def recommend_rejections(max_conf: float = 0.3, offset: int = 0, limit: int = 60):
        """Unassigned instances the classifier matches to NO class (max prob < max_conf) — reject candidates."""
        recs = eng.recommend_rejections(float(max_conf))
        page = recs[offset:offset + limit]
        items = [{"iuid": u, "cls": eng.state.class_name(c) if c is not None else "?",
                  "conf": round(float(conf), 3),
                  "image_id": str(int(eng.state.meta[u].image_id))} for u, c, conf in page]
        return {"total": len(recs), "items": items}

    @app.post("/api/refine_preview")
    def refine_preview(body: dict = Body(...)):
        try:
            before, after = eng.refine_preview(body["iuid"], body.get("ops", []),
                                               mask_overlay=bool(body.get("mask", 1)),
                                               context=bool(body.get("context", 0)),
                                               max_side=int(body.get("max_side", 512)))
        except RuntimeError as e:                       # e.g. SAM not set up — show it, don't 500
            raise HTTPException(400, str(e))
        u = body["iuid"]
        cid = eng.state.meta[u].assigned_class
        return {"before": _png_data_uri(before), "after": _png_data_uri(after),
                "cls": (eng.state.class_name(cid) if cid else None),
                "mask_state": eng.mask_state(u), "caption": eng._caption(u),
                "image_id": str(int(eng.state.meta[u].image_id)), "has_candidates": u in eng._mask_cands}

    def _scope_args(body):
        return dict(method=str(body.get("method", "recipe")), scope=str(body.get("scope", "group")),
                    ops=body.get("ops") or None,
                    match_thresh=(None if body.get("match_thresh") in (None, "") else float(body["match_thresh"])),
                    iuids=body.get("iuids") or None, sam_model=str(body.get("sam_model", "auto")))

    @app.post("/api/refine_scope/preview")
    def refine_scope_preview(body: dict = Body(...)):
        """"Apply to others" dry-run: a random sample of the scope, current mask vs what the method would make
        of it, + a summary to estimate the full run from. Read-only."""
        try:
            r = eng.refine_scope_preview(str(body.get("ref", "")), sample=int(body.get("sample", 8)),
                                         seed=int(body.get("seed", 0)), **_scope_args(body))
        except RuntimeError as e:                       # e.g. SAM not set up — show it, don't 500
            raise HTTPException(400, str(e))
        if "error" in r:
            raise HTTPException(400, r["error"])
        for it in r["items"]:
            it["before"], it["after"] = _png_data_uri(it["before"]), _png_data_uri(it["after"])
        return r

    @app.post("/api/refine_scope/apply")
    def refine_scope_apply(body: dict = Body(...)):
        """Commit "apply to others" over the same members the preview sampled from (one undoable command)."""
        try:
            r = eng.refine_scope_apply(str(body.get("ref", "")), save_rule=bool(body.get("save_rule", False)),
                                       **_scope_args(body))
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        if "error" in r:
            raise HTTPException(400, r["error"])
        return {**r, "stats": eng.stats(), "classes": eng.state.class_names()}

    @app.post("/api/instances_info")
    def instances_info(body: dict = Body(...)):
        """Caption + image id for an explicit list of instances (the Refine queue built from a selection)."""
        return {"items": _items([u for u in (body.get("iuids") or []) if u in eng.state.meta])}

    @app.post("/api/edit_sam")
    def edit_sam(body: dict = Body(...)):
        """SAM click correction for the hand-draw editor: the canvas mask (prior) + clicks in canvas pixels ->
        the decoded mask as a canvas-resolution grayscale PNG. Read-only — the editor's Save commits."""
        png = body.get("png", "")
        if "," in png:
            png = png.split(",", 1)[1]
        try:
            data = base64.b64decode(png)
            res = eng.edit_sam(body.get("iuid", ""), data, body.get("box"), body.get("points") or [],
                               body.get("labels") or [], model=str(body.get("model", "auto")))
        except (RuntimeError, ValueError) as e:        # SAM not set up / MedSAM / bad clicks — show it, don't 500
            raise HTTPException(400, str(e))
        if "error" in res:
            raise HTTPException(400, res["error"])
        return {"mask": _png_gray_uri(res["mask"])}

    @app.post("/api/revert_mask")
    def revert_mask(body: dict = Body(...)):
        """Drop every refine / draw / re-mask overlay on one instance — back to the record's original mask,
        undoably. Refused for a merged representative: its overlay IS the merge (undo or unmerge instead)."""
        iuid = body.get("iuid", "")
        if iuid not in eng.state.meta:
            raise HTTPException(404, "unknown iuid")
        if eng.state.meta[iuid].merge_members:
            raise HTTPException(400, "this is a merged instance — reverting would drop the merge; use Undo instead")
        eng.revert_refine(iuid)
        return {"ok": True, "mask_state": eng.mask_state(iuid), "stats": eng.stats()}

    @app.post("/api/apply_refine")
    def apply_refine(body: dict = Body(...)):
        try:
            eng.apply_refine(body["iuid"], body.get("ops", []))
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "stats": eng.stats()}

    @app.post("/api/apply_refine_partition")
    def apply_refine_partition(body: dict = Body(...)):
        """Apply a refine chain to EVERY instance in a partition (finch cluster or class: pseudo-partition)."""
        try:
            n = eng.apply_refine_partition(str(body["pid"]), body.get("ops", []))
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "n": n, "stats": eng.stats()}

    @app.post("/api/propagate_refinement")
    def propagate_refinement(body: dict = Body(...)):
        """Within-partition propagation: replay a refine chain across a reference instance's partition, so
        its peers get the SAME segmentation treatment. ops default to the reference's recorded chain; pid
        defaults to its partition; match_thresh (0-1) gates to RAD-DINO-similar members (GPU/HF)."""
        mt = body.get("match_thresh")
        try:
            res = eng.propagate_refinement(str(body["ref_iuid"]), pid=body.get("pid"),
                                           ops=body.get("ops"),
                                           match_thresh=(float(mt) if mt is not None else None))
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return {"ok": True, **res, "stats": eng.stats()}

    def _xfer_args(body: dict) -> dict:
        """Shared arg parse for the two shape-transfer endpoints."""
        refs = body.get("ref_iuids") or ([body["ref_iuid"]] if body.get("ref_iuid") else [])
        mt, ai = body.get("match_thresh"), body.get("agree_iou")
        return {"ref_iuids": [str(u) for u in refs], "pid": body.get("pid"),
                "match_thresh": (float(mt) if mt not in (None, "") else None),
                "agree_iou": (float(ai) if ai not in (None, "") else None),
                "sam_model": str(body.get("sam_model", "auto"))}

    @app.post("/api/shape_transfer_preview")
    def shape_transfer_preview(body: dict = Body(...)):
        """DRY-RUN the few-shot shape transfer over a sample of the partition: per-member before/after panels
        + IoU vs the original (no writes). Mandatory before a bulk commit. SAM-not-set-up -> 400."""
        a = _xfer_args(body)
        try:
            res = eng.shape_transfer_preview(a["ref_iuids"], pid=a["pid"], match_thresh=a["match_thresh"],
                                             sam_model=a["sam_model"], agree_iou=a["agree_iou"],
                                             sample=int(body.get("sample", 12)))
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        if res.get("error"):
            raise HTTPException(400, res["error"])
        res["items"] = [{**it, "before": _png_data_uri(it["before"]), "after": _png_data_uri(it["after"])}
                        for it in res["items"]]
        return res

    @app.get("/api/edit_view")
    def edit_view(iuid: str, context: int = 0, max_side: int = 640, ops: str = ""):
        """Image + current mask + canvas->image mapping for the hand-draw mask editor (zoomed bbox crop, or the
        whole image when context=1). `ops` (JSON op chain) seeds the editor with that chain's result instead
        of the current mask — "touch up this result". Read-only."""
        if iuid not in eng.state.meta:
            raise HTTPException(404, "unknown iuid")
        try:
            chain = json.loads(ops) if ops else None
        except ValueError:
            raise HTTPException(400, "ops must be a JSON op list")
        try:
            v = eng.edit_view(iuid, context=bool(context), max_side=int(max_side), ops=chain)
        except RuntimeError as e:                       # e.g. SAM not set up — show it, don't 500
            raise HTTPException(400, str(e))
        return {"img": _png_data_uri(v["img"]), "mask": _png_gray_uri(v["mask"]),
                "box": v["box"], "w": v["w"], "h": v["h"], "context": v["context"], "src_box": v.get("src_box")}

    @app.post("/api/set_mask")
    def set_mask(body: dict = Body(...)):
        """Commit a hand-drawn mask (canvas-resolution binary PNG covering `box`) as the instance's effective
        mask, undoably. Pixels outside `box` keep the current mask."""
        png = body.get("png", "")
        if "," in png:
            png = png.split(",", 1)[1]
        try:
            data = base64.b64decode(png)
        except Exception:
            raise HTTPException(400, "bad png payload")
        res = eng.set_mask(str(body["iuid"]), data, body.get("box"))
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return {"ok": True, **res, "stats": eng.stats()}

    @app.post("/api/shape_transfer")
    def shape_transfer(body: dict = Body(...)):
        """COMMIT the few-shot shape transfer to the partition (gated by agree_iou). Mirrors
        /api/propagate_refinement's envelope. SAM-not-set-up -> 400."""
        a = _xfer_args(body)
        try:
            res = eng.shape_transfer(a["ref_iuids"], pid=a["pid"], match_thresh=a["match_thresh"],
                                     sam_model=a["sam_model"], agree_iou=a["agree_iou"])
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        if res.get("error"):
            raise HTTPException(400, res["error"])
        return {"ok": True, **res, "stats": eng.stats()}

    def _chain_label(res: dict) -> dict:
        best = res.get("best", {})
        names = [o.get("name") for o in best.get("chain", [])] or ["(leave as-is)"]
        return {"kind": res.get("kind"), "reward": res.get("reward", "geometric"),
                "chain": names, "ops": best.get("chain", []),
                "score": round(float(best.get("score", 0.0)), 3), "breakdown": best.get("breakdown", {}),
                "candidates": [{"chain": [o.get("name") for o in c["chain"]] or ["(leave as-is)"],
                                "score": round(float(c["score"]), 3)} for c in res.get("candidates", [])]}

    @app.post("/api/auto_refine_preview")
    def auto_refine_preview(body: dict = Body(...)):
        """Stage-1: search the candidate chains for the one THIS mask needs, return its before/after + pick."""
        try:
            before, after, res = eng.auto_refine_preview(body["iuid"], kind=str(body.get("kind", "auto")))
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        return {"before": _png_data_uri(before), "after": _png_data_uri(after), "pick": _chain_label(res)}

    @app.post("/api/auto_refine_apply")
    def auto_refine_apply(body: dict = Body(...)):
        try:
            res = eng.auto_refine_apply(body["iuid"], kind=str(body.get("kind", "auto")))
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "pick": _chain_label(res), "stats": eng.stats()}

    @app.post("/api/auto_refine_many")
    def auto_refine_many(body: dict = Body(...)):
        """Auto-refine a whole partition or class — each instance gets its OWN best chain."""
        kind = str(body.get("kind", "auto"))
        try:
            if body.get("cls"):
                out = eng.auto_refine_class(str(body["cls"]), kind=kind)
            else:
                out = eng.auto_refine_partition(str(body["pid"]), kind=kind)
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "n": out["n"], "kind": out.get("kind"), "reward": out.get("reward"),
                "summary": out["summary"], "stats": eng.stats()}

    @app.post("/api/auto_refine_consensus")
    def auto_refine_consensus(body: dict = Body(...)):
        """Category consensus: the class's MODAL best chain. apply=false previews it (no mutation);
        apply=true applies it uniformly to all the class's instances and saves it as the class rule."""
        cls = (body.get("cls") or "").strip()
        if not cls:
            raise HTTPException(400, "consensus needs a class name")
        kind = str(body.get("kind", "auto"))
        try:
            if body.get("apply"):
                out = eng.auto_refine_class_consensus(cls, kind=kind)
            else:
                cid = eng._resolve_cid(cls)
                out = eng.auto_refine_consensus(eng.class_rule_members(cid), kind=kind) if cid \
                    else {"n": 0, "chain": [], "summary": []}
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "n": out["n"], "kind": out.get("kind"), "reward": out.get("reward"),
                "votes": out.get("votes", 0), "applied": out.get("applied", 0),
                "chain": [o.get("name") for o in out.get("chain", [])] or ["(leave as-is)"],
                "summary": out.get("summary", []), "stats": eng.stats(), "classes": eng.state.class_names()}

    @app.post("/api/apply_class_rule")
    def apply_class_rule(body: dict = Body(...)):
        """Save a refine chain as a class's rule and apply it to all the class's instances."""
        try:
            n = eng.apply_class_rule((body.get("cls") or "").strip(), body.get("ops"))
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "n": n, "stats": eng.stats(), "classes": eng.state.class_names()}

    @app.get("/api/class_rules")
    def class_rules():
        return {"rules": eng.class_rules_summary()}

    @app.get("/api/class_rule")
    def class_rule(cls: str = ""):
        """The FULL saved refine chain (ops + kw) for a class, so Refine can reload it into the live chain."""
        return {"cls": cls, "ops": eng.class_rule_for(cls)}

    @app.get("/api/recommend_interesting")
    def recommend_interesting(n: int = 60, metric: str = "entropy", offset: int = 0, limit: int = 60):
        """Active-learning acquisition: unassigned instances most informative to label next (classifier most
        uncertain; falls back to lowest-detection-score when nothing is trained)."""
        recs = eng.recommend_interesting(int(n), metric=metric)
        page = recs[offset:offset + limit]
        items = [{"iuid": u, "cls": (eng.state.class_name(c) if c is not None else "?"),
                  "score": round(float(s), 3),
                  "image_id": str(int(eng.state.meta[u].image_id))} for u, c, s in page]
        return {"total": len(recs), "trained": getattr(eng, "_clf", None) is not None, "items": items}

    # ---- training-loop orchestration ----
    @app.post("/api/train/launch")
    def train_launch(body: dict = Body(default={})):
        return eng.launch_training(mode=body.get("mode", "finetune"), epochs=body.get("epochs") or None,
                                   config_name=(body.get("config_name") or None),
                                   image_root=(body.get("image_root") or None),
                                   json_val=(body.get("json_val") or None), json_test=(body.get("json_test") or None),
                                   partial=bool(body.get("partial", True)),
                                   class_agnostic=bool(body.get("class_agnostic", False)),
                                   extra_train_json=(body.get("extra_train_json") or None),
                                   extra_image_root=(body.get("extra_image_root") or None))

    @app.get("/api/train/status")
    def train_status():
        return eng.training_status()

    @app.post("/api/train/stop")
    def train_stop(body: dict = Body(default={})):
        return {"ok": eng.stop_training()}

    @app.post("/api/train/adopt")
    def train_adopt(body: dict = Body(default={})):
        return eng.adopt_checkpoint(body.get("ckpt") or "", force=bool(body.get("force", False)))

    @app.post("/api/train/overfit_check")
    def train_overfit_check(body: dict = Body(default={})):
        """Gate 2: train on a few human-verified instances + eval on the SAME images (train==val==test). High
        segm/AP => the pipeline can learn; low => the loss/LR/label/inference path is broken, not the data."""
        return eng.launch_overfit_check(n=int(body.get("n", 12)), epochs=int(body.get("epochs", 60)))

    @app.get("/api/classes")
    def classes():
        return {"classes": eng.classes_summary()}

    @app.get("/api/class_samples")
    def class_samples(class_id: str = "", limit: int = 24):
        """Representative iuids for a class (Classes-tab sample preview); render each via /api/crop."""
        return {"iuids": eng.class_samples(class_id, int(limit))}

    @app.post("/api/merge_classes")
    def merge_classes(body: dict = Body(...)):
        res = eng.merge_classes(body.get("sources") or [], body.get("into") or "")
        return {**res, "stats": eng.stats(), "classes": eng.state.class_names()}

    # ---- nested taxonomy (superclass -> concept -> part leaves) ----
    @app.get("/api/taxonomy")
    def taxonomy():
        return eng.taxonomy_tree()

    @app.post("/api/taxonomy/seed")
    def taxonomy_seed(body: dict = Body(default={})):
        """Load the nested taxonomy seed (or a given path) into state. `prune` (opt-in) also drops in-state
        leaves no longer in the JSON that carry zero assignments (retires restructured/removed leaves)."""
        rep = eng.seed_taxonomy(body.get("path") or None, replace=bool(body.get("replace", False)),
                                prune=bool(body.get("prune", False)))
        return {"ok": True, **rep}

    @app.post("/api/taxonomy/temp")
    def taxonomy_temp(body: dict = Body(...)):
        """Flag class_ids temp/scratch (excluded from export) or un-flag (temp=false)."""
        return eng.set_class_temp(body.get("class_ids") or [], bool(body.get("temp", True)))

    @app.post("/api/taxonomy/assign_leaf")
    def taxonomy_assign_leaf(body: dict = Body(...)):
        """Place a leaf class under a concept (promote a temp/scratch class into the taxonomy)."""
        return eng.assign_leaf(body["class_id"], body.get("concept"))

    @app.get("/api/taxonomy/concepts")
    def taxonomy_concepts():
        """Flat concept list (for the 'promote to concept' picker), grouped by superclass."""
        return {"concepts": [{"id": c.concept_id, "name": c.name, "superclass": c.superclass}
                             for c in eng.state.concepts.values()]}

    @app.get("/api/taxonomy/release_qc")
    def taxonomy_release_qc():
        """Per-image part-rule completeness gate — images that fail are held back from the release."""
        return eng.release_qc()

    # ---- within-class substructure (contrastive + FINCH) ----
    @app.post("/api/subcluster")
    def subcluster(body: dict = Body(...)):
        feats = body.get("features") or ["decoder"]
        return eng.subcluster(body.get("target") or "", spec={m: 1.0 for m in feats},
                              dim=int(body.get("dim", 64)), epochs=int(body.get("epochs", 150)),
                              temperature=float(body.get("temperature", 0.2)),
                              device=resolve_device(body.get("device") or "cpu"))

    @app.post("/api/subcluster_level")
    def subcluster_level(body: dict = Body(...)):
        eng.subcluster_set_level(int(body["level"]))
        return {"ok": True}

    @app.get("/api/class_subclusters")
    def class_subclusters(cid: str):
        """One class's sub-clusters (per-class FINCH in the Map's feature space) for the rail's expandable
        class row. Each row's pid ('csub:<cid>:<k>') is a normal scope: /api/instances, assign, reject…"""
        return {"cid": cid, "rows": eng.class_subcluster_rows(cid), "methods": eng.class_method_counts(cid),
                "methods_active": (sorted(eng._method_filter) if eng._method_filter is not None else None)}

    @app.get("/api/subclusters")
    def subclusters():
        sc = eng._subcluster
        if not sc:
            return {"active": False, "rows": []}
        return {"active": True, "target": sc["target"], "level": sc["level"],
                "levels": [{"i": i, "n": int(c)} for i, c in enumerate(sc["counts"])],
                "rows": eng.subcluster_view()}

    @app.get("/api/subcluster_instances")
    def subcluster_instances(subpid: str, offset: int = 0, limit: int = 60):
        iu = eng.subcluster_iuids(subpid)
        return {"total": len(iu), "items": _items(iu[offset:offset + limit])}

    @app.post("/api/sam_prompt_preview")
    def sam_prompt_preview(body: dict = Body(...)):
        """Show WHERE SAM's positive/negative prompt points (and box) are sampled, for the given iuid
        and op chain — pure geometry, so it works even before a checkpoint is downloaded."""
        img, npos, nneg = eng.sam_prompt_preview(body["iuid"], body.get("ops", []),
                                                 n_pos=int(body.get("n_pos", 10)),
                                                 n_neg=int(body.get("n_neg", 12)),
                                                 margin=int(body.get("margin", 24)))
        return {"img": _png_data_uri(img), "n_pos": npos, "n_neg": nneg}

    @app.get("/api/find_instances")
    def find_instances(query: str = "", limit: int = 60):
        """Search instances for the Refine picker — match iuid prefix, source filename, class name, or
        image id. Empty query returns the first `limit` instances so the picker is never blank."""
        q = (query or "").strip().lower()
        out = []
        # a number naming an image means that image: it must not also pull in every iuid that happens
        # to start with the same digits
        img = int(q) if q.isdigit() and any(int(m.image_id) == int(q) for m in eng.state.meta.values()) else None
        for u, m in eng.state.meta.items():
            if m.merged_into is not None:
                continue
            if img is not None:
                if int(m.image_id) != img:
                    continue
            elif q:
                cls = (eng.state.class_name(m.assigned_class) or "").lower() if m.assigned_class else ""
                if not (u.lower().startswith(q) or q in eng._src_name(u).lower()
                        or q in cls or q == str(int(m.image_id))):
                    continue
            out.append(u)
            if len(out) >= limit:
                break
        return {"total": len(out), "items": _items(out)}

    @app.get("/api/sam_status")
    def sam_status(family: str = ""):
        from . import refine as _rf
        ckpt, mtype = _rf.find_sam_checkpoint(family=family or None)
        d = _rf._sam_dir()
        avail = sorted({_rf.detect_sam_family(c) for c in [*d.glob("*.pth"), *d.glob("*.pt")]})
        pkg = _rf.samhq_available() if family == "samhq" else _rf.sam_available()   # the family's package
        return {"installed": pkg, "samhq_installed": _rf.samhq_available(), "ckpt": ckpt, "model_type": mtype,
                "family": (_rf.detect_sam_family(ckpt) if ckpt else None), "families": avail}

    @app.post("/api/sam_setup")
    def sam_setup(body: dict = Body(default={})):
        """Download a SAM checkpoint into the cache dir so `sam` refine works. family='samhq' fetches the
        SAM-HQ weights (HF mirror) instead of vanilla SAM. Reports a clear instruction if the package
        isn't installed."""
        from . import refine as _rf
        fam, mt = body.get("family", "sam"), body.get("model_type", "vit_b")
        try:
            path = _rf.ensure_samhq_checkpoint(mt) if fam == "samhq" else _rf.ensure_sam_checkpoint(mt)
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        return {"ok": True, "ckpt": path, "family": fam,
                "installed": _rf.samhq_available() if fam == "samhq" else _rf.sam_available()}

    @app.post("/api/split")
    def split(body: dict = Body(...)):
        n = eng.split_instances(body.get("iuids") or [])
        return {"ok": True, "n": n, "stats": eng.stats()}

    @app.get("/api/rejected")
    def rejected(offset: int = 0, limit: int = 60):
        iu = eng.background_iuids()
        return {"total": len(iu), "items": _items(iu[offset:offset + limit])}

    @app.post("/api/unreject")
    def unreject(body: dict = Body(...)):
        if body.get("iuids"):
            eng.unreject(body["iuids"])
        return {"ok": True, "stats": eng.stats()}

    def _thr(body):                                  # optional per-run detection knobs (None = config default)
        st = body.get("score_thresh"); nms = body.get("nms_iou")
        return (float(st) if st not in (None, "") else None), (float(nms) if nms not in (None, "") else None)

    def _rad(body):                                  # opt-in: chain RAD-DINO feature extraction after the run
        return {"with_raddino": bool(body.get("with_raddino", False)),
                "raddino_pool": str(body.get("raddino_pool", "mask"))}

    @app.post("/api/sample")
    def sample(body: dict = Body(default={})):
        st, nms = _thr(body)
        info = eng.sample_more(int(body.get("n", 10)), smart=bool(body.get("smart", False)),
                               score_thresh=st, nms_iou=nms, **_rad(body))
        return {"ok": True, "stats": eng.stats(),
                "info": {k: v for k, v in info.items() if isinstance(v, (int, float, str))},
                "features": eng.available_features()}

    @app.post("/api/infer_dir")
    def infer_dir(body: dict = Body(...)):
        d = (body.get("dir") or "").strip()
        if not d or not Path(d).exists():
            raise HTTPException(400, f"folder not found: {d}")
        st, nms = _thr(body)
        info = eng.infer_dir(d, limit=int(body.get("limit", 50)), mode=_ingest_mode(body, "new"),
                             score_thresh=st, nms_iou=nms, **_rad(body))
        return {"ok": "error" not in info, **info, "features": eng.available_features()}

    @app.post("/api/preview_infer")
    def preview_infer(body: dict = Body(default={})):
        """Non-destructive preview: render the current model's predictions on a random sample of N
        processed images at the given score/nms thresholds (does NOT modify the collection)."""
        st, nms = _thr(body)
        res = eng.preview_processed(int(body.get("n", 6)), score_thresh=st, nms_iou=nms)
        return {"n_inst": res["n_inst"], "n_before": res.get("n_before", 0), "sampled": res.get("sampled", 0),
                "items": [{"before": _png_data_uri(it["before"]), "after": _png_data_uri(it["after"]),
                           "caption": it["caption"]} for it in res["items"]]}

    @app.post("/api/reinfer")
    def reinfer(body: dict = Body(default={})):
        """Re-run the (adopted) model on ALREADY-processed images at the given score/nms thresholds.
        mode: append (add alongside old) | replace (hide old un-curated first, keep curation)."""
        st, nms = _thr(body)
        info = eng.reinfer_processed(mode=_ingest_mode(body, "replace"),
                                     limit=(int(body["limit"]) if body.get("limit") else None),
                                     score_thresh=st, nms_iou=nms, **_rad(body))
        return {"ok": "error" not in info, **info, "features": eng.available_features()}

    @app.post("/api/infer_upload")
    def infer_upload(body: dict = Body(...)):
        """Run inference on browser-uploaded images (base64 data-URIs); they're saved under
        <project>/uploads/ so the crops remain readable afterwards."""
        import hashlib
        import cv2
        import numpy as np
        updir = Path(eng.store.dir) / "uploads"
        updir.mkdir(parents=True, exist_ok=True)
        paths = []
        for d in (body.get("images") or []):
            raw = base64.b64decode((d or "").split(",")[-1])
            arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if arr is None:
                continue
            p = updir / f"{hashlib.blake2b(raw, digest_size=8).hexdigest()}.png"
            cv2.imwrite(str(p), arr)
            paths.append(str(p))
        if not paths:
            raise HTTPException(400, "no decodable images")
        info = eng.ingest_paths(paths, **_rad(body))
        return {"ok": True, **info, "features": eng.available_features()}

    return app


# the environment can set the defaults, so a container or service needs no flags
DEFAULT_ROOT = os.environ.get("CHEVRON_ROOT") or "~/.chevron/projects"


def main():
    if sys.argv[1:2] == ["models"]:                  # `chevron models [--download ...]`: check / prefetch weights
        from .models import main as models_main
        sys.exit(models_main(sys.argv[2:]))
    if sys.argv[1:2] in (["export"], ["import"]):    # project bundles: one zip, project + images
        from .bundle import main as bundle_main
        sys.exit(bundle_main(sys.argv[1:]))
    if sys.argv[1:2] == ["user"]:                    # accounts of a hosted install
        from .usercli import main as user_main
        sys.exit(user_main(sys.argv[2:]))
    ap = argparse.ArgumentParser(description="Chevron — local dataset curation from segmentation proposals",
                                 epilog="chevron models   list the models this machine can run; --download fetches them\n"
                                        "chevron export <project> [out.zip]   zip a project with its images\n"
                                        "chevron import <bundle.zip>          import one as a new project\n"
                                        "chevron user add NAME --admin        an account for hosted mode (--data-root)",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--root", help=f"projects directory; serves the launcher (default {DEFAULT_ROOT})")
    g.add_argument("--project", help="open ONE project directory directly, skipping the launcher")
    ap.add_argument("--host", default=os.environ.get("CHEVRON_HOST") or "127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("CHEVRON_PORT") or 7870))
    h = ap.add_argument_group("hosted mode", "sign-in, several users at once, paths confined to the data folder")
    h.add_argument("--data-root", default=os.environ.get("CHEVRON_DATA_ROOT") or None,
                   help="the folder images and COCO files may come from; turns hosted mode on ($CHEVRON_DATA_ROOT)")
    h.add_argument("--max-open", type=int, default=3, help="projects kept in memory at once (default 3)")
    h.add_argument("--idle-minutes", type=float, default=30, help="close a project nobody used for this long")
    h.add_argument("--forwarded-allow-ips", default=os.environ.get("FORWARDED_ALLOW_IPS") or "127.0.0.1",
                   help="proxies whose X-Forwarded-* headers are believed (default 127.0.0.1; '*' in a container)")
    args = ap.parse_args()

    import uvicorn
    url = f"http://{args.host}:{args.port}"
    if args.project:
        if args.data_root:
            ap.error("--data-root needs the launcher (--root), not --project")
        print(f"Chevron → {url}  project={args.project}")
        app = create_app(args.project)
    else:
        root = str(Path(args.root or DEFAULT_ROOT).expanduser())
        if args.data_root:
            from .auth import UserStore
            data = Path(args.data_root).expanduser()
            if not data.is_dir():
                ap.error(f"--data-root {data} is not a directory")
            if not UserStore(root).has_admin():
                ap.error(f"hosted mode needs an admin first: chevron user add NAME --admin --root {root}")
            print(f"Chevron (hosted) → {url}  projects={root}  data={data}")
            app = create_app(root=root, data_root=str(data), max_open=args.max_open,
                             idle_minutes=args.idle_minutes)
        else:
            print(f"Chevron → {url}  projects={root}")
            app = create_app(root=root)
    # behind a proxy/tunnel: trust X-Forwarded-* only from where the proxy runs (by default this machine)
    uvicorn.run(app, host=args.host, port=args.port, proxy_headers=True, forwarded_allow_ips=args.forwarded_allow_ips)


if __name__ == "__main__":
    main()
