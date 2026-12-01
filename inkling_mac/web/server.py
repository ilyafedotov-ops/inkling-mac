"""Loopback-only threaded HTTP + SSE Web Control Center server for inkling-mac."""

from __future__ import annotations

import json
import mimetypes
import os
import subprocess
import threading
import time
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from .. import __version__
from ..catalog import MODEL_RECIPES
from ..config import LOG_FILE, list_all_profiles, load_config, save_config, scan_local_packs
from ..downloader import (
    DownloadCancelled,
    download_custom_repo,
    download_hf_files,
    download_recipe,
    inspect_hf_repo,
    install_mtplx_engine,
    install_pi_agent,
    merge_pi_lora_into_pack,
)
from ..macos_app import install_macos_app
from ..runner import (
    get_status,
    run_api_speed_test,
    run_pi_smoke_test,
    start_server,
    stop_server,
    sync_pi_config,
    tail_logs,
)
from ..system import detect_engines, get_hardware_info, invalidate_engine_cache, list_storage_volumes

STATIC_DIR = Path(__file__).resolve().parent / "static"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class JobManager:
    """Thread-safe background task tracker for downloads, LoRA merges, installs, and tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancels: dict[str, threading.Event] = {}

    def create(self, kind: str, title: str, fn: Callable[[dict[str, Any], threading.Event], Any]) -> dict[str, Any]:
        jid = uuid.uuid4().hex[:10]
        cancel_ev = threading.Event()
        job = {
            "id": jid,
            "kind": kind,
            "title": title,
            "status": "running",
            "created_at": time.time(),
            "finished_at": None,
            "progress": {"phase": "starting", "percent": 0.0},
            "logs": [],
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[jid] = job
            self._cancels[jid] = cancel_ev
            # Keep last 25 jobs in memory
            if len(self._jobs) > 25:
                oldest = sorted(self._jobs.values(), key=lambda x: x["created_at"])[:-25]
                for old in oldest:
                    if old["status"] != "running":
                        self._jobs.pop(old["id"], None)
                        self._cancels.pop(old["id"], None)

        def _worker() -> None:
            try:
                res = fn(job, cancel_ev)
                with self._lock:
                    job["result"] = res
                    job["status"] = "completed"
                    job["progress"]["percent"] = 100.0
                    job["progress"]["phase"] = "completed"
                    job["finished_at"] = time.time()
            except DownloadCancelled as exc:
                with self._lock:
                    job["status"] = "cancelled"
                    job["error"] = str(exc)
                    job["finished_at"] = time.time()
            except Exception as exc:
                with self._lock:
                    job["status"] = "failed"
                    job["error"] = str(exc)
                    job["logs"].append(f"ERROR: {exc}")
                    job["finished_at"] = time.time()

        threading.Thread(target=_worker, daemon=True, name=f"inkling-job-{jid}").start()
        return self.get(jid)  # type: ignore[return-value]

    def append_log(self, jid: str, line: str) -> None:
        with self._lock:
            job = self._jobs.get(jid)
            if job is not None:
                job["logs"].append(line)
                if len(job["logs"]) > 250:
                    job["logs"] = job["logs"][-250:]

    def update_progress(self, jid: str, progress: dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(jid)
            if job is not None:
                job["progress"] = progress

    def cancel(self, jid: str) -> bool:
        with self._lock:
            ev = self._cancels.get(jid)
            if ev is not None:
                ev.set()
                return True
        return False

    def get(self, jid: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(jid)
            return json.loads(json.dumps(j)) if j is not None else None

    def list_all(self) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda x: x["created_at"], reverse=True)
            return json.loads(json.dumps(items))


JOBS = JobManager()


def _load_benchmarks_payload() -> dict[str, Any]:
    data_dir = REPO_ROOT / "benchmarks" / "data"
    out: dict[str, Any] = {"available": data_dir.is_dir()}
    for key, fname in [
        ("combined", "combined-20261201.json"),
        ("more_itertools", "more-itertools-mtplx-fp16.json"),
    ]:
        p = data_dir / fname
        if p.is_file():
            try:
                out[key] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                out[key] = None
    out["headline"] = [
        {
            "label": "MTPLX 2.13.3 · FP16 Pi-Adapted OQ",
            "more_itertools_s": 122.8,
            "decode_tps": 44.0,
            "prefill_tps": 446,
            "cached_ttft_s": 0.579,
            "ram_gb": 22.0,
            "lora_corr": 0.9904,
            "recommended": True,
        },
        {
            "label": "oMLX 0.8.4 · BF16 Pi-Adapted OQ",
            "more_itertools_s": None,
            "decode_tps": 45.3,
            "prefill_tps": 515,
            "cached_ttft_s": 0.724,
            "ram_gb": 20.7,
            "lora_corr": 0.7483,
            "recommended": False,
        },
        {
            "label": "MTPLX 2.13.1 · Stock Bare-Speed",
            "more_itertools_s": 359.7,
            "decode_tps": 52.6,
            "prefill_tps": 382,
            "cached_ttft_s": 0.500,
            "ram_gb": 18.5,
            "lora_corr": None,
            "recommended": False,
        },
        {
            "label": "llama.cpp 2.84 · Q8_0 + DSpark",
            "more_itertools_s": 585.8,
            "decode_tps": 21.4,
            "prefill_tps": 118,
            "cached_ttft_s": 1.518,
            "ram_gb": 29.0,
            "lora_corr": 1.0,
            "recommended": False,
        },
    ]
    return out


class ControlCenterHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Keep stdout clean unless INKLING_GUI_DEBUG=1
        if os.environ.get("INKLING_GUI_DEBUG") == "1":
            super().log_message(format, *args)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self._send_json({"error": "Not found"}, status=404)
            return
        data = path.read_bytes()
        ctype, _ = mimetypes.guess_type(str(path))
        self.send_response(200)
        self.send_header("Content-Type", (ctype or "application/octet-stream") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _check_origin(self) -> bool:
        """Prevent cross-origin requests from external websites from hitting local POST endpoints."""
        origin = self.headers.get("Origin")
        if not origin:
            return True
        parsed = urllib.parse.urlparse(origin)
        return parsed.hostname in ("127.0.0.1", "localhost", "::1")

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > 2 * 1024 * 1024:
            raise ValueError("Request body too large")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            return self._send_file(STATIC_DIR / "index.html")
        if path.startswith("/static/"):
            rel = path[len("/static/"):]
            target = (STATIC_DIR / rel).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())):
                return self._send_json({"error": "Forbidden"}, status=403)
            return self._send_file(target)

        try:
            if path == "/api/health":
                return self._send_json({"ok": True, "version": __version__})

            if path == "/api/overview":
                cfg = load_config()
                return self._send_json(
                    {
                        "version": __version__,
                        "status": get_status(cfg),
                        "hardware": get_hardware_info(),
                        "volumes": list_storage_volumes(),
                        "engines": detect_engines(cfg),
                        "profiles": list_all_profiles(cfg),
                        "catalog": [r.to_dict() for r in MODEL_RECIPES],
                        "local_packs": scan_local_packs(cfg),
                        "config": cfg,
                        "jobs": JOBS.list_all(),
                    }
                )

            if path == "/api/status":
                cfg = load_config()
                return self._send_json(
                    {
                        "status": get_status(cfg),
                        "jobs": JOBS.list_all(),
                    }
                )

            if path == "/api/logs":
                n = int((qs.get("lines") or ["120"])[0])
                return self._send_json({"log_file": str(LOG_FILE), "content": tail_logs(max(10, min(n, 2000)))})

            if path == "/api/logs/stream":
                return self._stream_logs()

            if path == "/api/jobs":
                return self._send_json({"jobs": JOBS.list_all()})

            if path.startswith("/api/jobs/"):
                jid = path.split("/")[3]
                job = JOBS.get(jid)
                if not job:
                    return self._send_json({"error": "Job not found"}, status=404)
                return self._send_json(job)

            if path == "/api/benchmarks":
                return self._send_json(_load_benchmarks_payload())

            return self._send_json({"error": f"Unknown route {path}"}, status=404)
        except Exception as exc:
            return self._send_json({"error": str(exc)}, status=500)

    def _stream_logs(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        last_size = 0
        try:
            initial = tail_logs(100)
            if initial:
                payload = json.dumps({"lines": initial.splitlines(), "reset": True})
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
            if LOG_FILE.is_file():
                last_size = LOG_FILE.stat().st_size

            while True:
                time.sleep(0.7)
                if not LOG_FILE.is_file():
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                sz = LOG_FILE.stat().st_size
                if sz < last_size:
                    last_size = 0
                if sz > last_size:
                    with open(LOG_FILE, "rb") as fh:
                        fh.seek(last_size)
                        chunk = fh.read(sz - last_size).decode("utf-8", errors="replace")
                    last_size = sz
                    lines = chunk.splitlines()
                    if lines:
                        payload = json.dumps({"lines": lines, "reset": False})
                        self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                        self.wfile.flush()
                else:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_POST(self) -> None:
        if not self._check_origin():
            return self._send_json({"error": "Cross-origin requests are blocked"}, status=403)

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json()

            if path in ("/api/server/start", "/api/server/switch", "/api/server/restart"):
                cfg = load_config()
                profile = body.get("profile") or cfg["server"].get("default_profile", "mtplx")

                def _run_srv(job: dict[str, Any], _cancel: threading.Event) -> Any:
                    jid = job["id"]
                    if path in ("/api/server/switch", "/api/server/restart"):
                        JOBS.append_log(jid, "Stopping current inference server...")
                        stop_server(cfg)
                    JOBS.append_log(jid, f"Starting profile '{profile}' on {cfg['server']['host']}:{cfg['server']['port']}...")
                    res = start_server(profile, wait_ready=True, cfg=cfg)
                    JOBS.append_log(jid, f"Server ready (PID {res['pid']}, models={res.get('models')})")
                    return res

                action_label = path.rsplit("/", 1)[-1].title()
                job = JOBS.create("server", f"{action_label} server ({profile})", _run_srv)
                return self._send_json({"job": job}, status=202)

            if path == "/api/server/stop":
                return self._send_json(stop_server())

            if path == "/api/pi/sync":
                cfg = load_config()
                profile = body.get("profile") or get_status(cfg).get("profile") or cfg["server"].get("default_profile", "mtplx")
                return self._send_json(sync_pi_config(profile, cfg))

            if path == "/api/pi/config":
                cfg = load_config()
                pi_sec = cfg.setdefault("pi", {})
                if "default_thinking_level" in body and body["default_thinking_level"] in ("high", "medium", "low", "off"):
                    pi_sec["default_thinking_level"] = body["default_thinking_level"]
                if "temperature" in body:
                    temp = float(body["temperature"])
                    if not (0.0 <= temp <= 2.0):
                        return self._send_json({"error": "Temperature must be between 0.0 and 2.0"}, status=400)
                    pi_sec["temperature"] = round(temp, 3)
                if "reserve_tokens" in body:
                    rtok = int(body["reserve_tokens"])
                    if rtok < 1024 or rtok > 131072:
                        return self._send_json({"error": "reserve_tokens must be between 1024 and 131072"}, status=400)
                    pi_sec["reserve_tokens"] = rtok
                if "auto_sync" in body:
                    pi_sec["auto_sync"] = bool(body["auto_sync"])
                save_config(cfg)
                profile = body.get("profile") or get_status(cfg).get("profile") or cfg["server"].get("default_profile", "mtplx")
                synced = sync_pi_config(profile, cfg)
                return self._send_json({"saved": True, "synced": synced, "pi": cfg["pi"]})

            if path == "/api/hf/inspect":
                repo_id = body.get("repo_id", "")
                token = body.get("token")
                return self._send_json(inspect_hf_repo(repo_id, token=token))

            if path == "/api/jobs/download-recipe":
                recipe_id = str(body.get("recipe_id", ""))
                storage_dir = Path(body["storage_dir"]).expanduser() if body.get("storage_dir") else None
                token = body.get("token")

                def _run_dl(job: dict[str, Any], cancel_ev: threading.Event) -> Any:
                    jid = job["id"]
                    return download_recipe(
                        recipe_id=recipe_id,
                        storage_dir=storage_dir,
                        token=token,
                        progress_cb=lambda p: JOBS.update_progress(jid, p),
                        log_cb=lambda ln: JOBS.append_log(jid, ln),
                        cancel_event=cancel_ev,
                    )

                job = JOBS.create("download", f"Hugging Face download: {recipe_id}", _run_dl)
                return self._send_json({"job": job}, status=202)

            if path == "/api/jobs/download-custom":
                repo_id = str(body.get("repo_id", ""))
                cfg = load_config()
                dest_parent = Path(body.get("storage_dir") or cfg["storage"]["mtplx_dir"]).expanduser()
                pattern = body.get("pattern") or None
                register_profile = bool(body.get("register_profile", True))
                token = body.get("token")

                def _run_custom(job: dict[str, Any], cancel_ev: threading.Event) -> Any:
                    jid = job["id"]
                    return download_custom_repo(
                        repo_id=repo_id,
                        dest_parent=dest_parent,
                        pattern=pattern,
                        register_profile=register_profile,
                        token=token,
                        progress_cb=lambda p: JOBS.update_progress(jid, p),
                        log_cb=lambda ln: JOBS.append_log(jid, ln),
                        cancel_event=cancel_ev,
                    )

                job = JOBS.create("download", f"Hugging Face download: {repo_id}", _run_custom)
                return self._send_json({"job": job}, status=202)

            if path == "/api/jobs/merge-lora":
                pack_path = Path(str(body.get("pack_path", ""))).expanduser()
                if not pack_path.is_dir():
                    return self._send_json({"error": f"Pack directory not found: {pack_path}"}, status=400)
                precision = str(body.get("precision", "fp16"))
                token = body.get("token")

                def _run_merge(job: dict[str, Any], cancel_ev: threading.Event) -> Any:
                    jid = job["id"]
                    lora_dir = pack_path.parent / ".lora-cache" / "harness-hub--Inkling-2-Mini-pi-adapted"
                    JOBS.append_log(jid, "Ensuring harness-hub/Inkling-2-Mini-pi-adapted LoRA is downloaded...")
                    download_hf_files(
                        repo_id="harness-hub/Inkling-2-Mini-pi-adapted",
                        dest_dir=lora_dir,
                        include_files=("adapter_config.json", "adapter_model.safetensors"),
                        token=token,
                        progress_cb=lambda p: JOBS.update_progress(jid, p),
                        cancel_event=cancel_ev,
                    )
                    out_name = f"Inkling-2-Mini-pi-adapted-{precision.upper()}-MTPLX-Optimized-Quality"
                    out_pack = pack_path.parent / out_name
                    if out_pack.exists():
                        out_pack = pack_path.parent / f"{pack_path.name}-pi-merged-{precision}"
                    JOBS.update_progress(jid, {"phase": "merging", "percent": 60.0, "current_file": out_pack.name})
                    stats = merge_pi_lora_into_pack(
                        pack_dir=pack_path,
                        lora_dir=lora_dir,
                        precision=precision,
                        out_pack=out_pack,
                        log_cb=lambda ln: JOBS.append_log(jid, ln),
                    )
                    cfg = load_config()
                    if precision == "fp16":
                        cfg.setdefault("profiles", {}).setdefault("mtplx", {})["model_path"] = str(out_pack)
                    else:
                        cfg.setdefault("profiles", {}).setdefault("mtplx-bf16", {})["model_path"] = str(out_pack)
                    save_config(cfg)
                    return {"out_pack": str(out_pack), "stats": stats}

                job = JOBS.create("merge", f"Merge Pi LoRA ({precision.upper()}) into {pack_path.name}", _run_merge)
                return self._send_json({"job": job}, status=202)

            if path == "/api/jobs/install-engine":
                eng = str(body.get("engine", ""))

                def _run_inst(job: dict[str, Any], _cancel: threading.Event) -> Any:
                    jid = job["id"]
                    if eng == "mtplx":
                        res = install_mtplx_engine(log_cb=lambda ln: JOBS.append_log(jid, ln))
                        invalidate_engine_cache()
                        return res
                    if eng == "pi":
                        res = install_pi_agent(auto_install_node=True, log_cb=lambda ln: JOBS.append_log(jid, ln))
                        invalidate_engine_cache()
                        cfg = load_config()
                        prof = get_status(cfg).get("profile") or cfg["server"].get("default_profile", "mtplx")
                        synced = sync_pi_config(prof, cfg)
                        JOBS.append_log(jid, f"Synced Pi config: {synced['provider']}/{synced['model_id']} -> {synced['base_url']}")
                        return {**res, "synced": synced}
                    if eng == "app":
                        return install_macos_app()
                    raise ValueError(f"Unknown engine '{eng}'")

                job = JOBS.create("install", f"Install {eng}", _run_inst)
                return self._send_json({"job": job}, status=202)

            if path == "/api/jobs/test-api":
                prompt = str(body.get("prompt") or "Write a 3-line Python function fibonacci(n) and nothing else.")
                max_tokens = int(body.get("max_tokens") or 192)

                def _run_test(job: dict[str, Any], _cancel: threading.Event) -> Any:
                    JOBS.append_log(job["id"], "Streaming live API completion against :8089...")
                    res = run_api_speed_test(prompt=prompt, max_tokens=max_tokens)
                    JOBS.append_log(
                        job["id"],
                        f"Done: {res['decode_tok_s']} tok/s, TTFT {res['ttft_s']}s, tokens={res['completion_tokens']}",
                    )
                    return res

                job = JOBS.create("test", "Live API & MTP Speed Test", _run_test)
                return self._send_json({"job": job}, status=202)

            if path == "/api/jobs/test-pi":
                def _run_pi_t(job: dict[str, Any], _cancel: threading.Event) -> Any:
                    JOBS.append_log(job["id"], "Running isolated Pi edit-and-verify smoke test...")
                    res = run_pi_smoke_test()
                    JOBS.append_log(
                        job["id"],
                        f"Pi smoke test {'PASSED' if res['passed'] else 'FAILED'} in {res['wall_s']}s (tools={res['tools']})",
                    )
                    return res

                job = JOBS.create("test", "End-to-End Pi Coding Smoke Test", _run_pi_t)
                return self._send_json({"job": job}, status=202)

            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                jid = path.split("/")[3]
                ok = JOBS.cancel(jid)
                return self._send_json({"cancelled": ok})

            if path == "/api/chat/quick":
                prompt = str(body.get("prompt") or "").strip()
                if not prompt:
                    return self._send_json({"error": "Prompt is required"}, status=400)
                max_tokens = min(int(body.get("max_tokens") or 512), 4096)
                return self._send_json(run_api_speed_test(prompt=prompt, max_tokens=max_tokens))

            if path == "/api/config":
                cfg = load_config()
                if isinstance(body.get("server"), dict):
                    srv = body["server"]
                    for k in (
                        "port",
                        "default_profile",
                        "mtp_depth",
                        "agent_rewrites",
                        "reasoning_effort",
                        "context_window",
                        "max_tokens",
                        "ssd_session_cache",
                        "ssd_session_cache_dir",
                        "ssd_session_cache_max_size",
                    ):
                        if k in srv:
                            cfg["server"][k] = srv[k]
                if isinstance(body.get("storage"), dict):
                    for k in ("root", "mtplx_dir", "gguf_dir", "omlx_dir"):
                        if k in body["storage"]:
                            cfg["storage"][k] = str(body["storage"][k])
                if isinstance(body.get("pi"), dict):
                    for k in ("auto_sync", "default_thinking_level", "reserve_tokens", "temperature"):
                        if k in body["pi"]:
                            cfg["pi"][k] = body["pi"][k]
                save_config(cfg)
                return self._send_json({"saved": True, "config": cfg})

            if path == "/api/system/open":
                target = body.get("target")
                cfg = load_config()
                if target == "chat":
                    url = f"http://{cfg['server']['host']}:{cfg['server']['port']}/"
                    subprocess.Popen(["open", url])
                    return self._send_json({"opened": url})
                if target == "finder":
                    p = Path(str(body.get("path") or cfg["storage"]["root"])).expanduser()
                    if p.exists():
                        subprocess.Popen(["open", str(p)])
                        return self._send_json({"opened": str(p)})
                    return self._send_json({"error": f"Path not found: {p}"}, status=404)
                if target == "terminal-pi":
                    engines = detect_engines(cfg)
                    pi_bin = engines["pi"]["path"] or "pi"
                    script = f'tell application "Terminal" to do script "{pi_bin}"\ntell application "Terminal" to activate'
                    subprocess.Popen(["osascript", "-e", script])
                    return self._send_json({"launched": "Terminal -> pi"})
                return self._send_json({"error": f"Unknown open target: {target}"}, status=400)

            return self._send_json({"error": f"Unknown route {path}"}, status=404)
        except Exception as exc:
            return self._send_json({"error": str(exc)}, status=400)


def serve_gui(host: str = "127.0.0.1", port: int = 8090, open_browser: bool = True) -> int:
    server = ThreadingHTTPServer((host, port), ControlCenterHandler)
    url = f"http://{host}:{port}/"
    print(f"Inkling Mac Control Center running at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nControl Center stopped.")
    finally:
        server.server_close()
    return 0
