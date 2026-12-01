"""Server lifecycle management, Pi config sync, live API/MTP benchmarks, and Pi smoke testing."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .catalog import PROFILES_BY_ID
from .config import LOG_FILE, STATE_DIR, list_all_profiles, load_config, resolve_profile_paths
from .system import detect_engines, get_competing_servers, get_process_metrics, listener_pid_on_port

PID_FILE = STATE_DIR / "server.pid"
PROFILE_FILE = STATE_DIR / "profile"


def _base_url(cfg: dict[str, Any] | None = None) -> str:
    cfg = cfg or load_config()
    srv = cfg["server"]
    return f"http://{srv['host']}:{srv['port']}"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def get_recorded_pid() -> int | None:
    if PID_FILE.is_file():
        raw = PID_FILE.read_text(encoding="utf-8").strip()
        if raw.isdigit() and _pid_alive(int(raw)):
            return int(raw)
    return None


def get_active_pid(cfg: dict[str, Any] | None = None) -> int | None:
    cfg = cfg or load_config()
    port = int(cfg["server"]["port"])
    lp = listener_pid_on_port(port)
    if lp:
        return lp
    return get_recorded_pid()


def get_active_profile() -> str | None:
    if PROFILE_FILE.is_file():
        v = PROFILE_FILE.read_text(encoding="utf-8").strip()
        return v or None
    return None


def fetch_served_models(cfg: dict[str, Any] | None = None, timeout: float = 2.0) -> list[str] | None:
    url = f"{_base_url(cfg)}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.load(resp)
        return [m.get("id", "?") for m in data.get("data", [])]
    except Exception:
        return None


def profile_model_id(profile_id: str) -> str:
    if profile_id in PROFILES_BY_ID:
        return PROFILES_BY_ID[profile_id].model_id
    return "inkling-pi"


def profile_display_name(profile_id: str, cfg: dict[str, Any] | None = None) -> str:
    if profile_id in PROFILES_BY_ID:
        return PROFILES_BY_ID[profile_id].display_name
    cfg = cfg or load_config()
    for cm in cfg.get("custom_models", []):
        if cm.get("id") == profile_id:
            return cm.get("name", profile_id)
    return f"Inkling 2 Mini ({profile_id})"


def sync_pi_config(profile_id: str, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Synchronize ~/.pi/agent/models.json and settings.json for the active profile."""
    cfg = cfg or load_config()
    base_url = _base_url(cfg)
    mid = profile_model_id(profile_id)
    display = profile_display_name(profile_id, cfg)
    ctx = int(cfg["server"].get("context_window", 131072))
    max_tok = int(cfg["server"].get("max_tokens", 32768))
    pi_cfg = cfg.get("pi", {})
    thinking = str(pi_cfg.get("default_thinking_level") or cfg["server"].get("reasoning_effort", "high"))
    reserve = int(pi_cfg.get("reserve_tokens", 32768))
    temperature = float(pi_cfg.get("temperature", 1.0))

    agent_dir = Path.home() / ".pi" / "agent"
    models_path = agent_dir / "models.json"
    settings_path = agent_dir / "settings.json"

    mdata = json.loads(models_path.read_text(encoding="utf-8")) if models_path.is_file() else {"providers": {}}
    mdata.setdefault("providers", {})["inkling-local"] = {
        "api": "openai-completions",
        "baseUrl": f"{base_url}/v1",
        "apiKey": "local",
        "models": [
            {
                "id": mid,
                "name": display,
                "reasoning": True,
                "contextWindow": ctx,
                "maxTokens": max_tok,
                "samplingParams": {"temperature": temperature},
                "compat": {
                    "supportsReasoningEffort": True,
                    "maxTokensField": "max_tokens",
                },
            }
        ],
    }
    agent_dir.mkdir(parents=True, exist_ok=True)
    models_path.write_text(json.dumps(mdata, indent=2) + "\n", encoding="utf-8")

    sdata = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.is_file() else {}
    sdata["defaultProvider"] = "inkling-local"
    sdata["defaultModel"] = mid
    sdata["defaultThinkingLevel"] = thinking
    sdata.setdefault("compaction", {}).setdefault("modelOverrides", {})[f"inkling-local/{mid}"] = {
        "reserveTokens": reserve
    }
    settings_path.write_text(json.dumps(sdata, indent=2) + "\n", encoding="utf-8")

    return {
        "provider": "inkling-local",
        "model_id": mid,
        "display_name": display,
        "base_url": f"{base_url}/v1",
        "thinking_level": thinking,
        "reserve_tokens": reserve,
        "temperature": temperature,
    }


def read_pi_config() -> dict[str, Any]:
    agent_dir = Path.home() / ".pi" / "agent"
    settings_path = agent_dir / "settings.json"
    models_path = agent_dir / "models.json"
    sdata = {}
    mdata = {}
    if settings_path.is_file():
        try:
            sdata = json.loads(settings_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    if models_path.is_file():
        try:
            mdata = json.loads(models_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    inkling_prov = mdata.get("providers", {}).get("inkling-local", {})
    models_list = inkling_prov.get("models") or []
    first_model = models_list[0] if models_list else {}
    cur_key = f"{sdata.get('defaultProvider', 'inkling-local')}/{sdata.get('defaultModel', 'inkling-pi')}"
    reserve = (
        sdata.get("compaction", {}).get("modelOverrides", {}).get(cur_key, {}).get("reserveTokens")
    )
    return {
        "configured": bool(inkling_prov),
        "default_provider": sdata.get("defaultProvider"),
        "default_model": sdata.get("defaultModel"),
        "thinking_level": sdata.get("defaultThinkingLevel"),
        "temperature": (first_model.get("samplingParams") or {}).get("temperature"),
        "reserve_tokens": reserve,
        "context_window": first_model.get("contextWindow"),
        "max_tokens": first_model.get("maxTokens"),
        "base_url": inkling_prov.get("baseUrl"),
        "models_path": str(models_path),
        "settings_path": str(settings_path),
    }


def build_server_command(profile_id: str, cfg: dict[str, Any] | None = None) -> list[str]:
    """Construct the tuned server command line for the chosen profile."""
    cfg = cfg or load_config()
    res = resolve_profile_paths(profile_id, cfg)
    if not res["ready"]:
        raise RuntimeError(f"Profile '{profile_id}' is not ready. Missing: {', '.join(res['missing'])}")

    engines = detect_engines(cfg)
    srv = cfg["server"]
    host = str(srv.get("host", "127.0.0.1"))
    port = str(srv.get("port", 8089))
    ctx = str(srv.get("context_window", 131072))
    max_tok = str(srv.get("max_tokens", 32768))
    effort = str(srv.get("reasoning_effort", "high"))
    depth = str(srv.get("mtp_depth", 3))
    engine = res["engine"]

    if engine == "mtplx":
        mtplx_bin = engines["mtplx"]["path"]
        assert mtplx_bin
        cmd = [
            mtplx_bin,
            "serve",
            "--model",
            res["model_path"],
            "--model-id",
            profile_model_id(profile_id),
            "--host",
            host,
            "--port",
            port,
            "--no-auth",
            "--mtp",
            "--depth",
            depth,
            "--agent-rewrites",
            "on" if srv.get("agent_rewrites", True) else "off",
            "--reasoning-effort",
            effort,
            "--context-window",
            ctx,
            "--max-tokens",
            max_tok,
        ]
        # Enable SSD session cache when configured (and parent volume exists)
        if srv.get("ssd_session_cache", True) and profile_id != "mtplx-bare":
            cache_dir = Path(srv.get("ssd_session_cache_dir", "")).expanduser()
            if cache_dir and (cache_dir.exists() or cache_dir.parent.exists()):
                cache_dir.mkdir(parents=True, exist_ok=True)
                cmd.extend(
                    [
                        "--ssd-session-cache",
                        "on",
                        "--ssd-session-cache-dir",
                        str(cache_dir),
                        "--ssd-session-cache-max-size",
                        str(srv.get("ssd_session_cache_max_size", "16G")),
                    ]
                )
        return cmd

    if engine == "omlx":
        omlx_bin = engines["omlx"]["path"]
        assert omlx_bin
        model_dir = res["model_dir"]
        cache_dir = Path(cfg["storage"]["root"]) / "oMLX" / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return [
            omlx_bin,
            "serve",
            "--model-dir",
            model_dir,
            "--host",
            host,
            "--port",
            port,
            "--memory-guard",
            "balanced",
            "--hot-cache-max-size",
            "4GB",
            "--paged-ssd-cache-dir",
            str(cache_dir),
            "--paged-ssd-cache-max-size",
            "16GB",
            "--headless",
        ]

    if engine == "llamacpp":
        llama_bin = engines["llama_server"]["path"]
        assert llama_bin
        cmd = [
            llama_bin,
            "--offline",
            "--model",
            res["model_path"],
            "-md",
            res["dspark_path"],
            "--spec-type",
            "draft-dspark",
            "--spec-draft-n-max",
            depth,
            "-ngld",
            "99",
            "--alias",
            "inkling-pi",
            "--host",
            host,
            "--port",
            port,
            "--ctx-size",
            ctx,
            "--parallel",
            "1",
            "--predict",
            max_tok,
            "--temp",
            "1",
            "--reasoning-effort",
            effort,
            "--jinja",
            "--reasoning-format",
            "deepseek",
            "--flash-attn",
            "on",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
            "--cache-ram",
            "4096",
            "--no-context-shift",
            "--batch-size",
            "512",
            "--ubatch-size",
            "512",
            "--fit-unified-limit",
            "34816",
            "--metrics",
        ]
        if res.get("lora_path"):
            cmd.extend(["--lora", res["lora_path"]])
        return cmd

    raise RuntimeError(f"Unsupported engine '{engine}'")


def stop_server(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    port = int(cfg["server"]["port"])
    pids: list[int] = []
    lp = listener_pid_on_port(port)
    rp = get_recorded_pid()
    if lp:
        pids.append(lp)
    if rp and rp != lp:
        pids.append(rp)

    if not pids:
        PID_FILE.unlink(missing_ok=True)
        return {"stopped": True, "already_stopped": True, "pids": []}

    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    for _ in range(20):
        if not any(_pid_alive(p) for p in pids):
            break
        time.sleep(0.4)

    for pid in pids:
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    PID_FILE.unlink(missing_ok=True)
    return {"stopped": True, "already_stopped": False, "pids": pids}


def start_server(
    profile_id: str | None = None,
    wait_ready: bool = True,
    timeout_s: int = 180,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    profile_id = profile_id or cfg["server"].get("default_profile", "mtplx")
    cmd = build_server_command(profile_id, cfg)

    cur_pid = get_active_pid(cfg)
    cur_prof = get_active_profile()
    served = fetch_served_models(cfg)
    if cur_pid and served is not None:
        if cur_prof == profile_id:
            if cfg.get("pi", {}).get("auto_sync", True):
                sync_pi_config(profile_id, cfg)
            return {
                "status": "running",
                "already_running": True,
                "pid": cur_pid,
                "profile": profile_id,
                "models": served,
                "base_url": _base_url(cfg),
            }
        stop_server(cfg)
    elif cur_pid:
        stop_server(cfg)

    if cfg.get("pi", {}).get("auto_sync", True):
        sync_pi_config(profile_id, cfg)

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(LOG_FILE, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    PID_FILE.write_text(f"{proc.pid}\n", encoding="utf-8")
    PROFILE_FILE.write_text(f"{profile_id}\n", encoding="utf-8")

    if not wait_ready:
        return {
            "status": "starting",
            "pid": proc.pid,
            "profile": profile_id,
            "base_url": _base_url(cfg),
        }

    t0 = time.monotonic()
    while (time.monotonic() - t0) < timeout_s:
        if proc.poll() is not None:
            PID_FILE.unlink(missing_ok=True)
            tail = tail_logs(25)
            raise RuntimeError(f"Server exited during startup (code {proc.returncode}).\n{tail}")
        models = fetch_served_models(cfg, timeout=1.5)
        if models is not None:
            return {
                "status": "running",
                "already_running": False,
                "pid": proc.pid,
                "profile": profile_id,
                "models": models,
                "startup_s": round(time.monotonic() - t0, 1),
                "base_url": _base_url(cfg),
            }
        time.sleep(1.0)

    raise TimeoutError(f"Timed out waiting for {_base_url(cfg)}/v1/models after {timeout_s}s.")


def get_status(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    pid = get_active_pid(cfg)
    profile = get_active_profile()
    served = fetch_served_models(cfg, timeout=1.5) if pid else None
    metrics = get_process_metrics(pid) if pid else {"rss_gb": 0.0, "uptime": ""}
    state = "running" if (pid and served is not None) else ("starting" if pid else "stopped")

    return {
        "state": state,
        "running": state == "running",
        "pid": pid,
        "profile": profile,
        "default_profile": cfg["server"].get("default_profile", "mtplx"),
        "base_url": _base_url(cfg),
        "openai_url": f"{_base_url(cfg)}/v1",
        "models": served or [],
        "rss_gb": metrics["rss_gb"],
        "uptime": metrics["uptime"],
        "log_file": str(LOG_FILE),
        "competing": get_competing_servers(exclude_port=int(cfg["server"]["port"])),
        "pi": read_pi_config(),
    }


def tail_logs(lines: int = 80) -> str:
    if not LOG_FILE.is_file():
        return ""
    try:
        all_lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(all_lines[-lines:])
    except OSError:
        return ""


def run_api_speed_test(
    prompt: str = "Write a 3-line Python function fibonacci(n) and nothing else.",
    max_tokens: int = 192,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a live streaming completion against the local server and measure TTFT, tok/s, and MTP accept %."""
    cfg = cfg or load_config()
    models = fetch_served_models(cfg, timeout=2.0)
    if not models:
        raise RuntimeError(f"Server is not running on {_base_url(cfg)}. Start a profile first.")
    model_id = models[0]

    payload = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "top_p": 1.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{_base_url(cfg)}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.monotonic()
    t_first: float | None = None
    chunks = 0
    usage = None
    timings = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []

    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta", {})
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c or r:
                    if t_first is None:
                        t_first = time.monotonic()
                    chunks += 1
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)

    t_end = time.monotonic()
    out_tok = int((usage or {}).get("completion_tokens") or chunks)
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    gen_s = max(t_end - (t_first or t0), 1e-6)
    tps = (out_tok - 1) / gen_s if out_tok > 1 else out_tok / gen_s
    result: dict[str, Any] = {
        "status": "OK" if out_tok > 0 else "EMPTY",
        "model": model_id,
        "ttft_s": round(ttft, 3),
        "total_s": round(t_end - t0, 3),
        "completion_tokens": out_tok,
        "decode_tok_s": round(tps, 2),
        "content": "".join(content_parts).strip(),
        "reasoning": "".join(reasoning_parts).strip(),
    }
    if timings and timings.get("draft_n"):
        result["mtp_draft_accept_pct"] = round(100.0 * timings["draft_n_accepted"] / timings["draft_n"], 1)
    return result


def run_pi_smoke_test(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run an end-to-end Pi coding agent edit-and-verify smoke test in a temporary workspace."""
    cfg = cfg or load_config()
    if not fetch_served_models(cfg, timeout=2.0):
        raise RuntimeError(f"Server is not running on {_base_url(cfg)}. Start a profile first.")
    engines = detect_engines(cfg)
    pi_bin = engines["pi"]["path"]
    if not pi_bin:
        raise RuntimeError("Pi coding agent binary not found. Install Pi from Setup or Settings first.")

    with tempfile.TemporaryDirectory(prefix="inkling-pi-smoke-") as tmp:
        ws = Path(tmp)
        (ws / "src").mkdir()
        (ws / "src" / "calc.py").write_text(
            "def clamp(x: int, lo: int, hi: int) -> int:\n"
            "    if x < lo:\n"
            "        return lo\n"
            "    if x > hi:\n"
            "        return hi\n"
            "    return x\n",
            encoding="utf-8",
        )
        t0 = time.monotonic()
        r = subprocess.run(
            [
                pi_bin,
                "--offline",
                "--no-session",
                "--no-extensions",
                "--no-mcp",
                "--no-skills",
                "--no-context-files",
                "--no-approve",
                "--tools",
                "read,edit,bash",
                "--mode",
                "json",
                "-p",
                "In src/calc.py, raise ValueError if lo > hi, then verify with python3 -c.",
            ],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=180,
        )
        wall = round(time.monotonic() - t0, 2)
        events = []
        for ln in r.stdout.splitlines():
            ln = ln.strip()
            if ln.startswith("{"):
                try:
                    events.append(json.loads(ln))
                except Exception:
                    pass
        msgs = [
            e["message"]
            for e in events
            if e.get("type") == "message_end" and e.get("message", {}).get("role") == "assistant"
        ]
        tools_used = [e.get("toolName") for e in events if e.get("type") == "tool_execution_start"]
        tool_errs = [
            e.get("toolName") for e in events if e.get("type") == "tool_execution_end" and e.get("isError")
        ]

        # Run independent Python verification on modified calc.py
        check = subprocess.run(
            [
                "python3",
                "-c",
                "import sys; sys.path.insert(0, 'src'); from calc import clamp; "
                "assert clamp(5,1,10)==5; assert clamp(-1,0,5)==0; assert clamp(9,0,5)==5; "
                "raised=False\n"
                "try:\n  clamp(5,10,1)\nexcept ValueError:\n  raised=True\n"
                "assert raised, 'did not raise ValueError'",
            ],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=15,
        )
        passed = r.returncode == 0 and check.returncode == 0 and bool(msgs) and msgs[-1].get("stopReason") == "stop"
        return {
            "passed": passed,
            "rc": r.returncode,
            "wall_s": wall,
            "provider": msgs[-1].get("provider") if msgs else None,
            "model": msgs[-1].get("model") if msgs else None,
            "thinking": msgs[-1].get("thinkingLevel") if msgs else None,
            "tools": tools_used,
            "tool_errors": tool_errs,
            "output_tokens": sum(m.get("usage", {}).get("output", 0) for m in msgs),
            "stop": msgs[-1].get("stopReason") if msgs else None,
            "verify_error": check.stderr.strip() if check.returncode != 0 else None,
        }
