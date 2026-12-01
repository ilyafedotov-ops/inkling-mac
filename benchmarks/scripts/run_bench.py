#!/usr/bin/env python3
"""Controlled head-to-head benchmark suite for Inkling 2 Mini Pi stacks.

Runs on an idle MacBook Pro M4 Pro (48 GB), one server at a time:
  1. Throughput + Prefix-Cache Follow-up (cold decode tok/s, ~8k prefill TTFT, cached follow-up TTFT, RSS)
  2. Real Pi single-file coding (exact protocol from pi-coding-20261130-224252, seeds 41-43)
  3. Real Pi multi-file coding (exact protocol from pi-multifile-20261130-224805, 8 public + 5 heldout, seeds 41-43)
  4. Optional: Real Pi repo bugfix (exact protocol from pi-real-more-itertools-1257)
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import difflib
import json
import os
import shutil
import signal
import statistics
import subprocess as sp
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO = Path(os.environ.get("INKLING_BENCH_REPO", str(Path(__file__).resolve().parent.parent)))
OUT = Path(__file__).resolve().parent
HOME = Path.home()
PI = HOME / ".local/bin/pi"
CLI = HOME / ".local/share/pi-inkling/lib/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"
NODE = sp.check_output(["node", "-p", "process.execPath"], text=True).strip()

CODING_DIR = REPO / "results/pi-coding-20261130-224252"
MULTI_DIR = REPO / "results/pi-multifile-20261130-224805"
MORE_DIR = REPO / "results/pi-real-more-itertools-1257"

LLAMA_284 = HOME / ".lmstudio/extensions/backends/llama.cpp-mac-arm64-apple-metal-advsimd-2.84.0/llama-server"
MTPLX_BIN = HOME / ".local/share/mtplx/bin/mtplx"
OMLX_BIN = HOME / ".omlx/bin/omlx"

EXT_PI = Path("/Volumes/ExtSSD/Inkling-Pi")
EXT_MTPLX = Path("/Volumes/ExtSSD/MTPLX")
PI_ADAPTED_MTPLX_PACK = EXT_MTPLX / "Inkling-2-Mini-pi-adapted-MTPLX-Optimized-Quality"
PI_ADAPTED_FP16_PACK = EXT_MTPLX / "Inkling-2-Mini-pi-adapted-FP16-MTPLX-Optimized-Quality"
OMLX_MODELS = Path("/Volumes/ExtSSD/oMLX/models")

CANDIDATES = {
    "mtplx_pi_oq_fp16": {
        "port": 8000,
        "cmd": [
            str(MTPLX_BIN), "serve",
            "--model", str(PI_ADAPTED_FP16_PACK),
            "--host", "127.0.0.1", "--port", "8000",
            "--no-auth", "--mtp", "--depth", "3",
            "--agent-rewrites", "on",
            "--ssd-session-cache", "on",
            "--ssd-session-cache-dir", "/Volumes/ExtSSD/MTPLX/session-cache-fp16",
            "--ssd-session-cache-max-size", "16G",
            "--reasoning-effort", "high",
            "--context-window", "131072",
            "--max-tokens", "32768",
        ],
        "env": {},
        "health": None,
        "model_hint": None,
    },
    "omlx_pi_oq_fp16": {
        "port": 8001,
        "cmd": [
            str(OMLX_BIN), "serve",
            "--model-dir", str(OMLX_MODELS),
            "--host", "127.0.0.1", "--port", "8001",
            "--memory-guard", "balanced",
            "--hot-cache-max-size", "4GB",
            "--paged-ssd-cache-dir", "/Volumes/ExtSSD/oMLX/cache-fp16",
            "--paged-ssd-cache-max-size", "16GB",
            "--headless",
        ],
        "env": {},
        "health": None,
        "model_hint": "Inkling-2-Mini-pi-adapted-FP16-MTPLX-Optimized-Quality",
    },
    "mtplx_pi_oq": {
        "port": 8000,
        "cmd": [
            str(MTPLX_BIN), "serve",
            "--model", str(PI_ADAPTED_MTPLX_PACK),
            "--host", "127.0.0.1", "--port", "8000",
            "--no-auth", "--mtp", "--depth", "3",
            "--agent-rewrites", "on",
            "--ssd-session-cache", "on",
            "--ssd-session-cache-dir", "/Volumes/ExtSSD/MTPLX/session-cache",
            "--ssd-session-cache-max-size", "16G",
            "--reasoning-effort", "high",
            "--context-window", "131072",
            "--max-tokens", "32768",
        ],
        "env": {},
        "health": None,
        "model_hint": None,
    },
    "mtplx_bare_2133": {
        "port": 8000,
        "cmd": [
            str(MTPLX_BIN), "serve",
            "--model", "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
            "--host", "127.0.0.1", "--port", "8000",
            "--no-auth", "--mtp", "--depth", "3",
            "--agent-rewrites", "on",
            "--ssd-session-cache", "off",
            "--reasoning-effort", "high",
            "--context-window", "131072",
            "--max-tokens", "32768",
        ],
        "env": {},
        "health": None,
        "model_hint": None,
    },
    "omlx_pi_oq": {
        "port": 8001,
        "cmd": [
            str(OMLX_BIN), "serve",
            "--model-dir", str(OMLX_MODELS),
            "--host", "127.0.0.1", "--port", "8001",
            "--memory-guard", "balanced",
            "--hot-cache-max-size", "4GB",
            "--paged-ssd-cache-dir", "/Volumes/ExtSSD/oMLX/cache",
            "--paged-ssd-cache-max-size", "16GB",
            "--headless",
        ],
        "env": {},
        "health": None,
        "model_hint": "Inkling-2-Mini-pi-adapted-MTPLX-Optimized-Quality",
    },
    "llama284_q8_dspark": {
        "port": 8089,
        "cmd": [
            str(LLAMA_284), "--offline",
            "--model", str(EXT_PI / "Inkling-2-Mini-pi-adapted-Q8_0.gguf"),
            "-md", str(EXT_PI / "dspark-Inkling-2-Mini-Q8_0-mainline.gguf"),
            "--spec-type", "draft-dspark", "--spec-draft-n-max", "3", "-ngld", "99",
            "--alias", "inkling-pi",
            "--host", "127.0.0.1", "--port", "8089",
            "--ctx-size", "131072", "--parallel", "1", "--predict", "32768",
            "--temp", "1", "--reasoning-effort", "high",
            "--jinja", "--reasoning-format", "deepseek",
            "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
            "--cache-ram", "4096", "--no-context-shift",
            "--batch-size", "512", "--ubatch-size", "512",
            "--fit-unified-limit", "34816", "--metrics",
        ],
        "env": {},
        "health": "/health",
        "model_hint": "inkling-pi",
    },
    "llama284_iq4_lora_dspark": {
        "port": 8089,
        "cmd": [
            str(LLAMA_284), "--offline",
            "--model", str(EXT_PI / "Inkling-2-Mini-IQ4_NL.gguf"),
            "--lora", str(EXT_PI / "Inkling-2-Mini-pi-adapted-lora-F16.gguf"),
            "-md", str(EXT_PI / "dspark-Inkling-2-Mini-Q8_0-mainline.gguf"),
            "--spec-type", "draft-dspark", "--spec-draft-n-max", "3", "-ngld", "99",
            "--alias", "inkling-pi",
            "--host", "127.0.0.1", "--port", "8089",
            "--ctx-size", "131072", "--parallel", "1", "--predict", "32768",
            "--temp", "1", "--reasoning-effort", "high",
            "--jinja", "--reasoning-format", "deepseek",
            "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
            "--cache-ram", "4096", "--no-context-shift",
            "--batch-size", "512", "--ubatch-size", "512",
            "--fit-unified-limit", "34816", "--metrics",
        ],
        "env": {},
        "health": "/health",
        "model_hint": "inkling-pi",
    },
}

_LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)


def proc_footprint_gb(pid: int) -> float | None:
    buf = ctypes.create_string_buffer(512)
    if _LIBPROC.proc_pid_rusage(pid, 2, ctypes.byref(buf)) != 0:
        return None
    return round(ctypes.c_uint64.from_buffer(buf, 16 + 7 * 8).value / (1024 ** 3), 2)


def group_stop(p: sp.Popen) -> None:
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=20)
        except sp.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()


def api_json(port: int, route: str, body: dict | None = None, timeout: int = 120) -> dict:
    req = Request(
        f"http://127.0.0.1:{port}{route}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def stream_chat(port: int, payload: dict, timeout: int = 300) -> dict:
    req = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({**payload, "stream": True, "stream_options": {"include_usage": True}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = t_last = None
    chunks = 0
    usage = None
    timings = None
    finish = None
    with urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices", []):
                finish = ch.get("finish_reason") or finish
                d = ch.get("delta") or {}
                if any(d.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    chunks += 1
    total = time.perf_counter() - t0
    comp = (usage or {}).get("completion_tokens") or chunks
    prompt_toks = (usage or {}).get("prompt_tokens")
    cached_toks = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    dec_tps = round((comp - 1) / (t_last - t_first), 2) if (t_first and t_last and t_last > t_first and comp > 1) else None
    ttft = round(t_first - t0, 3) if t_first else None
    return {
        "ttft_s": ttft,
        "total_s": round(total, 3),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp,
        "decode_tps": dec_tps,
        "finish": finish,
        "timings": timings,
    }


def start_server(name: str, log_path: Path):
    spec = CANDIDATES[name]
    port = spec["port"]
    env = {**os.environ, **spec["env"]}
    log_f = log_path.open("w")
    proc = sp.Popen(spec["cmd"], stdout=log_f, stderr=sp.STDOUT, start_new_session=True, env=env)
    t0 = time.monotonic()
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited early ({proc.returncode}); check {log_path}")
            try:
                models = api_json(port, "/v1/models", timeout=10)
                if spec["health"]:
                    h = api_json(port, spec["health"], timeout=10)
                    if h.get("status") != "ok":
                        time.sleep(1)
                        continue
                data = models.get("data", [])
                if not data:
                    time.sleep(1)
                    continue
                if spec["model_hint"]:
                    ids = [m["id"] for m in data]
                    model_id = spec["model_hint"] if spec["model_hint"] in ids else data[0]["id"]
                else:
                    model_id = data[0]["id"]
                # Warm up model load & first Metal kernel
                warm = api_json(
                    port,
                    "/v1/chat/completions",
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Say ok."}],
                        "max_tokens": 4,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "reasoning_effort": "high",
                    },
                    timeout=240,
                )
                assert warm.get("choices"), f"warmup failed: {warm}"
                load_s = round(time.monotonic() - t0, 2)
                return proc, log_f, port, model_id, load_s
            except (OSError, URLError, HTTPError, AssertionError):
                time.sleep(1)
        raise TimeoutError(f"{name} did not become ready in 240s")
    except Exception:
        group_stop(proc)
        log_f.close()
        raise


def bench_speed_and_cache(port: int, model_id: str, pid: int) -> dict:
    # 1. Cold code generation (reasoning_effort=high, top_p=1.0, temperature=1.0 — exact Pi params)
    code_prompt = (
        "Write a clean Python module implementing a thread-safe TTL LRU cache with get, put, "
        "delete, stats, and a decorator for memoizing functions, with full type hints and docstrings."
    )
    gen_runs = []
    for seed in (41, 42):
        r = stream_chat(port, {
            "model": model_id,
            "messages": [{"role": "user", "content": code_prompt}],
            "max_tokens": 1024,
            "temperature": 1.0,
            "top_p": 1.0,
            "seed": seed,
            "reasoning_effort": "high",
        })
        gen_runs.append(r)

    # 2. ~7k-8k token multi-file prefix + cached follow-up turn
    base_files = []
    for p in sorted((MORE_DIR / "fixture/more_itertools").glob("*.py"))[:3]:
        base_files.append(f"# FILE: {p.name}\n{p.read_text()[:10000]}")
    big_prefix = "You are a concise coding assistant. Inspect the following Python source context carefully.\n\n" + "\n\n".join(base_files)
    # Keep prefix around ~7-8k tokens (~28k chars)
    big_prefix = big_prefix[:28000]

    sys_msg = {"role": "system", "content": big_prefix}
    turn1 = stream_chat(port, {
        "model": model_id,
        "messages": [sys_msg, {"role": "user", "content": "List the top 3 exported function names in the context above in one short sentence."}],
        "max_tokens": 256,
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": 41,
        "reasoning_effort": "high",
    })
    turn2 = stream_chat(port, {
        "model": model_id,
        "messages": [
            sys_msg,
            {"role": "user", "content": "List the top 3 exported function names in the context above in one short sentence."},
            {"role": "assistant", "content": "chunked, ichunked, and sliced are among the top exported helpers."},
            {"role": "user", "content": "Which one accepts a `strict` keyword argument? Reply in one short sentence."},
        ],
        "max_tokens": 256,
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": 42,
        "reasoning_effort": "high",
    })
    fp_gb = proc_footprint_gb(pid)
    return {
        "decode_runs": gen_runs,
        "median_decode_tps": round(statistics.median(r["decode_tps"] for r in gen_runs if r["decode_tps"]), 2),
        "cold_8k_turn1": turn1,
        "cached_8k_turn2": turn2,
        "footprint_gb": fp_gb,
    }


def run_pi_coding(name: str, port: int, model_id: str, out_dir: Path, seeds=(41, 42, 43)) -> list[dict]:
    task = (CODING_DIR / "prompt.txt").read_text().strip()
    source = (CODING_DIR / "before.py").read_text()
    grade_py = CODING_DIR / "grade.py"
    trials = []
    with tempfile.TemporaryDirectory(prefix=f"pi-coding-{name}-") as tmp:
        tmp_p = Path(tmp)
        for idx, seed in enumerate(seeds, 1):
            ws = tmp_p / f"case-{idx}"
            (ws / "src").mkdir(parents=True)
            f = ws / "src/shipping.py"
            f.write_text(source)
            cfg_dir = tmp_p / f"cfg-{idx}"
            cfg_dir.mkdir()
            base_cfg = copy.deepcopy(json.loads((HOME / ".pi/agent/models.json").read_text())["providers"]["inkling-local"])
            base_cfg["baseUrl"] = f"http://127.0.0.1:{port}/v1"
            base_cfg["models"][0].update(id=model_id, name=name)
            base_cfg["models"][0]["samplingParams"].update(seed=seed, top_p=1.0)
            (cfg_dir / "models.json").write_text(json.dumps({"providers": {"local-bench": base_cfg}}))
            trial_out = out_dir / f"coding-{idx}"
            trial_out.mkdir(parents=True, exist_ok=True)
            args = [
                str(PI), "--agent-dir", str(cfg_dir), "--offline", "--no-session",
                "--no-extensions", "--no-mcp", "--no-skills", "--no-context-files",
                "--no-approve", "--tools", "read,edit", "--provider", "local-bench",
                "--model", model_id, "--thinking", "high", "--mode", "json", "-p", task,
            ]
            t0 = time.monotonic()
            with (trial_out / "pi.jsonl").open("w") as tr, (trial_out / "pi.stderr").open("w") as er:
                run = sp.run(args, cwd=ws, stdout=tr, stderr=er, timeout=240)
            wall = round(time.monotonic() - t0, 3)
            updated = f.read_text()
            (trial_out / "shipping.py").write_text(updated)
            gr = sp.run([sys.executable, str(grade_py), str(trial_out / "shipping.py")], capture_output=True, text=True, timeout=15)
            events = [json.loads(l) for l in (trial_out / "pi.jsonl").read_text().splitlines() if l.strip()]
            msgs = [e["message"] for e in events if e.get("type") == "message_end" and e.get("message", {}).get("role") == "assistant"]
            tools_used = [e["toolName"] for e in events if e.get("type") == "tool_execution_start"]
            tool_errs = [e["toolName"] for e in events if e.get("type") == "tool_execution_end" and e.get("isError")]
            row = {
                "seed": seed,
                "wall_s": wall,
                "pass": gr.returncode == 0,
                "tools": tools_used,
                "tool_calls": len(tools_used),
                "tool_errors": len(tool_errs),
                "output_tokens": sum(m.get("usage", {}).get("output", 0) for m in msgs),
                "finish": msgs[-1].get("stopReason") if msgs else None,
            }
            trials.append(row)
            print(f"[{name}] coding seed={seed}: {json.dumps(row)}", flush=True)
    return trials


def grade_multifile_state(state: dict) -> dict:
    base = MULTI_DIR / "fixture"
    with tempfile.TemporaryDirectory(dir="/private/tmp", prefix="grade-feed-") as d:
        work = Path(d)
        for rel, content in state.items():
            if rel.startswith("tests/"):
                continue
            dest = work / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content)
        shutil.copytree(base / "tests", work / "tests")
        shutil.copytree(MULTI_DIR / "heldout", work / "heldout")
        profile = f'(version 1)(allow default)(deny file-read* (subpath "{HOME}"))(deny file-write*)(allow file-write* (subpath "{work}") (literal "/dev/null"))(deny network*)'
        res = {}
        for grp, cnt in (("tests", 8), ("heldout", 5)):
            r = sp.run(
                ["sandbox-exec", "-p", profile, "/opt/homebrew/bin/python3", "-B", "-m", "unittest", "discover", "-s", grp, "-v"],
                cwd=work, capture_output=True, text=True, timeout=15,
            )
            res[grp] = (r.returncode == 0 and f"Ran {cnt} tests" in r.stderr)
        return res


def run_pi_multifile(name: str, port: int, model_id: str, out_dir: Path, seeds=(41, 42, 43)) -> list[dict]:
    task = (MULTI_DIR / "prompt.txt").read_text().strip()
    base = MULTI_DIR / "fixture"
    trials = []
    for idx, seed in enumerate(seeds, 1):
        trial_out = out_dir / f"multifile-{idx}"
        trial_out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir="/private/tmp", prefix=f"pi-multi-{name}-") as td:
            temp = Path(td)
            work = temp / "project"
            shutil.copytree(base, work)
            cfg = temp / "config"
            cfg.mkdir()
            client = copy.deepcopy(json.loads((HOME / ".pi/agent/models.json").read_text())["providers"]["inkling-local"])
            client["baseUrl"] = f"http://127.0.0.1:{port}/v1"
            client["models"][0].update(id=model_id, name=name)
            client["models"][0]["samplingParams"].update(seed=seed, top_p=1.0)
            (cfg / "models.json").write_text(json.dumps({"providers": {"bench": client}}))
            sb = temp / "profile"
            sb.write_text(f'''(version 1)
(allow default)
(deny file-read* (subpath "{HOME}"))
(allow file-read-metadata (literal "{HOME}") (literal "{HOME}/.local") (literal "{HOME}/.local/share"))
(allow file-read* (subpath "{HOME}/.local/share/pi-inkling"))
(deny file-write*)
(allow file-write* (subpath "{temp}") (literal "/dev/null"))
(deny network-outbound)
(allow network-outbound (remote tcp "localhost:{port}"))
''')
            env = dict(
                PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
                HOME=str(temp), TMPDIR=str(temp), SHELL="/bin/bash",
                LANG="en_US.UTF-8", PYTHONDONTWRITEBYTECODE="1", PI_OFFLINE="1",
            )
            args = [
                "sandbox-exec", "-f", str(sb), NODE, str(CLI),
                "--agent-dir", str(cfg), "--offline", "--no-session",
                "--no-extensions", "--no-mcp", "--no-skills", "--no-context-files",
                "--no-approve", "--tools", "read,edit,write,bash",
                "--provider", "bench", "--model", model_id,
                "--thinking", "high", "--mode", "json", "-p", task,
            ]
            actions = []
            confirmed = None
            out_tokens = 0
            finish = None
            t0 = time.monotonic()
            with (temp / "pi.stderr").open("w") as er, (trial_out / "pi.jsonl").open("w") as tr:
                p = sp.Popen(args, cwd=work, env=env, stdout=sp.PIPE, stderr=er, text=True, start_new_session=True)
                wd = threading.Timer(600, group_stop, args=(p,))
                wd.start()
                try:
                    for line in p.stdout:
                        at = round(time.monotonic() - t0, 3)
                        tr.write(line)
                        if not line.strip():
                            continue
                        ev = json.loads(line)
                        if ev.get("type") == "tool_execution_end":
                            res_txt = "\n".join(c.get("text", "") for c in ev.get("result", {}).get("content", []))
                            actions.append({"name": ev["toolName"], "error": bool(ev.get("isError")), "s": at})
                            if ev["toolName"] == "bash" and not ev.get("isError") and "Ran 8 tests" in res_txt and "\nOK" in res_txt and confirmed is None:
                                confirmed = at
                        elif ev.get("type") == "message_end" and ev.get("message", {}).get("role") == "assistant":
                            m = ev["message"]
                            out_tokens += m.get("usage", {}).get("output", 0)
                            finish = m.get("stopReason")
                    p.wait()
                    wall = round(time.monotonic() - t0, 3)
                finally:
                    wd.cancel()
                    group_stop(p)
            shutil.copyfile(temp / "pi.stderr", trial_out / "pi.stderr")
            final_files = {str(x.relative_to(work)): x.read_text() for x in sorted(work.rglob("*.py")) if x.is_file()}
            graded = grade_multifile_state(final_files)
            row = {
                "seed": seed,
                "wall_s": wall,
                "confirmed_s": confirmed,
                "public_pass": graded["tests"],
                "heldout_pass": graded["heldout"],
                "tests_untouched": (work / "tests/test_feed.py").read_bytes() == (base / "tests/test_feed.py").read_bytes(),
                "tool_calls": len(actions),
                "tool_errors": sum(1 for a in actions if a["error"]),
                "output_tokens": out_tokens,
                "finish": finish,
            }
            trials.append(row)
            print(f"[{name}] multifile seed={seed}: {json.dumps(row)}", flush=True)
    return trials


def run_candidate(name: str, suites: list[str], seeds: tuple[int, ...]) -> dict:
    cdir = OUT / name
    cdir.mkdir(parents=True, exist_ok=True)
    print(f"\n========== STARTING {name} ==========", flush=True)
    proc, log_f, port, model_id, load_s = start_server(name, cdir / "server.log")
    result = {"candidate": name, "model_id": model_id, "load_s": load_s}
    try:
        if "speed" in suites:
            result["speed"] = bench_speed_and_cache(port, model_id, proc.pid)
            print(f"[{name}] speed: {json.dumps(result['speed'])}", flush=True)
        if "coding" in suites:
            result["coding"] = run_pi_coding(name, port, model_id, cdir, seeds=seeds)
        if "multifile" in suites:
            result["multifile"] = run_pi_multifile(name, port, model_id, cdir, seeds=seeds)
    finally:
        group_stop(proc)
        log_f.close()
        time.sleep(2)
    (cdir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates", nargs="+", choices=list(CANDIDATES.keys()))
    ap.add_argument("--suites", default="speed,coding,multifile")
    ap.add_argument("--seeds", default="41,42,43")
    args = ap.parse_args()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip())
    all_res = {}
    for c in args.candidates:
        try:
            all_res[c] = run_candidate(c, suites, seeds)
        except Exception as exc:
            log_p = OUT / c / "server.log"
            tail = log_p.read_text(errors="replace")[-1500:] if log_p.exists() else ""
            all_res[c] = {"candidate": c, "error": str(exc), "log_tail": tail}
            print(f"[{c}] FAILED: {exc}\n{tail}", flush=True)
    (OUT / "combined.json").write_text(json.dumps(all_res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
