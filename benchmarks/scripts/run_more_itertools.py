#!/usr/bin/env python3
"""Run exact pi-real-more-itertools-1257 benchmark (seeds 41-43) on mtplx_pi_oq_fp16 and grade with official grade.py."""
from __future__ import annotations

import copy
import difflib
import hashlib
import importlib.util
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

HOME = Path.home()
MORE_DIR = Path(os.environ.get("INKLING_MORE_ITERTOOLS_DIR", str(Path(__file__).resolve().parent.parent / "fixtures" / "more-itertools-1257")))
OUT = Path(os.environ.get("INKLING_BENCH_OUT", str(Path(__file__).resolve().parent.parent / "out-more-itertools")))
OUT.mkdir(parents=True, exist_ok=True)

CLI = HOME / ".local/share/pi-inkling/lib/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js"
NODE = sp.check_output(["node", "-p", "process.execPath"], text=True).strip()
TASK = (MORE_DIR / "prompt.txt").read_text().strip()
BASE = MORE_DIR / "fixture"
MTPLX_BIN = HOME / ".local/share/mtplx/bin/mtplx"
PACK = Path("/Volumes/ExtSSD/MTPLX/Inkling-2-Mini-pi-adapted-FP16-MTPLX-Optimized-Quality")


def api(port, route, body=None, timeout=120):
    req = Request(
        f"http://127.0.0.1:{port}{route}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def files(work):
    return {str(p.relative_to(work)): p.read_text() for p in sorted(work.rglob("*.py")) if p.is_file()}


def tree_digest(directory):
    return {
        str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in directory.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }


def group_stop(p):
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=15)
        except sp.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()


def load_official_grader():
    spec = importlib.util.spec_from_file_location("more_grade", MORE_DIR / "grade.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_seed(port, model_id, number, grader):
    trial_out = OUT / f"trial-{number}"
    trial_out.mkdir(parents=True, exist_ok=True)
    seed = 40 + number
    with tempfile.TemporaryDirectory(prefix="more-itertools-fp16-", dir="/private/tmp") as td:
        temp = Path(td)
        work = temp / "project"
        shutil.copytree(BASE, work)
        cfg = temp / "config"
        cfg.mkdir()
        client = copy.deepcopy(json.loads((HOME / ".pi/agent/models.json").read_text())["providers"]["inkling-local"])
        client["baseUrl"] = f"http://127.0.0.1:{port}/v1"
        client["models"][0].update(id=model_id, name="MTPLX 2.13.3 pi-adapted FP16 OQ")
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
            "--thinking", "high", "--mode", "json", "-p", TASK,
        ]
        before = files(work)
        previous = before
        snapshots = []
        actions = []
        confirmed = None
        usage = 0
        finish = None
        t0 = time.monotonic()

        def elapsed():
            return round(time.monotonic() - t0, 3)

        def snapshot(at):
            nonlocal previous
            cur = files(work)
            if cur != previous:
                dest = trial_out / f"state-{len(snapshots)+1}.json"
                dest.write_text(json.dumps(cur, indent=2))
                snapshots.append({"file": dest.name, "seconds": at})
                previous = cur

        with (temp / "pi.stderr").open("w") as err, (trial_out / "pi.jsonl").open("w") as tr:
            p = sp.Popen(args, cwd=work, env=env, stdout=sp.PIPE, stderr=err, text=True, start_new_session=True)
            wd = threading.Timer(900, group_stop, args=(p,))
            wd.start()
            try:
                for line in p.stdout:
                    at = elapsed()
                    tr.write(line)
                    if not line.strip():
                        continue
                    e = json.loads(line)
                    if e.get("type") == "tool_execution_end":
                        result = e.get("result", {})
                        actions.append({"name": e["toolName"], "error": bool(e.get("isError")), "seconds": at})
                        content = "\n".join(c.get("text", "") for c in result.get("content", []))
                        if e["toolName"] == "bash" and not e.get("isError") and "Ran 913 tests" in content and "\nOK" in content and confirmed is None:
                            confirmed = at
                        snapshot(at)
                    elif e.get("type") == "message_end" and e.get("message", {}).get("role") == "assistant":
                        m = e["message"]
                        usage += m.get("usage", {}).get("output", 0)
                        finish = m.get("stopReason")
                p.wait()
                wall = elapsed()
                snapshot(wall)
            finally:
                wd.cancel()
                group_stop(p)
        shutil.copyfile(temp / "pi.stderr", trial_out / "pi.stderr")
        final = files(work)
        (trial_out / "final.json").write_text(json.dumps(final, indent=2))
        changes = []
        for name in sorted(before.keys() | final.keys()):
            changes.extend(difflib.unified_diff(before.get(name, "").splitlines(True), final.get(name, "").splitlines(True), fromfile="before/" + name, tofile="after/" + name))
        (trial_out / "change.diff").write_text("".join(changes))
        before_tree, after_tree = tree_digest(BASE), tree_digest(work)
        summary = dict(
            engine="mtplx_pi_oq_fp16",
            seed=seed,
            model=model_id,
            wall_seconds=wall,
            confirmed_seconds=confirmed,
            pi_exit=p.returncode,
            finish=finish,
            output_tokens=usage,
            actions=actions,
            snapshots=snapshots,
            tests_untouched=tree_digest(work / "tests") == tree_digest(BASE / "tests"),
            changed_paths=sorted(k for k in before_tree.keys() | after_tree.keys() if before_tree.get(k) != after_tree.get(k)),
        )
        (trial_out / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    graded = grader.grade(trial_out / "run.json")
    print(f"[more-itertools seed={seed}] {json.dumps(graded)}", flush=True)
    return graded


def main():
    port = 8000
    cmd = [
        str(MTPLX_BIN), "serve",
        "--model", str(PACK),
        "--host", "127.0.0.1", "--port", str(port),
        "--no-auth", "--mtp", "--depth", "3",
        "--agent-rewrites", "on",
        "--ssd-session-cache", "on",
        "--ssd-session-cache-dir", "/Volumes/ExtSSD/MTPLX/session-cache-fp16",
        "--ssd-session-cache-max-size", "16G",
        "--reasoning-effort", "high",
        "--context-window", "131072",
        "--max-tokens", "32768",
    ]
    grader = load_official_grader()
    with (OUT / "server.log").open("w") as log:
        proc = sp.Popen(cmd, stdout=log, stderr=sp.STDOUT, start_new_session=True)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited {proc.returncode}")
                try:
                    models = api(port, "/v1/models", timeout=10)
                    model_id = models["data"][0]["id"]
                    api(port, "/v1/chat/completions", {"model": model_id, "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 4, "temperature": 1.0, "reasoning_effort": "high"}, timeout=180)
                    break
                except (OSError, URLError, HTTPError):
                    time.sleep(1)
            else:
                raise TimeoutError("readiness")

            results = []
            for num in (1, 2, 3):
                results.append(run_seed(port, model_id, num, grader))

            summary = {
                "engine": "mtplx_pi_oq_fp16",
                "runs": results,
                "median": {
                    "first_correct_s": round(statistics.median(r["first_correct_s"] for r in results if r["first_correct_s"] is not None), 3) if any(r["first_correct_s"] is not None for r in results) else None,
                    "pi_confirmed_full_suite_s": round(statistics.median(r["pi_confirmed_full_suite_s"] for r in results if r["pi_confirmed_full_suite_s"] is not None), 3) if any(r["pi_confirmed_full_suite_s"] is not None for r in results) else None,
                    "final_answer_s": round(statistics.median(r["final_answer_s"] for r in results), 3),
                    "output_tokens": int(statistics.median(r["output_tokens"] for r in results)),
                    "tool_calls": int(statistics.median(r["tool_calls"] for r in results)),
                },
                "passes": sum(1 for r in results if all(r["checks"].values())),
            }
            (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
            print("FINAL SUMMARY:", json.dumps(summary["median"]), "passes:", summary["passes"], "/ 3", flush=True)
        finally:
            group_stop(proc)


if __name__ == "__main__":
    main()
