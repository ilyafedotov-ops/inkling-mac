"""Unified CLI entrypoint for inkling-mac."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

from . import __version__
from .catalog import MODEL_RECIPES
from .config import LOG_FILE, STATE_DIR, list_all_profiles, load_config, save_config, scan_local_packs
from .downloader import download_custom_repo, download_recipe, inspect_hf_repo, install_pi_agent
from .macos_app import install_macos_app
from .runner import (
    build_server_command,
    get_active_profile,
    get_status,
    run_api_speed_test,
    run_pi_smoke_test,
    start_server,
    stop_server,
    sync_pi_config,
    tail_logs,
)
from .setup_wizard import _cli_progress, run_interactive_setup
from .system import detect_engines, get_hardware_info, list_storage_volumes, port_is_open
from .web.server import serve_gui


def _gui_healthy(host: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/health", timeout=1.0) as r:
            return r.status == 200
    except Exception:
        return False


def launch_gui(port: int | None = None, open_browser: bool = True, daemon: bool = False) -> int:
    cfg = load_config()
    host = "127.0.0.1"
    gui_port = port or int(cfg["server"].get("gui_port", 8090))
    url = f"http://{host}:{gui_port}/"

    if _gui_healthy(host, gui_port):
        print(f"Control Center already running at {url}")
        if open_browser:
            webbrowser.open(url)
        return 0

    if daemon:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        gui_log = Path.home() / "Library" / "Logs" / "inkling-mac-gui.log"
        gui_log.parent.mkdir(parents=True, exist_ok=True)
        repo_root = Path(__file__).resolve().parent.parent
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        with open(gui_log, "a", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                [sys.executable, "-m", "inkling_mac.cli", "gui", "--port", str(gui_port), "--no-open"],
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
        (STATE_DIR / "gui.pid").write_text(f"{proc.pid}\n", encoding="utf-8")
        for _ in range(30):
            if _gui_healthy(host, gui_port):
                break
            time.sleep(0.2)
        if open_browser:
            webbrowser.open(url)
        print(f"Control Center started in background at {url} (PID {proc.pid})")
        return 0

    return serve_gui(host=host, port=gui_port, open_browser=open_browser)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="inkling-mac",
        description="Quick installer, Hugging Face model manager, runner, and Web Control Center for Inkling 2 Mini on Apple Silicon.",
    )
    parser.add_argument("--version", action="version", version=f"inkling-mac {__version__}")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("setup", help="Run the interactive terminal setup & Hugging Face downloader")

    p_gui = sub.add_parser("gui", help="Launch the interactive Web Control Center (127.0.0.1:8090)")
    p_gui.add_argument("--port", type=int, default=None)
    p_gui.add_argument("--daemon", action="store_true", help="Run Control Center in background")
    p_gui.add_argument("--open", dest="open_browser", action="store_true", default=True)
    p_gui.add_argument("--no-open", dest="open_browser", action="store_false")

    p_start = sub.add_parser("start", help="Start inference server in background on 127.0.0.1:8089")
    p_start.add_argument("profile", nargs="?", default=None)
    p_start.add_argument("--foreground", action="store_true", help="Exec server in foreground")

    sub.add_parser("stop", help="Stop the running inference server")

    p_restart = sub.add_parser("restart", help="Restart current (or specified) profile")
    p_restart.add_argument("profile", nargs="?", default=None)

    p_switch = sub.add_parser("switch", help="Stop current backend, sync Pi config, and start <profile>")
    p_switch.add_argument("profile")

    p_status = sub.add_parser("status", help="Show server state, RAM, Pi config, storage, and competing ports")
    p_status.add_argument("--json", action="store_true")

    sub.add_parser("profiles", help="List all profiles and local readiness")
    sub.add_parser("models", help="List detected local model packs and Hugging Face catalog")

    p_dl = sub.add_parser("download", help="Download a curated recipe or any Hugging Face repo (owner/name)")
    p_dl.add_argument("target", help="Recipe ID (e.g. pi-adapted-fp16, mtplx-bare-speed) or Hugging Face repo owner/name")
    p_dl.add_argument("--dir", dest="storage_dir", default=None, help="Destination directory")
    p_dl.add_argument("--pattern", default=None, help="Optional filename glob for custom HF repos")
    p_dl.add_argument("--token", default=None, help="Optional HF_TOKEN for gated repos")

    p_ins = sub.add_parser("inspect", help="Inspect a Hugging Face repository without downloading")
    p_ins.add_argument("repo_id")
    p_ins.add_argument("--token", default=None)

    p_logs = sub.add_parser("logs", help="Show or follow the inference server log")
    p_logs.add_argument("-f", "--follow", action="store_true")
    p_logs.add_argument("-n", "--lines", type=int, default=60)

    p_test = sub.add_parser("test", help="Run live API/MTP decode check (and optionally --pi smoke test)")
    p_test.add_argument("--pi", action="store_true", help="Also run end-to-end Pi edit-and-verify smoke test")

    p_run = sub.add_parser("run", help="Ensure server is running, then launch Pi")
    p_run.add_argument("pi_args", nargs=argparse.REMAINDER)

    sub.add_parser("chat", help="Open MTPLX built-in web chat at http://127.0.0.1:8089/")

    p_pi = sub.add_parser("pi", help="Install, configure, sync, inspect, or launch the Pi coding agent")
    pi_sub = p_pi.add_subparsers(dest="pi_cmd")
    pi_sub.add_parser("status", help="Show Pi binary and ~/.pi/agent configuration")
    p_pi_inst = pi_sub.add_parser("install", help="Install/update Pi (bootstraps Node via Homebrew/mise if needed)")
    p_pi_inst.add_argument("--no-node-install", action="store_true", help="Fail instead of auto-installing Node.js")
    p_pi_sync = pi_sub.add_parser("sync", help="Write ~/.pi/agent/models.json and settings.json for a profile")
    p_pi_sync.add_argument("profile", nargs="?", default=None)
    p_pi_cfg = pi_sub.add_parser("config", help="Update Pi defaults (thinking level, temperature, reserve tokens) and sync")
    p_pi_cfg.add_argument("--thinking", choices=("high", "medium", "low", "off"), default=None)
    p_pi_cfg.add_argument("--temperature", type=float, default=None)
    p_pi_cfg.add_argument("--reserve-tokens", type=int, default=None)
    p_pi_cfg.add_argument("--auto-sync", choices=("on", "off"), default=None)
    p_pi_run = pi_sub.add_parser("run", help="Ensure server is running and launch Pi")
    p_pi_run.add_argument("pi_args", nargs=argparse.REMAINDER)

    p_app = sub.add_parser("app", help="Install double-clickable macOS Inkling Mac.app launcher")
    p_app.add_argument("--dir", default=None, help="Target Applications directory (default: ~/Applications)")

    args = parser.parse_args(argv)
    cmd = args.cmd or "status"

    if cmd == "setup":
        return run_interactive_setup(on_launch_gui=lambda open_browser=True, daemon=False: launch_gui(open_browser=open_browser, daemon=daemon))

    if cmd == "gui":
        return launch_gui(port=args.port, open_browser=args.open_browser, daemon=args.daemon)

    if cmd == "start":
        cfg = load_config()
        prof = args.profile or cfg["server"].get("default_profile", "mtplx")
        if args.foreground:
            sync_pi_config(prof, cfg)
            server_cmd = build_server_command(prof, cfg)
            os.execvp(server_cmd[0], server_cmd)
        res = start_server(prof, wait_ready=True, cfg=cfg)
        if res.get("already_running"):
            print(f"inkling-mac: already running '{prof}' (PID {res['pid']}) on {res['base_url']}/v1")
        else:
            print(f"inkling-mac: ready in {res.get('startup_s')}s (profile={prof}, PID={res['pid']}, url={res['base_url']}/v1)")
        return 0

    if cmd == "stop":
        res = stop_server()
        if res["already_stopped"]:
            print("inkling-mac: already stopped")
        else:
            print(f"inkling-mac: stopped (PIDs: {', '.join(map(str, res['pids']))})")
        return 0

    if cmd in ("restart", "switch"):
        cfg = load_config()
        prof = args.profile or get_active_profile() or cfg["server"].get("default_profile", "mtplx")
        stop_server(cfg)
        res = start_server(prof, wait_ready=True, cfg=cfg)
        print(f"inkling-mac: '{prof}' ready in {res.get('startup_s')}s (PID={res['pid']}, url={res['base_url']}/v1)")
        return 0

    if cmd == "status":
        cfg = load_config()
        st = get_status(cfg)
        if args.json:
            print(json.dumps({"status": st, "hardware": get_hardware_info(), "volumes": list_storage_volumes()}, indent=2))
            return 0
        if st["running"]:
            print(f"Server:   RUNNING (PID {st['pid']}, uptime {st['uptime']}, RSS {st['rss_gb']:.2f} GB)")
            print(f"Profile:  {st['profile'] or 'unknown'}")
            print(f"Endpoint: {st['openai_url']} (healthy; models: {', '.join(st['models'])})")
        elif st["state"] == "starting":
            print(f"Server:   STARTING (PID {st['pid']})")
            print(f"Profile:  {st['profile'] or 'unknown'}")
        else:
            print(f"Server:   STOPPED (default profile: {st['default_profile']})")
            print(f"Endpoint: {st['openai_url']} (not listening)")
        pi = st["pi"]
        print(f"Pi cfg:   {pi.get('default_provider') or '?'}/{pi.get('default_model') or '?'} (thinking={pi.get('thinking_level') or '?'})")
        vols = list_storage_volumes()
        vol_str = " | ".join(f"{v['label']}: {v['free_gb']} GB free" for v in vols)
        print(f"Storage:  {vol_str}")
        gui_port = int(cfg["server"].get("gui_port", 8090))
        gui_up = port_is_open("127.0.0.1", gui_port)
        print(f"Web GUI:  {'RUNNING at http://127.0.0.1:' + str(gui_port) + '/' if gui_up else 'stopped (run: inkling-mac gui)'}")
        for comp in st["competing"]:
            print(f"warning:  competing server on :{comp['port']} ({comp['name']}, PID {comp['pid']})", file=sys.stderr)
        return 0

    if cmd == "profiles":
        rows = list_all_profiles()
        fmt = "{:<18} {:<10} {:<26} {:<22} {:<9} {}"
        print(fmt.format("PROFILE", "ENGINE", "MODEL", "DECODE", "RAM", "STATUS"))
        print("-" * 100)
        for r in rows:
            tag = "ready" if r["ready"] else f"missing ({', '.join(r['missing'])})"
            name = r["id"] + (" *" if r.get("recommended") else "")
            print(fmt.format(name, r["engine"], r["short_model"][:25], r["decode_hint"][:21], r["ram_hint"], tag))
        return 0

    if cmd == "models":
        packs = scan_local_packs()
        print("Installed local packs:")
        if not packs:
            print("  (none detected — run `inkling-mac setup` or `inkling-mac download pi-adapted-fp16`)")
        for p in packs:
            lora = f"Pi-LoRA corr={p['lora_corr']}" if p.get("lora_corr") else ("Pi-LoRA" if p["lora_merged"] else "base")
            print(f"  - {p['name']} ({p['size_gb']} GB, {p['precision']}, {lora}) -> {p['path']}")
        print("\nHugging Face curated recipes (`inkling-mac download <recipe-id>`):")
        for r in MODEL_RECIPES:
            rec = " [recommended]" if r.recommended else ""
            print(f"  - {r.id:<22} {r.size_gb:>5.1f} GB  {r.decode_tok_s:<24} {r.hf_repo}{rec}")
        return 0

    if cmd == "download":
        target = args.target
        dest = Path(args.storage_dir).expanduser() if args.storage_dir else None
        if "/" in target:
            cfg = load_config()
            parent = dest or Path(cfg["storage"]["mtplx_dir"])
            res = download_custom_repo(
                repo_id=target,
                dest_parent=parent,
                pattern=args.pattern,
                token=args.token,
                progress_cb=_cli_progress,
                log_cb=lambda s: print(f"\n{s}"),
            )
            print(f"\nDownloaded {res['repo_id']} -> {res['dest_dir']}")
        else:
            res = download_recipe(
                recipe_id=target,
                storage_dir=dest,
                token=args.token,
                progress_cb=_cli_progress,
                log_cb=lambda s: print(f"\n{s}"),
            )
            print(f"\nReady: {res['dest_dir']} (profile: {res['profile_id']})")
            if res.get("merge_stats"):
                print(json.dumps(res["merge_stats"], indent=2))
        return 0

    if cmd == "inspect":
        print(json.dumps(inspect_hf_repo(args.repo_id, token=args.token), indent=2))
        return 0

    if cmd == "logs":
        if not LOG_FILE.is_file():
            print(f"Log file does not exist yet: {LOG_FILE}", file=sys.stderr)
            return 1
        if args.follow:
            os.execvp("tail", ["tail", "-n", str(args.lines), "-f", str(LOG_FILE)])
        print(tail_logs(args.lines))
        return 0

    if cmd == "test":
        print("=== 1. Live API & MTP decode check ===")
        api_res = run_api_speed_test()
        summary = {k: v for k, v in api_res.items() if k not in ("content", "reasoning")}
        print(json.dumps(summary, indent=2))
        if api_res["status"] != "OK":
            return 1
        if args.pi:
            print("=== 2. End-to-end Pi coding smoke test ===")
            pi_res = run_pi_smoke_test()
            print(json.dumps(pi_res, indent=2))
            return 0 if pi_res["passed"] else 1
        return 0

    if cmd == "run":
        cfg = load_config()
        engines = detect_engines(cfg)
        pi_bin = engines["pi"]["path"]
        if not pi_bin:
            print("inkling-mac: Pi binary not found. Run `inkling-mac setup` to install Pi.", file=sys.stderr)
            return 1
        st = get_status(cfg)
        if not st["running"]:
            prof = st["profile"] or cfg["server"].get("default_profile", "mtplx")
            print(f"inkling-mac: starting '{prof}' before launching Pi...")
            start_server(prof, wait_ready=True, cfg=cfg)
        os.execvp(pi_bin, [pi_bin, *args.pi_args])

    if cmd == "chat":
        st = get_status()
        if not st["running"]:
            print(f"inkling-mac: server not running on {st['base_url']} (run `inkling-mac start` first)", file=sys.stderr)
            return 1
        webbrowser.open(st["base_url"] + "/")
        return 0

    if cmd == "pi":
        cfg = load_config()
        pi_cmd = args.pi_cmd or "status"
        if pi_cmd == "status":
            eng = detect_engines(cfg)
            st = get_status(cfg)
            pi_cfg = st["pi"]
            print(f"Binary:       {eng['pi']['path'] or 'not installed'} ({eng['pi']['version'] or 'n/a'})")
            print(f"Default:      {pi_cfg.get('default_provider') or '?'}/{pi_cfg.get('default_model') or '?'}")
            print(f"Base URL:     {pi_cfg.get('base_url') or 'not configured'}")
            print(f"Thinking:     {pi_cfg.get('thinking_level') or '?'}")
            print(f"Temperature:  {pi_cfg.get('temperature') if pi_cfg.get('temperature') is not None else '?'}")
            print(f"Reserve tok:  {pi_cfg.get('reserve_tokens') or '?'}")
            print(f"Auto-sync:    {'on' if cfg.get('pi', {}).get('auto_sync', True) else 'off'}")
            print(f"Config files: {pi_cfg.get('models_path')}, {pi_cfg.get('settings_path')}")
            return 0
        if pi_cmd == "install":
            res = install_pi_agent(auto_install_node=not args.no_node_install, log_cb=lambda s: print(s, flush=True))
            prof = get_active_profile() or cfg["server"].get("default_profile", "mtplx")
            synced = sync_pi_config(prof, load_config())
            print(f"Installed Pi at {res['path']} and synced {synced['provider']}/{synced['model_id']} -> {synced['base_url']}")
            return 0
        if pi_cmd == "sync":
            prof = args.profile or get_active_profile() or cfg["server"].get("default_profile", "mtplx")
            synced = sync_pi_config(prof, cfg)
            print(json.dumps(synced, indent=2))
            return 0
        if pi_cmd == "config":
            pi_sec = cfg.setdefault("pi", {})
            if args.thinking is not None:
                pi_sec["default_thinking_level"] = args.thinking
            if args.temperature is not None:
                pi_sec["temperature"] = args.temperature
            if args.reserve_tokens is not None:
                pi_sec["reserve_tokens"] = args.reserve_tokens
            if args.auto_sync is not None:
                pi_sec["auto_sync"] = args.auto_sync == "on"
            save_config(cfg)
            prof = get_active_profile() or cfg["server"].get("default_profile", "mtplx")
            synced = sync_pi_config(prof, cfg)
            print(json.dumps(synced, indent=2))
            return 0
        if pi_cmd == "run":
            engines = detect_engines(cfg)
            pi_bin = engines["pi"]["path"]
            if not pi_bin:
                print("inkling-mac: Pi binary not found. Run 'inkling-mac pi install' first.", file=sys.stderr)
                return 1
            st = get_status(cfg)
            if not st["running"]:
                prof = st["profile"] or cfg["server"].get("default_profile", "mtplx")
                start_server(prof, wait_ready=True, cfg=cfg)
            os.execvp(pi_bin, [pi_bin, *args.pi_args])

    if cmd == "app":
        dest = Path(args.dir).expanduser() if args.dir else None
        res = install_macos_app(app_dir=dest)
        print(f"Installed macOS app: {res['app_path']} (custom icon: {res['icon_built']})")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
