"""Interactive terminal setup wizard for inkling-mac (hardware, storage, engines, HF models, GUI)."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

from .catalog import MODEL_RECIPES
from .config import load_config, save_config, scan_local_packs
from .downloader import (
    DownloadCancelled,
    download_custom_repo,
    download_recipe,
    inspect_hf_repo,
    install_mtplx_engine,
    install_pi_agent,
)
from .macos_app import install_macos_app
from .runner import start_server, sync_pi_config
from .system import detect_engines, get_hardware_info, list_storage_volumes

USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def bold(s: str) -> str:
    return _c("1", s)


def dim(s: str) -> str:
    return _c("2", s)


def teal(s: str) -> str:
    return _c("36", s)


def green(s: str) -> str:
    return _c("32", s)


def yellow(s: str) -> str:
    return _c("33", s)


def red(s: str) -> str:
    return _c("31", s)


def _prompt(msg: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        ans = input(f"{bold('?')} {msg}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        raise SystemExit(130)
    return ans if ans else default


def _confirm(msg: str, default: bool = True) -> bool:
    hint = "Y/n" if default else "y/N"
    ans = _prompt(f"{msg} ({hint})").lower()
    if not ans:
        return default
    return ans in ("y", "yes", "1", "true")


def _choose(title: str, options: list[tuple[str, str]], default_idx: int = 1) -> int:
    print(f"\n{bold(title)}")
    for idx, (label, sub) in enumerate(options, start=1):
        mark = teal("->") if idx == default_idx else "  "
        print(f"  {mark} {bold(str(idx))}) {label}")
        if sub:
            print(f"       {dim(sub)}")
    while True:
        raw = _prompt(f"Choose [1-{len(options)}]", str(default_idx))
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return int(raw)
        print(yellow(f"  Please enter a number between 1 and {len(options)}."))


def _fmt_bytes(b: int) -> str:
    if b >= 1024**3:
        return f"{b / (1024**3):.2f} GB"
    if b >= 1024**2:
        return f"{b / (1024**2):.1f} MB"
    return f"{b / 1024:.0f} KB"


def _fmt_eta(sec: float | None) -> str:
    if sec is None or sec < 0:
        return "--"
    s = int(sec)
    if s >= 3600:
        return f"{s // 3600}h {(s % 3600) // 60}m"
    if s >= 60:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s}s"


def _cli_progress(ev: dict[str, Any]) -> None:
    phase = ev.get("phase", "downloading")
    pct = float(ev.get("percent", 0.0))
    width = 26
    filled = int(round(width * min(max(pct, 0.0), 100.0) / 100.0))
    bar = "#" * filled + "-" * (width - filled)
    fname = str(ev.get("current_file", ""))
    if len(fname) > 34:
        fname = "..." + fname[-31:]
    if phase == "merging":
        line = f"\r  [{bar}] {pct:5.1f}%  {teal(fname)}          "
    else:
        dl = _fmt_bytes(int(ev.get("downloaded_bytes", 0)))
        tot = _fmt_bytes(int(ev.get("total_bytes", 0)))
        spd = ev.get("speed_mb_s", 0.0)
        eta = _fmt_eta(ev.get("eta_s"))
        line = f"\r  [{bar}] {pct:5.1f}%  {dl}/{tot}  {spd:5.1f} MB/s  ETA {eta}  {dim(fname)}   "
    sys.stdout.write(line)
    sys.stdout.flush()


def run_interactive_setup(on_launch_gui: Any | None = None) -> int:
    print()
    print(bold(teal("================================================================")))
    print(bold("  Inkling Mac — Interactive Setup & Hugging Face Model Installer"))
    print(bold(teal("================================================================")))

    cfg = load_config()
    hw = get_hardware_info()
    vols = list_storage_volumes()
    engines = detect_engines(cfg)
    local_packs = scan_local_packs(cfg)

    # 1. Hardware & Existing Discovery
    print(f"\n{bold('1. System Check')}")
    chip_badge = green("Apple Silicon") if hw["is_apple_silicon"] else yellow(hw["arch"])
    print(f"   Hardware : {hw['chip']} ({hw['cpu_cores']} cores, {hw['ram_gb']} GB RAM) [{chip_badge}]")
    print(f"   GPU cap  : ~{hw['gpu_budget_gb']} GB unified budget (run one large model at a time)")
    print(
        f"   Engines  : MTPLX={green(engines['mtplx']['version'] or 'ready') if engines['mtplx']['installed'] else yellow('not installed')} | "
        f"Pi={green(engines['pi']['version'] or 'ready') if engines['pi']['installed'] else dim('not installed')} | "
        f"oMLX={green('ready') if engines['omlx']['installed'] else dim('optional')}"
    )
    if local_packs:
        print(f"   Detected : {green(str(len(local_packs)))} local Inkling model pack(s) already on disk")
        for p in local_packs[:5]:
            tag = green("Pi-LoRA FP16") if (p["lora_merged"] and p["precision"] == "fp16") else dim(p["precision"])
            print(f"              - {p['name']} ({p['size_gb']} GB, {tag})")

    if not hw["is_apple_silicon"]:
        print(yellow("   Warning: MTPLX native MTP requires Apple Silicon (M1–M5). Proceeding in config-only mode."))

    # 2. Storage Destination Picker
    print(f"\n{bold('2. Model & Cache Storage')}")
    vol_options: list[tuple[str, str]] = []
    vol_paths: list[Path] = []
    default_vol_idx = 1

    for idx, v in enumerate(vols, start=1):
        if v["external"]:
            root_p = Path(v["path"]) if Path(v["path"], "MTPLX").is_dir() else Path(v["path"]) / "InklingMac"
            hint = f"{v['free_gb']} GB free of {v['total_gb']} GB (external SSD — recommended for 20 GB packs)"
            if v["free_gb"] >= 35 and default_vol_idx == 1:
                default_vol_idx = idx
        else:
            root_p = Path.home() / ".local" / "share" / "inkling-mac"
            warn = " — low headroom!" if v["free_gb"] < 30 else ""
            hint = f"{v['free_gb']} GB free of {v['total_gb']} GB -> {root_p}{warn}"
        vol_options.append((f"{v['label']} ({v['path']})", hint))
        vol_paths.append(root_p)

    vol_options.append(("Custom directory path", "Enter any local or external mount path"))
    choice = _choose("Where should downloaded models and the 16 GB SSD session cache live?", vol_options, default_vol_idx)

    if choice <= len(vol_paths):
        chosen_root = vol_paths[choice - 1]
    else:
        chosen_root = Path(_prompt("Enter storage directory path", cfg["storage"]["root"])).expanduser()

    is_ext_layout = (chosen_root / "MTPLX").is_dir() or chosen_root.name == "ExtSSD"
    cfg["storage"]["root"] = str(chosen_root)
    cfg["storage"]["mtplx_dir"] = str(chosen_root / "MTPLX" if is_ext_layout else chosen_root / "models" / "mtplx")
    cfg["storage"]["gguf_dir"] = str(chosen_root / "Inkling-Pi" if is_ext_layout else chosen_root / "models" / "gguf")
    cfg["server"]["ssd_session_cache_dir"] = str(
        chosen_root / "MTPLX" / "session-cache-fp16" if is_ext_layout else chosen_root / "cache" / "mtplx-session"
    )
    save_config(cfg)
    print(green(f"   Saved storage root: {chosen_root}"))

    # 3. Install Engines (MTPLX + optional Pi)
    print(f"\n{bold('3. Runtime Engines')}")
    if not engines["mtplx"]["installed"]:
        if _confirm("MTPLX is not installed. Install MTPLX into ~/.local/share/mtplx now?", default=True):
            try:
                res = install_mtplx_engine(log_cb=lambda s: print(f"   {dim(s)}"))
                print(green(f"   MTPLX installed at {res['path']}"))
            except Exception as exc:
                print(red(f"   MTPLX install failed: {exc}"))
    else:
        print(green(f"   MTPLX already installed: {engines['mtplx']['path']} ({engines['mtplx']['version']})"))
        if _confirm("Upgrade MTPLX to latest version?", default=False):
            try:
                install_mtplx_engine(log_cb=lambda s: print(f"   {dim(s)}"))
                print(green("   MTPLX upgraded."))
            except Exception as exc:
                print(red(f"   MTPLX upgrade failed: {exc}"))

    if not engines["pi"]["installed"]:
        if engines["npm"]["installed"]:
            if _confirm("Install the Pi coding agent (@earendil-works/pi-coding-agent)?", default=True):
                try:
                    res = install_pi_agent(log_cb=lambda s: print(f"   {dim(s)}"))
                    print(green(f"   Pi installed at {res['path']}"))
                except Exception as exc:
                    print(red(f"   Pi install failed: {exc}"))
        elif engines.get("brew", {}).get("installed"):
            if _confirm("npm not found. Install Node.js via Homebrew and install the Pi coding agent?", default=True):
                try:
                    res = install_pi_agent(auto_install_node=True, log_cb=lambda s: print(f"   {dim(s)}"))
                    print(green(f"   Node.js + Pi installed at {res['path']}"))
                except Exception as exc:
                    print(red(f"   Pi install failed: {exc}"))
        else:
            print(dim("   Skipping Pi coding agent (Node.js/npm & Homebrew not found; install Node.js later and run 'inkling-mac pi install')."))
    else:
        print(green(f"   Pi coding agent already installed: {engines['pi']['path']} ({engines['pi']['version']})"))

    # 4. Model Selection & Hugging Face Download
    print(f"\n{bold('4. Hugging Face Model Setup')}")
    model_opts: list[tuple[str, str]] = []
    if local_packs:
        model_opts.append(
            (
                f"Keep existing local models ({len(local_packs)} detected) — skip download",
                "Use your already-downloaded packs without re-downloading",
            )
        )
    for r in MODEL_RECIPES:
        rec = f" {green('[Recommended]')}" if r.recommended else ""
        model_opts.append(
            (
                f"{r.name}{rec}",
                f"{r.size_gb} GB disk | ~{r.ram_gb} GB RAM | {r.decode_tok_s} | HF: {r.hf_repo}",
            )
        )
    model_opts.append(("Custom Hugging Face repo ID", "Download any owner/repo directly from Hugging Face"))
    if not local_packs:
        model_opts.append(("Skip model download for now", "You can download anytime from the Web Control Center GUI"))

    default_m = 1
    m_choice = _choose("Select a model to download from Hugging Face:", model_opts, default_m)

    offset = 1 if local_packs else 0
    selected_profile = cfg["server"].get("default_profile", "mtplx")

    if local_packs and m_choice == 1:
        print(green("   Keeping existing local models."))
    elif offset < m_choice <= offset + len(MODEL_RECIPES):
        recipe = MODEL_RECIPES[m_choice - offset - 1]
        token = None
        if _confirm("Use a Hugging Face token (only needed for gated/private repos)?", default=False):
            token = _prompt("HF_TOKEN")
        print(f"\n   Downloading {bold(recipe.name)} from Hugging Face...")
        cancel = threading.Event()
        try:
            res = download_recipe(
                recipe.id,
                token=token,
                progress_cb=_cli_progress,
                log_cb=lambda s: print(f"\n   {dim(s)}"),
                cancel_event=cancel,
            )
            print()
            print(green(f"   Ready: {res['dest_dir']}"))
            if res.get("merge_stats"):
                ms = res["merge_stats"]
                print(
                    green(
                        f"   LoRA merged ({ms.get('merged_tensors')} tensors, "
                        f"median delta corr={ms.get('median_delta_corr')}, rel L2 err={ms.get('median_rel_l2_err')})"
                    )
                )
            selected_profile = res["profile_id"]
            cfg = load_config()
            cfg["server"]["default_profile"] = selected_profile
            save_config(cfg)
        except KeyboardInterrupt:
            cancel.set()
            print(yellow("\n   Download paused — partial .part files are kept and will resume next time."))
        except DownloadCancelled:
            print(yellow("\n   Download cancelled."))
        except Exception as exc:
            print(red(f"\n   Download failed: {exc}"))
    elif m_choice == offset + len(MODEL_RECIPES) + 1:
        repo_id = _prompt("Hugging Face repo ID (e.g. Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed)")
        token = _prompt("HF_TOKEN (leave blank for public repos)", "") or None
        try:
            info = inspect_hf_repo(repo_id, token=token)
            print(f"   Found {bold(info['repo_id'])}: {info['file_count']} files, {info['total_gb']} GB ({info['kind']})")
            pattern = _prompt("Optional filename glob filter (blank for all files)", "") or None
            if _confirm(f"Download {info['repo_id']} into {cfg['storage']['mtplx_dir']}?", default=True):
                res = download_custom_repo(
                    repo_id=info["repo_id"],
                    dest_parent=Path(cfg["storage"]["mtplx_dir"]),
                    pattern=pattern,
                    token=token,
                    progress_cb=_cli_progress,
                    log_cb=lambda s: print(f"\n   {dim(s)}"),
                )
                print()
                print(green(f"   Downloaded to {res['dest_dir']} (profile: {res['profile_id']})"))
                if res.get("profile_id"):
                    selected_profile = res["profile_id"]
        except Exception as exc:
            print(red(f"   Custom repo download failed: {exc}"))
    else:
        print(dim("   Skipped model download."))

    # 5. Pi Config Sync + macOS .app
    print(f"\n{bold('5. Integration & Desktop App')}")
    try:
        pi_sync = sync_pi_config(selected_profile, cfg)
        print(green(f"   Synced Pi config: {pi_sync['provider']}/{pi_sync['model_id']} -> {pi_sync['base_url']}"))
    except Exception as exc:
        print(yellow(f"   Could not sync Pi config: {exc}"))

    if hw["os"] == "Darwin":
        if _confirm("Install/update double-clickable macOS app (~/Applications/Inkling Mac.app)?", default=True):
            app_res = install_macos_app()
            print(green(f"   Installed: {app_res['app_path']}"))

    # 6. Final Launch Action
    launch_choice = _choose(
        "Setup complete! What would you like to do now?",
        [
            ("Open Interactive Web Control Center GUI", f"Launch http://127.0.0.1:{cfg['server']['gui_port']}/ in your browser"),
            ("Start inference server + open Control Center GUI", f"Starts '{selected_profile}' on :8089 and opens GUI"),
            ("Start inference server only", f"Runs '{selected_profile}' in background on 127.0.0.1:{cfg['server']['port']}"),
            ("Exit to shell", "Run `inkling-mac gui` or `inkling-mac start` anytime"),
        ],
        default_idx=1,
    )

    if launch_choice in (2, 3):
        try:
            print(f"\n   Starting profile '{selected_profile}' ...")
            sres = start_server(selected_profile, wait_ready=True, cfg=cfg)
            print(green(f"   Server ready at {sres['base_url']}/v1 (PID {sres['pid']})"))
        except Exception as exc:
            print(red(f"   Could not start server: {exc}"))

    if launch_choice in (1, 2) and on_launch_gui is not None:
        return int(on_launch_gui(open_browser=True, daemon=False))

    print(f"\n{bold('Useful commands:')}")
    print(f"  {teal('inkling-mac gui')}        Launch interactive Web Control Center")
    print(f"  {teal('inkling-mac start')}      Start default profile on 127.0.0.1:{cfg['server']['port']}")
    print(f"  {teal('inkling-mac run')}        Auto-start server and launch Pi coding agent")
    print(f"  {teal('inkling-mac status')}     Check running server, RAM, and storage")
    print()
    return 0
