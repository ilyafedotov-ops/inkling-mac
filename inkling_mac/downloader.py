"""Hugging Face Hub inspector, resumable downloader, FP16 LoRA merger, and engine installer."""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .catalog import RECIPES_BY_ID
from .config import load_config, save_config
from .system import detect_engines, find_compatible_python

HF_API_BASE = "https://huggingface.co/api/models"
HF_WEB_BASE = "https://huggingface.co"
USER_AGENT = "inkling-mac/1.0"
REPO_ROOT = Path(__file__).resolve().parent.parent


def get_hf_token(explicit: str | None = None) -> str | None:
    if explicit and explicit.strip():
        return explicit.strip()
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        t = token_file.read_text(encoding="utf-8").strip()
        if t:
            return t
    return None


def _hf_headers(token: str | None = None) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    tok = get_hf_token(token)
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def validate_repo_id(repo_id: str) -> str:
    repo_id = repo_id.strip().strip("/")
    if repo_id.startswith("https://huggingface.co/"):
        repo_id = repo_id[len("https://huggingface.co/"):].strip("/")
    if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", repo_id):
        raise ValueError(f"Invalid Hugging Face repo ID '{repo_id}' (expected owner/name)")
    return repo_id


def inspect_hf_repo(repo_id: str, revision: str = "main", token: str | None = None) -> dict[str, Any]:
    """Fetch repository metadata and file list with sizes from the Hugging Face Hub API."""
    repo_id = validate_repo_id(repo_id)
    url = f"{HF_API_BASE}/{repo_id}/revision/{urllib.parse.quote(revision, safe='')}?blobs=true"
    req = urllib.request.Request(url, headers=_hf_headers(token))
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise RuntimeError("Authentication required. Provide a Hugging Face token (HF_TOKEN).") from exc
        if exc.code == 404:
            raise RuntimeError(f"Repository '{repo_id}' not found on Hugging Face.") from exc
        raise RuntimeError(f"Hugging Face API error HTTP {exc.code}: {exc.reason}") from exc

    files = []
    total_bytes = 0
    for sib in data.get("siblings", []):
        name = sib.get("rfilename", "")
        if not name or name.startswith(".git"):
            continue
        size = int(sib.get("size") or (sib.get("lfs") or {}).get("size") or 0)
        total_bytes += size
        files.append({"path": name, "size_bytes": size, "size_mb": round(size / (1024**2), 2)})

    file_names = {f["path"] for f in files}
    kind = "mtplx" if ("mtplx-pack.json" in file_names or "mtp.safetensors" in file_names) else (
        "lora" if "adapter_model.safetensors" in file_names else (
            "gguf" if any(n.endswith(".gguf") for n in file_names) else "generic"
        )
    )

    return {
        "repo_id": repo_id,
        "revision": revision,
        "sha": data.get("sha", ""),
        "gated": bool(data.get("gated")),
        "private": bool(data.get("private")),
        "downloads": int(data.get("downloads") or 0),
        "likes": int(data.get("likes") or 0),
        "kind": kind,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024**3), 2),
        "files": files,
    }


def _select_files(
    all_files: list[dict[str, Any]],
    include_files: list[str] | tuple[str, ...] | None = None,
    pattern: str | None = None,
) -> list[dict[str, Any]]:
    if include_files:
        wanted = set(include_files)
        matched = [f for f in all_files if f["path"] in wanted]
        if not matched:
            raise FileNotFoundError(f"Requested files not found in repo: {sorted(wanted)}")
        return matched
    if pattern and pattern.strip():
        pats = [p.strip() for p in pattern.split(",") if p.strip()]
        matched = [f for f in all_files if any(fnmatch.fnmatch(f["path"], pat) for pat in pats)]
        if not matched:
            raise FileNotFoundError(f"No files matched pattern '{pattern}'")
        return matched
    # Exclude large media/preview assets (gifs/mp4) that bloat LoRA repos
    return [f for f in all_files if not f["path"].endswith((".gif", ".mp4", ".mov"))]


class DownloadCancelled(Exception):
    pass


def download_hf_files(
    repo_id: str,
    dest_dir: Path,
    include_files: list[str] | tuple[str, ...] | None = None,
    pattern: str | None = None,
    rename_map: dict[str, str] | None = None,
    revision: str = "main",
    token: str | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Resumable multi-file downloader from Hugging Face Hub with live byte progress."""
    info = inspect_hf_repo(repo_id, revision=revision, token=token)
    files = _select_files(info["files"], include_files=include_files, pattern=pattern)
    dest_dir.mkdir(parents=True, exist_ok=True)
    rename_map = rename_map or {}

    total_bytes = sum(f["size_bytes"] for f in files)
    completed_bytes = 0
    t_start = time.monotonic()
    last_emit = 0.0

    def _emit(current_file: str, idx: int, phase: str = "downloading", force: bool = False) -> None:
        nonlocal last_emit
        if not progress_cb:
            return
        now = time.monotonic()
        if not force and (now - last_emit) < 0.25:
            return
        last_emit = now
        elapsed = max(now - t_start, 0.001)
        speed_bps = completed_bytes / elapsed
        rem_bytes = max(total_bytes - completed_bytes, 0)
        eta_s = (rem_bytes / speed_bps) if speed_bps > 1024 else None
        pct = round(100.0 * completed_bytes / total_bytes, 2) if total_bytes > 0 else 100.0
        progress_cb(
            {
                "phase": phase,
                "repo_id": repo_id,
                "current_file": current_file,
                "file_index": idx,
                "file_count": len(files),
                "downloaded_bytes": completed_bytes,
                "total_bytes": total_bytes,
                "percent": min(pct, 100.0),
                "speed_mb_s": round(speed_bps / (1024**2), 2),
                "eta_s": round(eta_s, 1) if eta_s is not None else None,
            }
        )

    for idx, finfo in enumerate(files, start=1):
        if cancel_event and cancel_event.is_set():
            raise DownloadCancelled("Download cancelled by user")

        rel = finfo["path"]
        out_name = rename_map.get(rel, rel)
        target = dest_dir / out_name
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = finfo["size_bytes"]

        # Skip already-downloaded complete file
        if target.is_file() and (expected == 0 or target.stat().st_size == expected):
            completed_bytes += expected
            _emit(out_name, idx, phase="downloading", force=True)
            continue

        part = target.with_name(target.name + ".part")
        existing = part.stat().st_size if part.is_file() else 0
        if expected > 0 and existing > expected:
            part.unlink(missing_ok=True)
            existing = 0

        url = f"{HF_WEB_BASE}/{repo_id}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(rel, safe='/')}"
        headers = _hf_headers(token)
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status == 206:
                    mode = "ab"
                    completed_bytes += existing
                else:
                    mode = "wb"
                    existing = 0

                _emit(out_name, idx, phase="downloading", force=True)
                with open(part, mode) as fh:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            raise DownloadCancelled("Download cancelled by user")
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        completed_bytes += len(chunk)
                        _emit(out_name, idx, phase="downloading")
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.is_file() and expected > 0 and part.stat().st_size == expected:
                completed_bytes += expected
            else:
                raise RuntimeError(f"Failed downloading {rel}: HTTP {exc.code} {exc.reason}") from exc

        part.replace(target)
        _emit(out_name, idx, phase="downloading", force=True)

    return {
        "repo_id": repo_id,
        "dest_dir": str(dest_dir),
        "file_count": len(files),
        "total_bytes": total_bytes,
    }


def merge_pi_lora_into_pack(
    pack_dir: Path,
    lora_dir: Path,
    precision: str = "fp16",
    out_pack: Path | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run tools/merge_pi_lora.py using the MTPLX virtualenv Python (which has mlx & safetensors)."""
    cfg = load_config()
    engines = detect_engines(cfg)
    mtplx_path = engines["mtplx"]["path"]
    py_bin = str(Path(mtplx_path).parent / "python") if mtplx_path else shutil.which("python3")
    if not py_bin or not Path(py_bin).is_file():
        raise RuntimeError("MTPLX Python environment not found. Install MTPLX first before merging LoRA.")

    script = REPO_ROOT / "tools" / "merge_pi_lora.py"
    cmd = [
        py_bin,
        str(script),
        "--pack-dir",
        str(pack_dir),
        "--lora-dir",
        str(lora_dir),
        "--precision",
        precision,
    ]
    if out_pack is not None:
        cmd.extend(["--out-pack", str(out_pack)])

    if log_cb:
        log_cb(f"Running FP32->{precision.upper()} attention LoRA merge...")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line_s = line.rstrip()
        lines.append(line_s)
        if log_cb:
            log_cb(line_s)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"LoRA merge failed (exit {rc}):\n" + "\n".join(lines[-15:]))

    # Parse trailing JSON block
    joined = "\n".join(lines)
    idx = joined.rfind("{")
    if idx != -1:
        try:
            return json.loads(joined[idx:])
        except Exception:
            pass
    return {"status": "merged", "output": lines[-5:]}


def download_recipe(
    recipe_id: str,
    storage_dir: Path | None = None,
    token: str | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Download a curated model recipe from Hugging Face and perform post-processing (e.g. FP16 LoRA merge)."""
    if recipe_id not in RECIPES_BY_ID:
        raise ValueError(f"Unknown recipe '{recipe_id}'")
    recipe = RECIPES_BY_ID[recipe_id]
    cfg = load_config()

    if storage_dir is None:
        base = Path(cfg["storage"]["mtplx_dir"] if recipe.category == "mtplx" else cfg["storage"]["gguf_dir"])
    else:
        base = storage_dir

    dest_dir = base if recipe.category == "gguf" else (base / recipe.folder_name)
    if log_cb:
        log_cb(f"Preparing recipe '{recipe.name}' -> {dest_dir}")

    # Step 1: Primary Hugging Face repo
    res_main = download_hf_files(
        repo_id=recipe.hf_repo,
        dest_dir=dest_dir,
        include_files=recipe.hf_files or None,
        token=token,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )

    # Step 2: Optional extra downloads (e.g. DSpark drafter or F16 GGUF LoRA)
    for extra in recipe.extra_downloads:
        if log_cb:
            log_cb(f"Downloading companion files from {extra['repo']}...")
        download_hf_files(
            repo_id=extra["repo"],
            dest_dir=dest_dir,
            include_files=extra.get("files"),
            rename_map=extra.get("rename"),
            token=token,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )

    # Step 3: Optional LoRA download + exact FP16/BF16 merge
    merge_stats = None
    if recipe.lora_repo and recipe.merge_precision:
        lora_dir = dest_dir.parent / ".lora-cache" / recipe.lora_repo.replace("/", "--")
        if log_cb:
            log_cb(f"Downloading Pi LoRA from {recipe.lora_repo}...")
        download_hf_files(
            repo_id=recipe.lora_repo,
            dest_dir=lora_dir,
            include_files=recipe.lora_files or None,
            token=token,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
        if progress_cb:
            progress_cb(
                {
                    "phase": "merging",
                    "repo_id": recipe.lora_repo,
                    "current_file": "Merging 96 attention tensors in FP32 -> " + recipe.merge_precision.upper(),
                    "file_index": 1,
                    "file_count": 1,
                    "downloaded_bytes": res_main["total_bytes"],
                    "total_bytes": res_main["total_bytes"],
                    "percent": 99.0,
                    "speed_mb_s": 0.0,
                    "eta_s": None,
                }
            )
        merge_stats = merge_pi_lora_into_pack(
            pack_dir=dest_dir,
            lora_dir=lora_dir,
            precision=recipe.merge_precision,
            log_cb=log_cb,
        )

    # Update config so profile immediately resolves to this destination
    if recipe.category == "mtplx":
        cfg.setdefault("profiles", {}).setdefault(recipe.profile_id, {})["model_path"] = str(dest_dir)
    else:
        cfg["storage"]["gguf_dir"] = str(dest_dir)
    save_config(cfg)

    if progress_cb:
        progress_cb(
            {
                "phase": "completed",
                "repo_id": recipe.hf_repo,
                "current_file": dest_dir.name,
                "file_index": 1,
                "file_count": 1,
                "downloaded_bytes": res_main["total_bytes"],
                "total_bytes": res_main["total_bytes"],
                "percent": 100.0,
                "speed_mb_s": 0.0,
                "eta_s": 0,
            }
        )

    return {
        "recipe_id": recipe.id,
        "profile_id": recipe.profile_id,
        "dest_dir": str(dest_dir),
        "merge_stats": merge_stats,
    }


def download_custom_repo(
    repo_id: str,
    dest_parent: Path,
    pattern: str | None = None,
    register_profile: bool = True,
    token: str | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Download any Hugging Face repo into dest_parent/<owner--repo> and optionally register it."""
    repo_id = validate_repo_id(repo_id)
    folder = repo_id.replace("/", "--")
    dest_dir = dest_parent / folder
    if log_cb:
        log_cb(f"Downloading custom Hugging Face repo {repo_id} -> {dest_dir}")
    res = download_hf_files(
        repo_id=repo_id,
        dest_dir=dest_dir,
        pattern=pattern,
        token=token,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
    profile_id = None
    if register_profile:
        slug = "custom-" + re.sub(r"[^a-z0-9]+", "-", repo_id.lower()).strip("-")[:32]
        cfg = load_config()
        existing = [c for c in cfg.get("custom_models", []) if c.get("id") != slug]
        existing.append({"id": slug, "name": repo_id, "path": str(dest_dir), "engine": "mtplx"})
        cfg["custom_models"] = existing
        save_config(cfg)
        profile_id = slug
    return {**res, "profile_id": profile_id}


def install_mtplx_engine(
    venv_dir: Path | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Install or upgrade MTPLX into an isolated virtualenv (~/.local/share/mtplx)."""
    venv = venv_dir or (Path.home() / ".local" / "share" / "mtplx")
    uv = shutil.which("uv") or (str(Path.home() / ".local/bin/uv") if (Path.home() / ".local/bin/uv").is_file() else None)
    py = find_compatible_python()

    def _run(cmd: list[str]) -> None:
        if log_cb:
            log_cb("$ " + " ".join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        out_tail: list[str] = []
        for line in proc.stdout:
            s = line.rstrip()
            out_tail.append(s)
            if log_cb:
                log_cb(s)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}\n" + "\n".join(out_tail[-12:]))

    venv.parent.mkdir(parents=True, exist_ok=True)
    if uv:
        if not (venv / "bin" / "python").is_file():
            _run([uv, "venv", "--python", "3.12", str(venv)])
        _run([uv, "pip", "install", "--python", str(venv / "bin" / "python"), "-U", "mtplx"])
    else:
        if not py:
            raise RuntimeError(
                "Python 3.11–3.14 or `uv` is required to install MTPLX. "
                "Install uv (`curl -LsSf https://astral.sh/uv/install.sh | sh`) or `brew install python@3.12`."
            )
        if not (venv / "bin" / "python").is_file():
            _run([py, "-m", "venv", str(venv)])
        _run([str(venv / "bin" / "pip"), "install", "-U", "pip", "mtplx"])

    mtplx_bin = venv / "bin" / "mtplx"
    if not mtplx_bin.is_file():
        raise RuntimeError(f"MTPLX install finished but binary missing at {mtplx_bin}")

    cfg = load_config()
    cfg.setdefault("engines", {})["mtplx"] = str(mtplx_bin)
    save_config(cfg)
    return {"installed": True, "path": str(mtplx_bin)}


def _find_npm() -> str | None:
    home = Path.home()
    candidates = [
        shutil.which("npm"),
        "/opt/homebrew/bin/npm",
        "/usr/local/bin/npm",
        str(home / ".local/share/mise/shims/npm"),
        str(home / ".volta/bin/npm"),
    ]
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def _run_streamed(cmd: list[str], log_cb: Callable[[str], None] | None = None, env: dict[str, str] | None = None) -> None:
    if log_cb:
        log_cb("$ " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    assert proc.stdout is not None
    tail: list[str] = []
    for line in proc.stdout:
        s = line.rstrip()
        tail.append(s)
        if log_cb:
            log_cb(s)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}\n" + "\n".join(tail[-12:]))


def ensure_node_runtime(
    allow_install: bool = True,
    log_cb: Callable[[str], None] | None = None,
) -> str:
    """Locate npm or bootstrap Node.js via mise / Homebrew when allow_install is True."""
    npm = _find_npm()
    if npm:
        return npm
    if not allow_install:
        raise RuntimeError("npm not found. Install Node.js (e.g. 'brew install node') and retry.")

    mise = shutil.which("mise") or (str(Path.home() / ".local/bin/mise") if (Path.home() / ".local/bin/mise").is_file() else None)
    brew = shutil.which("brew") or next(
        (p for p in ("/opt/homebrew/bin/brew", "/usr/local/bin/brew") if os.path.isfile(p) and os.access(p, os.X_OK)),
        None,
    )

    if mise:
        if log_cb:
            log_cb("npm not found; installing Node.js LTS via mise...")
        _run_streamed([mise, "use", "-g", "node@lts"], log_cb=log_cb)
        npm = _find_npm()
        if npm:
            return npm
    if brew:
        if log_cb:
            log_cb("npm not found; installing Node.js via Homebrew (brew install node)...")
        _run_streamed([brew, "install", "node"], log_cb=log_cb)
        npm = _find_npm()
        if npm:
            return npm

    raise RuntimeError(
        "npm not found and neither Homebrew nor mise is available to install Node.js automatically. "
        "Install Node.js from https://nodejs.org or install Homebrew (https://brew.sh) and run 'brew install node'."
    )


def install_pi_agent(
    prefix_dir: Path | None = None,
    auto_install_node: bool = True,
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Install @earendil-works/pi-coding-agent into ~/.local/share/pi-inkling and symlink ~/.local/bin/pi."""
    npm = ensure_node_runtime(allow_install=auto_install_node, log_cb=log_cb)
    prefix = prefix_dir or (Path.home() / ".local" / "share" / "pi-inkling")
    prefix.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    npm_dir = str(Path(npm).parent)
    if npm_dir not in env.get("PATH", "").split(":"):
        env["PATH"] = npm_dir + ":" + env.get("PATH", "")

    _run_streamed(
        [npm, "install", "-g", "--prefix", str(prefix), "@earendil-works/pi-coding-agent"],
        log_cb=log_cb,
        env=env,
    )

    bin_src = prefix / "bin" / "pi"
    bin_dst = Path.home() / ".local" / "bin" / "pi"
    bin_dst.parent.mkdir(parents=True, exist_ok=True)
    if bin_src.exists():
        if bin_dst.is_symlink() or not bin_dst.exists():
            bin_dst.unlink(missing_ok=True)
            bin_dst.symlink_to(bin_src)

    cfg = load_config()
    resolved = str(bin_dst if bin_dst.exists() else bin_src)
    cfg.setdefault("engines", {})["pi"] = resolved
    save_config(cfg)
    return {"installed": True, "path": resolved, "npm": npm}
