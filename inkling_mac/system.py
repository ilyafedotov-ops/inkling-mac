"""Apple Silicon hardware, volume, port, and runtime detection utilities."""

from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

_HW_CACHE: dict[str, Any] | None = None
_VER_CACHE: dict[str, tuple[float, str]] = {}
_VER_TTL_S = 120.0


COMPETING_PORTS: tuple[tuple[int, str], ...] = (
    (8000, "mtplx (standalone)"),
    (11434, "ollama"),
    (1234, "lmstudio"),
    (8082, "mlx-vlm"),
)


def _run_cmd(args: list[str], timeout: float = 4.0) -> str:
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _cached_version(binary: str | None) -> str:
    if not binary:
        return ""
    now = time.monotonic()
    hit = _VER_CACHE.get(binary)
    if hit and (now - hit[0]) < _VER_TTL_S:
        return hit[1]
    val = _run_cmd([binary, "--version"])
    _VER_CACHE[binary] = (now, val)
    return val


def invalidate_engine_cache() -> None:
    _VER_CACHE.clear()


def get_hardware_info() -> dict[str, Any]:
    global _HW_CACHE
    if _HW_CACHE is not None:
        return dict(_HW_CACHE)
    arch = platform.machine()
    sys_name = platform.system()
    chip = "Unknown"
    ram_bytes = 0
    cpu_cores = os.cpu_count() or 0
    macos_ver = platform.mac_ver()[0] if sys_name == "Darwin" else platform.release()

    if sys_name == "Darwin":
        chip = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]) or chip
        mem_s = _run_cmd(["sysctl", "-n", "hw.memsize"])
        if mem_s.isdigit():
            ram_bytes = int(mem_s)
    else:
        chip = platform.processor() or arch

    ram_gb = round(ram_bytes / (1024**3), 1) if ram_bytes else 0.0
    # Apple Silicon defaults to ~75% wired GPU budget
    gpu_budget_gb = round(ram_gb * 0.75, 1) if ram_gb else 0.0
    is_apple_silicon = sys_name == "Darwin" and arch == "arm64"

    recommendation = "pi-adapted-fp16"
    if ram_gb and ram_gb < 32:
        recommendation = "mtplx-bare-speed"

    _HW_CACHE = {
        "os": sys_name,
        "macos_version": macos_ver,
        "arch": arch,
        "is_apple_silicon": is_apple_silicon,
        "chip": chip,
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "gpu_budget_gb": gpu_budget_gb,
        "recommended_recipe": recommendation,
    }
    return dict(_HW_CACHE)


def list_storage_volumes() -> list[dict[str, Any]]:
    """Return internal root volume and any mounted external writable volumes under /Volumes."""
    volumes: list[dict[str, Any]] = []
    seen_devs: set[int] = set()

    def _add(path: Path, label: str, external: bool) -> None:
        try:
            st = os.stat(path)
            if st.st_dev in seen_devs:
                return
            usage = shutil.disk_usage(path)
            seen_devs.add(st.st_dev)
            volumes.append(
                {
                    "path": str(path),
                    "label": label,
                    "external": external,
                    "total_gb": round(usage.total / (1024**3), 1),
                    "free_gb": round(usage.free / (1024**3), 1),
                    "used_gb": round(usage.used / (1024**3), 1),
                    "used_pct": round(100.0 * usage.used / max(usage.total, 1), 1),
                    "writable": os.access(path, os.W_OK),
                }
            )
        except OSError:
            pass

    _add(Path("/"), "Internal SSD (/)", external=False)
    vol_root = Path("/Volumes")
    if vol_root.is_dir():
        for entry in sorted(vol_root.iterdir()):
            if entry.is_symlink() or not entry.is_dir():
                continue
            if entry.name.startswith(".") or entry.name in ("Recovery", "Preboot", "VM"):
                continue
            _add(entry, entry.name, external=True)
    return volumes


def find_compatible_python() -> str | None:
    """Find a Python 3.11–3.14 interpreter suitable for creating an MTPLX virtualenv.
    MTPLX supports Python 3.11–3.14 (not 3.15+ yet)."""
    candidates = [
        "/opt/homebrew/opt/python@3.12/bin/python3.12",
        "/opt/homebrew/opt/python@3.13/bin/python3.13",
        "/opt/homebrew/opt/python@3.11/bin/python3.11",
        "/opt/homebrew/opt/python@3.14/bin/python3.14",
        "/usr/local/opt/python@3.12/bin/python3.12",
        "/usr/local/opt/python@3.13/bin/python3.13",
        shutil.which("python3.12"),
        shutil.which("python3.13"),
        shutil.which("python3.11"),
        shutil.which("python3.14"),
        shutil.which("python3"),
    ]
    for cand in candidates:
        if not cand or not os.path.isfile(cand) or not os.access(cand, os.X_OK):
            continue
        ver = _run_cmd([cand, "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"])
        if ver in ("3.11", "3.12", "3.13", "3.14"):
            return cand
    return None


def find_llama_server() -> str | None:
    """Locate a llama.cpp 2.84+ llama-server binary (LM Studio backend or PATH)."""
    home = Path.home()
    lms_backends = home / ".lmstudio" / "extensions" / "backends"
    if lms_backends.is_dir():
        matches = sorted(lms_backends.glob("llama.cpp-mac-arm64-*/llama-server"), reverse=True)
        for m in matches:
            if m.is_file() and os.access(m, os.X_OK):
                return str(m)
    w = shutil.which("llama-server")
    return w


def detect_engines(config: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    home = Path.home()
    cfg_engines = (config or {}).get("engines", {})

    def _resolve(cfg_key: str, fallbacks: list[str | None]) -> str | None:
        v = cfg_engines.get(cfg_key)
        if v and os.path.isfile(v) and os.access(v, os.X_OK):
            return v
        for fb in fallbacks:
            if fb and os.path.isfile(fb) and os.access(fb, os.X_OK):
                return fb
        return None

    mtplx_bin = _resolve(
        "mtplx",
        [str(home / ".local/share/mtplx/bin/mtplx"), shutil.which("mtplx")],
    )
    omlx_bin = _resolve(
        "omlx",
        [str(home / ".omlx/bin/omlx"), shutil.which("omlx")],
    )
    llama_bin = _resolve("llama_server", [find_llama_server()])
    pi_bin = _resolve(
        "pi",
        [str(home / ".local/bin/pi"), str(home / ".local/share/pi-inkling/bin/pi"), shutil.which("pi")],
    )
    uv_bin = shutil.which("uv") or (str(home / ".local/bin/uv") if (home / ".local/bin/uv").is_file() else None)
    npm_bin = shutil.which("npm") or next(
        (
            p
            for p in (
                "/opt/homebrew/bin/npm",
                "/usr/local/bin/npm",
                str(home / ".local/share/mise/shims/npm"),
                str(home / ".volta/bin/npm"),
            )
            if os.path.isfile(p) and os.access(p, os.X_OK)
        ),
        None,
    )
    brew_bin = shutil.which("brew") or next(
        (p for p in ("/opt/homebrew/bin/brew", "/usr/local/bin/brew") if os.path.isfile(p) and os.access(p, os.X_OK)),
        None,
    )

    mtplx_ver = _cached_version(mtplx_bin)
    pi_ver = _cached_version(pi_bin)

    return {
        "mtplx": {"installed": bool(mtplx_bin), "path": mtplx_bin, "version": mtplx_ver},
        "omlx": {"installed": bool(omlx_bin), "path": omlx_bin, "version": "installed" if omlx_bin else ""},
        "llama_server": {"installed": bool(llama_bin), "path": llama_bin, "version": "installed" if llama_bin else ""},
        "pi": {"installed": bool(pi_bin), "path": pi_bin, "version": pi_ver},
        "uv": {"installed": bool(uv_bin), "path": uv_bin},
        "npm": {"installed": bool(npm_bin), "path": npm_bin},
        "brew": {"installed": bool(brew_bin), "path": brew_bin},
        "python_mtplx": {"installed": bool(find_compatible_python()), "path": find_compatible_python()},
    }


def listener_pid_on_port(port: int) -> int | None:
    out = _run_cmd(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"])
    if out:
        first = out.splitlines()[0].strip()
        if first.isdigit():
            return int(first)
    return None


def port_is_open(host: str, port: int, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def get_competing_servers(exclude_port: int | None = None) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for port, name in COMPETING_PORTS:
        if exclude_port and port == exclude_port:
            continue
        pid = listener_pid_on_port(port)
        if pid:
            found.append({"port": port, "name": name, "pid": pid})
    return found


def get_process_metrics(pid: int) -> dict[str, Any]:
    out = _run_cmd(["ps", "-o", "rss=,etime=", "-p", str(pid)])
    if not out:
        return {"rss_gb": 0.0, "uptime": ""}
    parts = out.split()
    rss_kb = int(parts[0]) if parts and parts[0].isdigit() else 0
    etime = parts[1] if len(parts) > 1 else ""
    return {
        "rss_gb": round(rss_kb / 1048576.0, 2),
        "uptime": etime,
    }


def dir_size_gb(path: Path) -> float:
    """Fast directory size calculation (or single file size)."""
    try:
        if path.is_file():
            return round(path.stat().st_size / (1024**3), 2)
        total = 0
        for root, _, files in os.walk(path):
            for fn in files:
                try:
                    total += os.path.getsize(os.path.join(root, fn))
                except OSError:
                    pass
        return round(total / (1024**3), 2)
    except OSError:
        return 0.0
