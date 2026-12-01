"""Portable configuration management and automatic discovery of local Inkling packs."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from .catalog import PROFILES_BY_ID
from .system import detect_engines, list_storage_volumes

CONFIG_DIR = Path(os.environ.get("INKLING_MAC_CONFIG_DIR") or (Path.home() / ".config" / "inkling-mac"))
CONFIG_PATH = CONFIG_DIR / "config.json"
STATE_DIR = Path(os.environ.get("INKLING_MAC_STATE_DIR") or (Path.home() / "Library" / "Caches" / "inkling-pi"))
LOG_FILE = Path(os.environ.get("INKLING_MAC_LOG_FILE") or (Path.home() / "Library" / "Logs" / "inkling-pi-server.log"))


def default_storage_root() -> Path:
    """Prefer an existing Inkling SSD mount or largest mounted external volume (>= 40 GB free),
    otherwise fall back to ~/.local/share/inkling-mac."""
    ext_ssd = Path("/Volumes/ExtSSD")
    if (ext_ssd / "MTPLX").is_dir() or (ext_ssd / "Inkling-Pi").is_dir():
        return ext_ssd
    for vol in list_storage_volumes():
        if vol["external"] and vol["writable"] and vol["free_gb"] >= 40:
            return Path(vol["path"]) / "InklingMac"
    return Path.home() / ".local" / "share" / "inkling-mac"


def default_config() -> dict[str, Any]:
    storage = default_storage_root()
    mtplx_dir = storage / "MTPLX" if storage.name == "ExtSSD" else storage / "models" / "mtplx"
    gguf_dir = storage / "Inkling-Pi" if storage.name == "ExtSSD" else storage / "models" / "gguf"
    omlx_dir = storage / "oMLX" / "models" if (storage / "oMLX" / "models").is_dir() else storage / "models" / "omlx"
    cache_dir = (
        storage / "MTPLX" / "session-cache-fp16"
        if storage.name == "ExtSSD"
        else storage / "cache" / "mtplx-session"
    )
    return {
        "version": 1,
        "server": {
            "host": "127.0.0.1",
            "port": 8089,
            "gui_port": 8090,
            "default_profile": "mtplx",
            "mtp_depth": 3,
            "agent_rewrites": True,
            "reasoning_effort": "high",
            "context_window": 131072,
            "max_tokens": 32768,
            "ssd_session_cache": True,
            "ssd_session_cache_dir": str(cache_dir),
            "ssd_session_cache_max_size": "16G",
        },
        "storage": {
            "root": str(storage),
            "mtplx_dir": str(mtplx_dir),
            "gguf_dir": str(gguf_dir),
            "omlx_dir": str(omlx_dir),
        },
        "profiles": {},  # Optional per-profile explicit path overrides
        "custom_models": [],  # Custom downloaded/local MTPLX pack entries [{id, name, path, engine}]
        "engines": {},  # Optional explicit binary path overrides
        "pi": {
            "auto_sync": True,
            "default_thinking_level": "high",
            "reserve_tokens": 32768,
            "temperature": 1.0,
        },
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config() -> dict[str, Any]:
    cfg = default_config()
    if CONFIG_PATH.is_file():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg = _deep_merge(cfg, saved)
        except Exception:
            pass
    return cfg


def save_config(cfg: dict[str, Any]) -> dict[str, Any]:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def _search_mtplx_roots(cfg: dict[str, Any]) -> list[Path]:
    home = Path.home()
    roots: list[Path] = []
    for cand in [
        Path(cfg["storage"]["mtplx_dir"]),
        Path(cfg["storage"]["root"]) / "MTPLX",
        Path(cfg["storage"]["root"]) / "models" / "mtplx",
        Path("/Volumes/ExtSSD/MTPLX"),
        home / ".mtplx" / "models",
        home / ".local" / "share" / "inkling-mac" / "models" / "mtplx",
    ]:
        if cand not in roots:
            roots.append(cand)
    return roots


def _search_gguf_roots(cfg: dict[str, Any]) -> list[Path]:
    home = Path.home()
    roots: list[Path] = []
    for cand in [
        Path(cfg["storage"]["gguf_dir"]),
        Path(cfg["storage"]["root"]) / "Inkling-Pi",
        Path(cfg["storage"]["root"]) / "models" / "gguf",
        Path("/Volumes/ExtSSD/Inkling-Pi"),
        home / ".local" / "share" / "inkling-mac" / "models" / "gguf",
    ]:
        if cand not in roots:
            roots.append(cand)
    return roots


def _search_omlx_roots(cfg: dict[str, Any]) -> list[Path]:
    roots: list[Path] = []
    for cand in [
        Path(cfg["storage"]["omlx_dir"]),
        Path("/Volumes/ExtSSD/oMLX/models"),
        Path(cfg["storage"]["mtplx_dir"]),
    ]:
        if cand not in roots:
            roots.append(cand)
    return roots


def _find_dir_in(roots: list[Path], names: list[str]) -> Path | None:
    for root in roots:
        if not root.is_dir():
            continue
        for name in names:
            p = root / name
            if p.is_dir() and ((p / "config.json").is_file() or (p / "mtplx-pack.json").is_file() or any(p.glob("*.safetensors"))):
                return p
    return None


def _find_file_in(roots: list[Path], names: list[str]) -> Path | None:
    for root in roots:
        if not root.is_dir():
            continue
        for name in names:
            p = root / name
            if p.is_file():
                return p
    return None


def resolve_profile_paths(profile_id: str, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve the model/adapter/drafter paths and readiness status for a profile."""
    cfg = cfg or load_config()
    overrides = cfg.get("profiles", {}).get(profile_id, {})
    mtplx_roots = _search_mtplx_roots(cfg)
    gguf_roots = _search_gguf_roots(cfg)
    omlx_roots = _search_omlx_roots(cfg)
    engines = detect_engines(cfg)

    def _override_path(key: str) -> Path | None:
        v = overrides.get(key)
        if v:
            p = Path(v).expanduser()
            if p.exists():
                return p
        return None

    # Check custom models first
    for cm in cfg.get("custom_models", []):
        if cm.get("id") == profile_id:
            p = Path(cm["path"]).expanduser()
            eng = cm.get("engine", "mtplx")
            eng_ok = engines.get(eng, {}).get("installed", False)
            ready = p.exists() and eng_ok
            return {
                "profile_id": profile_id,
                "engine": eng,
                "model_path": str(p) if p.exists() else None,
                "ready": ready,
                "engine_installed": eng_ok,
                "missing": ([] if p.exists() else [f"model path: {p}"]) + ([] if eng_ok else [f"engine: {eng}"]),
            }

    if profile_id == "mtplx":
        p = _override_path("model_path") or _find_dir_in(
            mtplx_roots,
            ["Inkling-2-Mini-pi-adapted-FP16-MTPLX-Optimized-Quality"],
        )
        eng_ok = engines["mtplx"]["installed"]
        return {
            "profile_id": profile_id,
            "engine": "mtplx",
            "model_path": str(p) if p else None,
            "ready": bool(p and eng_ok),
            "engine_installed": eng_ok,
            "missing": ([] if p else ["FP16 pi-adapted pack"]) + ([] if eng_ok else ["mtplx binary"]),
        }

    if profile_id == "mtplx-bf16":
        p = _override_path("model_path") or _find_dir_in(
            mtplx_roots,
            ["Inkling-2-Mini-pi-adapted-MTPLX-Optimized-Quality"],
        )
        eng_ok = engines["mtplx"]["installed"]
        return {
            "profile_id": profile_id,
            "engine": "mtplx",
            "model_path": str(p) if p else None,
            "ready": bool(p and eng_ok),
            "engine_installed": eng_ok,
            "missing": ([] if p else ["BF16 pi-adapted pack"]) + ([] if eng_ok else ["mtplx binary"]),
        }

    if profile_id == "mtplx-base-fp16":
        p = _override_path("model_path") or _find_dir_in(
            mtplx_roots,
            [
                "Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality-FP16",
                "Inkling-2-Mini-MTPLX-Optimized-Quality-FP16",
            ],
        )
        eng_ok = engines["mtplx"]["installed"]
        return {
            "profile_id": profile_id,
            "engine": "mtplx",
            "model_path": str(p) if p else None,
            "ready": bool(p and eng_ok),
            "engine_installed": eng_ok,
            "missing": ([] if p else ["Base FP16 OQ pack"]) + ([] if eng_ok else ["mtplx binary"]),
        }

    if profile_id == "mtplx-bare":
        p = _override_path("model_path") or _find_dir_in(
            mtplx_roots,
            ["Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed", "Inkling-2-Mini-MTPLX-Bare-Speed"],
        )
        eng_ok = engines["mtplx"]["installed"]
        return {
            "profile_id": profile_id,
            "engine": "mtplx",
            "model_path": str(p) if p else None,
            "ready": bool(p and eng_ok),
            "engine_installed": eng_ok,
            "missing": ([] if p else ["Bare-Speed pack"]) + ([] if eng_ok else ["mtplx binary"]),
        }

    if profile_id in ("omlx", "omlx-fp16"):
        target_name = (
            "Inkling-2-Mini-pi-adapted-FP16-MTPLX-Optimized-Quality"
            if profile_id == "omlx-fp16"
            else "Inkling-2-Mini-pi-adapted-MTPLX-Optimized-Quality"
        )
        p = _override_path("model_path") or _find_dir_in(omlx_roots, [target_name])
        eng_ok = engines["omlx"]["installed"]
        return {
            "profile_id": profile_id,
            "engine": "omlx",
            "model_path": str(p) if p else None,
            "model_dir": str(p.parent) if p else None,
            "ready": bool(p and eng_ok),
            "engine_installed": eng_ok,
            "missing": ([] if p else [f"oMLX model: {target_name}"]) + ([] if eng_ok else ["omlx binary"]),
        }

    if profile_id == "q8":
        m = _override_path("model_path") or _find_file_in(gguf_roots, ["Inkling-2-Mini-pi-adapted-Q8_0.gguf"])
        d = _override_path("dspark_path") or _find_file_in(
            gguf_roots, ["dspark-Inkling-2-Mini-Q8_0-mainline.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf"]
        )
        eng_ok = engines["llama_server"]["installed"]
        missing = []
        if not m:
            missing.append("Q8_0 GGUF")
        if not d:
            missing.append("DSpark drafter GGUF")
        if not eng_ok:
            missing.append("llama-server 2.84+")
        return {
            "profile_id": profile_id,
            "engine": "llamacpp",
            "model_path": str(m) if m else None,
            "dspark_path": str(d) if d else None,
            "ready": bool(m and d and eng_ok),
            "engine_installed": eng_ok,
            "missing": missing,
        }

    if profile_id == "iq4":
        m = _override_path("model_path") or _find_file_in(
            gguf_roots, ["Inkling-2-Mini-IQ4_NL.gguf", "Inkling-2-Mini-UD-IQ4_XS.gguf"]
        )
        lora = _override_path("lora_path") or _find_file_in(gguf_roots, ["Inkling-2-Mini-pi-adapted-lora-F16.gguf"])
        d = _override_path("dspark_path") or _find_file_in(
            gguf_roots, ["dspark-Inkling-2-Mini-Q8_0-mainline.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf"]
        )
        eng_ok = engines["llama_server"]["installed"]
        missing = []
        if not m:
            missing.append("IQ4 GGUF")
        if not lora:
            missing.append("F16 Pi LoRA GGUF")
        if not d:
            missing.append("DSpark drafter GGUF")
        if not eng_ok:
            missing.append("llama-server 2.84+")
        return {
            "profile_id": profile_id,
            "engine": "llamacpp",
            "model_path": str(m) if m else None,
            "lora_path": str(lora) if lora else None,
            "dspark_path": str(d) if d else None,
            "ready": bool(m and lora and d and eng_ok),
            "engine_installed": eng_ok,
            "missing": missing,
        }

    raise ValueError(f"Unknown profile: {profile_id}")


def scan_local_packs(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Discover all local MTPLX packs and GGUF files across configured and standard paths."""
    cfg = cfg or load_config()
    found: list[dict[str, Any]] = []
    seen: set[str] = set()

    for root in _search_mtplx_roots(cfg):
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            resolved = str(entry.resolve())
            if resolved in seen:
                continue
            pack_json = entry / "mtplx-pack.json"
            if not pack_json.is_file() and not any(entry.glob("*.safetensors")):
                continue
            seen.add(resolved)
            meta: dict[str, Any] = {}
            if pack_json.is_file():
                try:
                    meta = json.loads(pack_json.read_text(encoding="utf-8"))
                except Exception:
                    pass
            lora_info = meta.get("lora_merged") or {}
            # Fast size via top-level files
            size_bytes = sum(f.stat().st_size for f in entry.iterdir() if f.is_file())
            found.append(
                {
                    "name": entry.name,
                    "display_name": meta.get("display_name") or entry.name,
                    "path": str(entry),
                    "kind": "mtplx",
                    "precision": meta.get("precision_variant") or ("fp16" if "FP16" in entry.name else "bf16"),
                    "lora_merged": bool(lora_info),
                    "lora_corr": lora_info.get("median_delta_corr"),
                    "mergeable": (entry / "model-00001-of-00001.safetensors").is_file() and not bool(lora_info),
                    "size_gb": round(size_bytes / (1024**3), 2),
                }
            )

    for root in _search_gguf_roots(cfg):
        if not root.is_dir():
            continue
        for entry in sorted(root.glob("*.gguf")):
            resolved = str(entry.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            found.append(
                {
                    "name": entry.name,
                    "display_name": entry.name,
                    "path": str(entry),
                    "kind": "gguf",
                    "precision": "gguf",
                    "lora_merged": "pi-adapted" in entry.name and "lora" not in entry.name.lower(),
                    "lora_corr": None,
                    "size_gb": round(entry.stat().st_size / (1024**3), 2),
                }
            )

    return found


def list_all_profiles(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    cfg = cfg or load_config()
    out: list[dict[str, Any]] = []
    for spec in PROFILES_BY_ID.values():
        res = resolve_profile_paths(spec.id, cfg)
        row = spec.to_dict()
        row.update(
            {
                "ready": res["ready"],
                "engine_installed": res["engine_installed"],
                "model_path": res.get("model_path"),
                "missing": res.get("missing", []),
            }
        )
        out.append(row)
    for cm in cfg.get("custom_models", []):
        res = resolve_profile_paths(cm["id"], cfg)
        out.append(
            {
                "id": cm["id"],
                "engine": cm.get("engine", "mtplx"),
                "display_name": cm.get("name", cm["id"]),
                "short_model": Path(cm["path"]).name,
                "model_id": "inkling-pi",
                "decode_hint": "custom",
                "prefill_hint": "custom",
                "ram_hint": "varies",
                "recommended": False,
                "recipe_id": None,
                "notes": f"Custom local model at {cm['path']}",
                "ready": res["ready"],
                "engine_installed": res["engine_installed"],
                "model_path": res.get("model_path"),
                "missing": res.get("missing", []),
                "custom": True,
            }
        )
    return out
