#!/usr/bin/env python3
"""Merge a PEFT attention LoRA (e.g. harness-hub/Inkling-2-Mini-pi-adapted) into an
MTPLX Inkling-2-Mini pack in exact FP16 (recommended, 0.9904 delta preservation) or BF16.

Supports:
  1. Direct in-place FP16 merge on an FP16 pack (e.g. Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality-FP16)
  2. Exact two-file BF16->FP16 merge (--base-bf16 + FP16 target pack) avoiding double rounding
  3. Direct in-place BF16 merge (--precision bf16)
  4. Optional APFS copy-on-write clone (--out-pack) before modifying weights
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import struct
import subprocess
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors import safe_open

PROJ_MAP = {
    "q_proj": "wq_du",
    "k_proj": "wk_dv",
    "v_proj": "wv_dv",
    "o_proj": "wo_ud",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def copy_pack_independent(src_dir: Path, dst_dir: Path) -> None:
    if dst_dir.exists():
        raise FileExistsError(f"Destination already exists: {dst_dir}")
    dst_dir.mkdir(parents=True, exist_ok=False)
    for item in sorted(src_dir.iterdir()):
        if item.name == ".cache":
            continue
        dst_item = dst_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst_item)
        else:
            rc = subprocess.run(["cp", "-c", str(item), str(dst_item)], capture_output=True).returncode
            if rc != 0:
                shutil.copy2(item, dst_item)


def write_sha256sums(pack_dir: Path) -> None:
    sha_lines = []
    for p in sorted(pack_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith("."):
            sha_lines.append(f"{sha256_file(p)}  {p.name}")
    (pack_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")


def _read_f32_from_raw(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported attention tensor dtype: {dtype}")


def _encode_from_f32(arr_f32: np.ndarray, target_dtype: str) -> tuple[bytes, np.ndarray]:
    if target_dtype == "F16":
        w_f16 = arr_f32.astype(np.float16)
        if not np.isfinite(w_f16).all():
            raise ValueError("Non-finite value produced during FP16 rounding")
        return w_f16.tobytes(), w_f16.astype(np.float32)
    if target_dtype == "BF16":
        m_bf16 = mx.array(arr_f32, dtype=mx.float32).astype(mx.bfloat16)
        u16 = np.array(m_bf16.view(mx.uint16), copy=False)
        rt = np.array(m_bf16.astype(mx.float32), copy=False)
        return u16.tobytes(), rt
    raise ValueError(f"Unsupported target dtype: {target_dtype}")


def _find_weight_shard(pack_dir: Path) -> Path:
    single = pack_dir / "model-00001-of-00001.safetensors"
    if single.is_file():
        return single
    candidates = sorted(p for p in pack_dir.glob("model*.safetensors") if p.name != "mtp.safetensors")
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f"Expected single safetensors weight file in {pack_dir}, found {len(candidates)}")


def merge_lora(
    pack_dir: Path,
    lora_dir: Path,
    precision: str = "fp16",
    base_bf16_pack: Path | None = None,
    display_name: str | None = None,
    adapter_repo: str = "harness-hub/Inkling-2-Mini-pi-adapted",
) -> dict:
    cfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / (r**0.5) if cfg.get("use_rslora") else alpha / r

    sf_out = _find_weight_shard(pack_dir)
    sf_src = _find_weight_shard(base_bf16_pack) if base_bf16_pack else sf_out
    expected_out_dtype = "F16" if precision == "fp16" else "BF16"

    corrs: list[float] = []
    errs: list[float] = []

    with open(sf_out, "r+b") as fo:
        ho_len = struct.unpack("<Q", fo.read(8))[0]
        ho = json.loads(fo.read(ho_len).decode("utf-8"))
        base_off_o = 8 + ho_len

        same_file = sf_src.resolve() == sf_out.resolve()
        fb = fo if same_file else open(sf_src, "rb")
        try:
            if same_file:
                hb = ho
                base_off_b = base_off_o
            else:
                hb_len = struct.unpack("<Q", fb.read(8))[0]
                hb = json.loads(fb.read(hb_len).decode("utf-8"))
                base_off_b = 8 + hb_len

            with safe_open(lora_dir / "adapter_model.safetensors", framework="numpy") as lf:
                lora_keys = set(lf.keys())
                for layer in range(24):
                    for peft_p, mtplx_p in PROJ_MAP.items():
                        ka = f"base_model.model.model.language_model.layers.{layer}.self_attn.{peft_p}.linear.lora_A.weight"
                        kb = f"base_model.model.model.language_model.layers.{layer}.self_attn.{peft_p}.linear.lora_B.weight"
                        kw = f"model.llm.layers.{layer}.attn.{mtplx_p}.weight"

                        if ka not in lora_keys or kb not in lora_keys:
                            raise KeyError(f"Missing LoRA tensors for layer {layer} {peft_p}")
                        mb = hb[kw]
                        mo = ho[kw]
                        if mo["dtype"] != expected_out_dtype:
                            raise ValueError(
                                f"Target pack tensor {kw} has dtype {mo['dtype']}, expected {expected_out_dtype}"
                            )
                        shape = tuple(mb["shape"])
                        sb, eb = mb["data_offsets"]
                        so, eo = mo["data_offsets"]
                        if (eb - sb) != (eo - so):
                            raise ValueError(f"Byte-length mismatch for {kw}")

                        fb.seek(base_off_b + sb)
                        raw_src = fb.read(eb - sb)
                        w_f32 = _read_f32_from_raw(raw_src, mb["dtype"], shape)

                        a = mx.array(lf.get_tensor(ka), dtype=mx.float32)
                        b = mx.array(lf.get_tensor(kb), dtype=mx.float32)
                        delta = np.array(mx.matmul(b, a) * scale, copy=False)
                        if delta.shape != shape:
                            raise ValueError(f"Shape mismatch for {kw}: delta {delta.shape} vs weight {shape}")

                        new_bytes, w_rt = _encode_from_f32(w_f32 + delta, expected_out_dtype)
                        d_actual = w_rt - w_f32
                        corr = float(np.corrcoef(d_actual.ravel(), delta.ravel())[0, 1])
                        rel_err = float(np.linalg.norm(d_actual - delta) / max(float(np.linalg.norm(delta)), 1e-12))
                        corrs.append(corr)
                        errs.append(rel_err)

                        fo.seek(base_off_o + so)
                        fo.write(new_bytes)
            fo.flush()
        finally:
            if not same_file:
                fb.close()

    model_sha = sha256_file(sf_out)
    mtp_path = pack_dir / "mtp.safetensors"
    mtp_sha = sha256_file(mtp_path) if mtp_path.is_file() else ""
    lora_sha = sha256_file(lora_dir / "adapter_model.safetensors")

    pm_path = pack_dir / "mtplx-pack.json"
    if pm_path.is_file():
        pm = json.loads(pm_path.read_text(encoding="utf-8"))
        prec_label = "FP16" if precision == "fp16" else "BF16"
        pm["display_name"] = display_name or f"Inkling 2 Mini pi-adapted (high) {prec_label} MTPLX Optimized Quality"
        pm["precision_variant"] = precision
        pm["lora_merged"] = {
            "adapter_repo": adapter_repo,
            "adapter_sha256": lora_sha,
            "precision": "float16" if precision == "fp16" else "bfloat16",
            "r": r,
            "lora_alpha": alpha,
            "scale": scale,
            "median_delta_corr": round(float(np.median(corrs)), 5),
            "median_rel_l2_err": round(float(np.median(errs)), 5),
            "tensors_merged": len(corrs),
            "merged_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        }
        pm.setdefault("source_weights_sha256", {})[sf_out.name] = model_sha
        if mtp_sha:
            pm["source_weights_sha256"]["mtp.safetensors"] = mtp_sha
        pm_path.write_text(json.dumps(pm, indent=2) + "\n", encoding="utf-8")

    write_sha256sums(pack_dir)

    return {
        "merged_tensors": len(corrs),
        "precision": precision,
        "median_delta_corr": round(float(np.median(corrs)), 5),
        "min_delta_corr": round(float(min(corrs)), 5),
        "median_rel_l2_err": round(float(np.median(errs)), 5),
        "model_sha256": model_sha,
        "mtp_sha256": mtp_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Merge a PEFT attention LoRA into an MTPLX Inkling-2-Mini pack (FP16 or BF16)."
    )
    parser.add_argument("--pack-dir", type=Path, required=True, help="Target MTPLX pack directory (or source if --out-pack is given)")
    parser.add_argument("--lora-dir", type=Path, required=True, help="Local directory containing adapter_config.json & adapter_model.safetensors")
    parser.add_argument("--out-pack", type=Path, default=None, help="Optional destination directory to clone --pack-dir into before merging")
    parser.add_argument("--base-bf16", type=Path, default=None, help="Optional BF16 base pack for single-round BF16->FP16 merge")
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--display-name", default=None)
    parser.add_argument("--adapter-repo", default="harness-hub/Inkling-2-Mini-pi-adapted")
    args = parser.parse_args()

    target = args.pack_dir
    if args.out_pack is not None:
        print(f"Cloning {args.pack_dir} -> {args.out_pack} ...", flush=True)
        copy_pack_independent(args.pack_dir, args.out_pack)
        target = args.out_pack

    print(f"Merging 96 {args.precision.upper()} attention projections in {target} ...", flush=True)
    summary = merge_lora(
        pack_dir=target,
        lora_dir=args.lora_dir,
        precision=args.precision,
        base_bf16_pack=args.base_bf16,
        display_name=args.display_name,
        adapter_repo=args.adapter_repo,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
