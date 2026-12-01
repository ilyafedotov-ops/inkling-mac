"""Verified Hugging Face model catalog and runtime profile definitions for Inkling 2 Mini."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class ModelRecipe:
    id: str
    name: str
    tagline: str
    recommended: bool
    engine: str
    profile_id: str
    precision: str
    size_gb: float
    ram_gb: float
    decode_tok_s: str
    prefill_tok_s: str
    folder_name: str
    category: str  # "mtplx" | "gguf"
    hf_repo: str
    hf_files: tuple[str, ...]  # empty = download entire repo
    lora_repo: str | None = None
    lora_files: tuple[str, ...] = ()
    extra_downloads: tuple[dict[str, Any], ...] = ()
    merge_precision: str | None = None  # "fp16" | "bf16" | None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_RECIPES: tuple[ModelRecipe, ...] = (
    ModelRecipe(
        id="pi-adapted-fp16",
        name="Inkling 2 Mini Pi-Adapted (FP16 MTPLX Optimized Quality)",
        tagline="Recommended daily driver for Pi coding agent",
        recommended=True,
        engine="MTPLX 2.13+",
        profile_id="mtplx",
        precision="FP16 + NVFP4/MXFP8",
        size_gb=20.2,
        ram_gb=22.0,
        decode_tok_s="44 tok/s (54–63 live Pi)",
        prefill_tok_s="446 tok/s",
        folder_name="Inkling-2-Mini-pi-adapted-FP16-MTPLX-Optimized-Quality",
        category="mtplx",
        hf_repo="Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality-FP16",
        hf_files=(),
        lora_repo="harness-hub/Inkling-2-Mini-pi-adapted",
        lora_files=("adapter_config.json", "adapter_model.safetensors"),
        merge_precision="fp16",
        notes=(
            "Downloads the FP16 MTPLX Optimized-Quality pack (20.2 GB) and the Nov 30 Pi RL LoRA "
            "(53.5 MB), then merges all 96 attention projections in FP32->FP16 (preserving 0.9904 "
            "of the LoRA delta vs 0.7483 in BF16). 4.77x faster than llama.cpp Q8_0 on real Pi tasks."
        ),
    ),
    ModelRecipe(
        id="mtplx-bare-speed",
        name="Inkling 2 Mini Bare-Speed (MTPLX)",
        tagline="Fastest & lightest pack — fits easily on internal SSD",
        recommended=False,
        engine="MTPLX 2.13+",
        profile_id="mtplx-bare",
        precision="BF16 + NVFP4",
        size_gb=16.0,
        ram_gb=18.5,
        decode_tok_s="52.6 tok/s",
        prefill_tok_s="382 tok/s",
        folder_name="Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed",
        category="mtplx",
        hf_repo="Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
        hf_files=(),
        notes=(
            "Stock MTPLX Bare-Speed build (16 GB). Best choice for 32–48 GB Macs without an external SSD "
            "or general fast chat when Pi LoRA adaptation is not required."
        ),
    ),
    ModelRecipe(
        id="mtplx-oq-fp16",
        name="Inkling 2 Mini Optimized-Quality FP16 (Base, No LoRA)",
        tagline="High-fidelity unadapted FP16 pack (ready immediately)",
        recommended=False,
        engine="MTPLX 2.13+",
        profile_id="mtplx-base-fp16",
        precision="FP16 + NVFP4/MXFP8",
        size_gb=20.2,
        ram_gb=22.0,
        decode_tok_s="44–45 tok/s",
        prefill_tok_s="446 tok/s",
        folder_name="Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality-FP16",
        category="mtplx",
        hf_repo="Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality-FP16",
        hf_files=(),
        notes=(
            "Base Optimized-Quality FP16 pack directly from Youssofal on Hugging Face without Pi LoRA "
            "merged. You can merge the Pi LoRA later in one click."
        ),
    ),
    ModelRecipe(
        id="pi-adapted-bf16",
        name="Inkling 2 Mini Pi-Adapted (BF16 MTPLX / oMLX)",
        tagline="Compatible with both MTPLX and oMLX 0.8.4 (515 tok/s prefill)",
        recommended=False,
        engine="MTPLX / oMLX 0.8.4",
        profile_id="mtplx-bf16",
        precision="BF16 + NVFP4/MXFP8",
        size_gb=20.2,
        ram_gb=20.7,
        decode_tok_s="45.3–45.5 tok/s",
        prefill_tok_s="384–515 tok/s",
        folder_name="Inkling-2-Mini-pi-adapted-MTPLX-Optimized-Quality",
        category="mtplx",
        hf_repo="Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality",
        hf_files=(),
        lora_repo="harness-hub/Inkling-2-Mini-pi-adapted",
        lora_files=("adapter_config.json", "adapter_model.safetensors"),
        merge_precision="bf16",
        notes=(
            "BF16 sibling pack. Fastest cold prefill on oMLX 0.8.4 (515 tok/s), though BF16 rounding "
            "loses ~68% of small Pi LoRA deltas compared to FP16."
        ),
    ),
    ModelRecipe(
        id="gguf-q8-dspark",
        name="Inkling 2 Mini Pi-Adapted Q8_0 GGUF + DSpark Drafter",
        tagline="Exact Q8_0 GGUF reference for llama.cpp 2.84+",
        recommended=False,
        engine="llama.cpp 2.84+",
        profile_id="q8",
        precision="Q8_0 + Q8_0 DSpark",
        size_gb=28.3,
        ram_gb=29.0,
        decode_tok_s="21.4 tok/s",
        prefill_tok_s="118 tok/s",
        folder_name="Inkling-Pi",
        category="gguf",
        hf_repo="harness-hub/Inkling-2-Mini-pi-adapted-GGUF",
        hf_files=("Inkling-2-Mini-pi-adapted-Q8_0.gguf",),
        extra_downloads=(
            {
                "repo": "unsloth/Inkling-2-Mini-GGUF",
                "files": ["dspark-Inkling-2-Mini-Q8_0.gguf"],
                "rename": {"dspark-Inkling-2-Mini-Q8_0.gguf": "dspark-Inkling-2-Mini-Q8_0-mainline.gguf"},
            },
        ),
        notes=(
            "Reference unquantized-attention Q8_0 GGUF with Unsloth mainline DSpark drafter. "
            "Requires llama.cpp 2.84+ (e.g. LM Studio backend)."
        ),
    ),
    ModelRecipe(
        id="gguf-iq4-lora-dspark",
        name="Inkling 2 Mini IQ4 + F16 Pi LoRA + DSpark (llama.cpp)",
        tagline="Lower-RAM exact-LoRA GGUF fallback",
        recommended=False,
        engine="llama.cpp 2.84+",
        profile_id="iq4",
        precision="IQ4 + F16 LoRA",
        size_gb=16.3,
        ram_gb=18.0,
        decode_tok_s="23.1 tok/s",
        prefill_tok_s="117 tok/s",
        folder_name="Inkling-Pi",
        category="gguf",
        hf_repo="unsloth/Inkling-2-Mini-GGUF",
        hf_files=("Inkling-2-Mini-UD-IQ4_XS.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf"),
        extra_downloads=(
            {
                "repo": "harness-hub/Inkling-2-Mini-pi-adapted-GGUF",
                "files": ["Inkling-2-Mini-pi-adapted-lora-F16.gguf"],
            },
        ),
        notes=(
            "Compact GGUF base with separate F16 Pi LoRA and DSpark drafter. "
            "Useful on 32 GB Macs running llama.cpp."
        ),
    ),
)

RECIPES_BY_ID: dict[str, ModelRecipe] = {r.id: r for r in MODEL_RECIPES}


@dataclass(frozen=True)
class ProfileSpec:
    id: str
    engine: str  # "mtplx" | "omlx" | "llamacpp"
    display_name: str
    short_model: str
    model_id: str
    decode_hint: str
    prefill_hint: str
    ram_hint: str
    recommended: bool = False
    recipe_id: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PROFILES: tuple[ProfileSpec, ...] = (
    ProfileSpec(
        id="mtplx",
        engine="mtplx",
        display_name="Inkling 2 Mini Pi Adapted (MTPLX FP16)",
        short_model="pi-adapted FP16 OQ",
        model_id="inkling-pi",
        decode_hint="44 tok/s (54–63 Pi)",
        prefill_hint="446 tok/s",
        ram_hint="~22 GB",
        recommended=True,
        recipe_id="pi-adapted-fp16",
        notes="Daily driver for Pi. 0.9904 LoRA fidelity, native MTP depth 3, 16 GB SSD session cache.",
    ),
    ProfileSpec(
        id="mtplx-bare",
        engine="mtplx",
        display_name="Inkling 2 Mini Bare-Speed (MTPLX)",
        short_model="stock Bare-Speed",
        model_id="inkling-pi",
        decode_hint="52.6 tok/s",
        prefill_hint="382 tok/s",
        ram_hint="~18.5 GB",
        recipe_id="mtplx-bare-speed",
        notes="Fastest raw decode & smallest footprint. Works from internal SSD when external drive is unplugged.",
    ),
    ProfileSpec(
        id="mtplx-base-fp16",
        engine="mtplx",
        display_name="Inkling 2 Mini Base FP16 (MTPLX)",
        short_model="base FP16 OQ",
        model_id="inkling-pi",
        decode_hint="44–45 tok/s",
        prefill_hint="446 tok/s",
        ram_hint="~22 GB",
        recipe_id="mtplx-oq-fp16",
        notes="Unadapted Optimized-Quality FP16 pack directly from Hugging Face.",
    ),
    ProfileSpec(
        id="mtplx-bf16",
        engine="mtplx",
        display_name="Inkling 2 Mini Pi Adapted (MTPLX BF16)",
        short_model="pi-adapted BF16 OQ",
        model_id="inkling-pi",
        decode_hint="45.5 tok/s",
        prefill_hint="384–446 tok/s",
        ram_hint="~22 GB",
        recipe_id="pi-adapted-bf16",
        notes="BF16 sibling pack for A/B comparison against FP16.",
    ),
    ProfileSpec(
        id="omlx",
        engine="omlx",
        display_name="Inkling 2 Mini Pi Adapted (oMLX BF16)",
        short_model="pi-adapted BF16 OQ",
        model_id="Inkling-2-Mini-pi-adapted-MTPLX-Optimized-Quality",
        decode_hint="45.3 tok/s",
        prefill_hint="515 tok/s",
        ram_hint="~20.7 GB",
        recipe_id="pi-adapted-bf16",
        notes="Fastest cold prefill on oMLX 0.8.4 with paged SSD cache.",
    ),
    ProfileSpec(
        id="omlx-fp16",
        engine="omlx",
        display_name="Inkling 2 Mini Pi Adapted (oMLX FP16)",
        short_model="pi-adapted FP16 OQ",
        model_id="Inkling-2-Mini-pi-adapted-FP16-MTPLX-Optimized-Quality",
        decode_hint="33.8 tok/s",
        prefill_hint="517 tok/s",
        ram_hint="~23.4 GB",
        recipe_id="pi-adapted-fp16",
        notes="oMLX loses ~25% decode speed on FP16; prefer MTPLX for the FP16 pack.",
    ),
    ProfileSpec(
        id="q8",
        engine="llamacpp",
        display_name="Inkling 2 Mini Pi Adapted (llama.cpp Q8_0 + DSpark)",
        short_model="pi-adapted Q8_0 + DSpark",
        model_id="inkling-pi",
        decode_hint="21.4 tok/s",
        prefill_hint="118 tok/s",
        ram_hint="~29 GB",
        recipe_id="gguf-q8-dspark",
        notes="Exact unquantized-attention Q8_0 GGUF reference with mainline DSpark drafter.",
    ),
    ProfileSpec(
        id="iq4",
        engine="llamacpp",
        display_name="Inkling 2 Mini Pi Adapted (llama.cpp IQ4 + LoRA + DSpark)",
        short_model="IQ4 + F16 LoRA + DSpark",
        model_id="inkling-pi",
        decode_hint="23.1 tok/s",
        prefill_hint="117 tok/s",
        ram_hint="~18 GB",
        recipe_id="gguf-iq4-lora-dspark",
        notes="Lower-RAM GGUF fallback with separate F16 Pi LoRA.",
    ),
)

PROFILES_BY_ID: dict[str, ProfileSpec] = {p.id: p for p in PROFILES}
