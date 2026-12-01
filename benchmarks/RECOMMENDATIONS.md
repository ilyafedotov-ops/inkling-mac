# Inkling 2 Mini Recommendations & Operations Guide (MacBook Pro M4 Pro 48 GB)

Last updated: **2026-12-01** · Full benchmark evidence: [`REPORT-2026-12-01.md`](REPORT-2026-12-01.md).

---

## Recommended Default Stack (Best Quality + Speed for Pi)

| Component | Recommendation |
|---|---|
| **Model** | `Inkling-2-Mini-pi-adapted-FP16-MTPLX-Optimized-Quality` (`/Volumes/ExtSSD/MTPLX/Inkling-2-Mini-pi-adapted-FP16-MTPLX-Optimized-Quality`, 19 GB on disk, 18.8 GB weights in RAM) |
| **Inference Engine** | **MTPLX 2.13.3** (`~/.local/share/mtplx/bin/mtplx`) with native Inkling MTP (`--mtp --depth 3`), `--agent-rewrites on`, automatic 2,048-row flash prefill (do **not** set `--prefill-chunk-tokens 256`), and 16 GB SSD session cache |
| **Coding Harness** | **Pi** (`pi` v1.7.0, `~/.pi/agent/models.json` pointing to `http://127.0.0.1:8089/v1`, model ID `inkling-pi`, `defaultThinkingLevel: "high"`, `contextWindow: 131072`, `maxTokens: 32768`) |

### Why this combination wins
- **Preserves the Pi LoRA accurately:** The Nov 30 `pi-adapted` RL LoRA deltas (median RMS $3.1 \times 10^{-5}$) are 4× smaller than a BF16 ULP. Merging in FP16 preserves **0.9904** of the LoRA signal (14.0% relative L2 error) versus **0.7483** (69.1% error) in BF16, at the same 19 GB size.
- **Fastest end-to-end real coding:** Passed 3/3 on `more-itertools` #1257 in **122.8 s** median (**4.77× faster** than `llama.cpp Q8_0`, **2.93× faster** than stock MTPLX Bare-Speed).
- **Fits comfortably in 48 GB:** ~22.0 GB active footprint leaves room for 128k context and session prefix caching without swapping.

---

## Profile Decision Guide (When to Pick Each Option)

Switch profiles anytime using `inkling-pi start <profile>` or `inkling-pi switch <profile>`:

| Profile | Engine | Model | Decode | 7k Cold Prefill | RAM | When to use it |
|---|---|---|---:|---:|---:|---|
| **`mtplx`** *(default)* | MTPLX 2.13.3 | `pi-adapted` **FP16** Optimized-Quality | **44 tok/s** (54–63 in live Pi) | 446 tok/s | ~22 GB | **Daily driver for Pi.** Best balance of Pi LoRA fidelity, MTP decode speed, and low tool-error rate. |
| `mtplx-bf16` | MTPLX 2.13.3 | `pi-adapted` BF16 Optimized-Quality | 45.5 tok/s | 384–446 tok/s | ~22 GB | Only for A/B comparison against FP16; loses ~68% of small LoRA deltas. |
| `mtplx-bare` | MTPLX 2.13.3 | `Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed` | **52.6 tok/s** | 382+ tok/s | **18.5 GB** | **When `/Volumes/ExtSSD` is unplugged** (runs from internal SSD) or when you want lowest RAM for non-Pi chat. Uses more tokens/turns in Pi. |
| `omlx` | oMLX 0.8.4 | `pi-adapted` BF16 Optimized-Quality | 45.3 tok/s | **515 tok/s** | 20.7 GB | **Fastest cold prefill** on very large cold prompts if you prefer oMLX's paged SSD cache over FP16 LoRA precision. |
| `omlx-fp16` | oMLX 0.8.4 | `pi-adapted` FP16 Optimized-Quality | 33.8 tok/s | 517 tok/s | 23.4 GB | Not recommended (oMLX loses 25% decode speed on FP16); use `mtplx` instead. |
| `q8` | `llama.cpp 2.84.0` + DSpark | `Inkling-2-Mini-pi-adapted-Q8_0.gguf` | 21.4 tok/s | 118 tok/s | ~29 GB | **Exact unquantized-attention Q8_0 GGUF reference** when maximum GGUF fidelity matters more than latency. |
| `iq4` | `llama.cpp 2.84.0` + DSpark | `Inkling-2-Mini-IQ4_NL.gguf` + F16 LoRA | 23.1 tok/s | 117 tok/s | ~18 GB | Lower-RAM exact-LoRA GGUF fallback on `llama.cpp`. |

---

## How to Run & Manage the Server

Use the **`inkling-pi`** management CLI (`~/.local/bin/inkling-pi` -> `bin/inkling-mac`):

```bash
# 1. Start the recommended stack in the background on 127.0.0.1:8089 and wait until ready
inkling-pi start

# 2. Use Pi normally (already configured for http://127.0.0.1:8089/v1)
pi

# Or one-command auto-start + launch Pi:
inkling-pi run

# Everyday lifecycle commands:
inkling-pi status              # Running PID, active profile, served model, RAM, ExtSSD & disk status
inkling-pi test                # Quick live API + MTP decode tok/s check
inkling-pi test --pi           # Full live end-to-end Pi edit-and-verify smoke test
inkling-pi logs                # Last 60 lines of ~/Library/Logs/inkling-pi-server.log
inkling-pi logs -f             # Stream live server logs
inkling-pi switch omlx         # Stop current backend, sync Pi model ID, start oMLX 0.8.4
inkling-pi switch mtplx        # Switch back to MTPLX 2.13.3 FP16 (restores model ID inkling-pi)
inkling-pi restart             # Restart the active profile cleanly
inkling-pi stop                # Stop the :8089 server cleanly
inkling-pi profiles            # List all profiles with disk availability
inkling-pi chat                # Open MTPLX built-in web chat at http://127.0.0.1:8089/
```

For foreground execution in a dedicated terminal tab, `~/.local/bin/inkling-pi-server [mtplx|mtplx-bf16|mtplx-bare|omlx|omlx-fp16|q8|iq4]` also works directly.

**Verified lifecycle baseline (`inkling-pi test --pi` on default `mtplx`):**
- Startup: ready in 28 s (18.98 GB RSS), serving `inkling-pi` on `http://127.0.0.1:8089/v1`.
- API check: **52.53 tok/s** decode, **63.5%** MTP draft acceptance, **0.872 s** TTFT.
- Pi edit-and-verify smoke test: **14.9 s** wall time, 0 tool errors, assertions passed.
- Note: `inkling-pi status` automatically checks for competing listeners (`:8000`, `:11434`, `:1234`, `:8082`) and displays your active Pi default model and disk free space on `/` and `/Volumes/ExtSSD`.

---

## Key Operational Notes & Guardrails

1. **Keep only one local model runtime loaded at once:** M4 Pro 48 GB has ~36 GB usable GPU memory. Quit Docker Desktop (or cap its VM memory) and stop Ollama / LM Studio before running long-context Inkling sessions.
2. **External SSD vs internal SSD:** Keep all model packs and 16 GB KV session caches on `/Volumes/ExtSSD` (252 GB free). Internal `/` has ~27 GB free — do not download new packs to `~/.mtplx/models` or `~/.lmstudio/models`.
3. **Do not launch Python/MTPLX on `/Volumes/ExtSSD` via `launchctl` without TCC permission:** macOS Removable Volumes TCC blocks `launchd`-spawned Homebrew `Python.app` in `open()` on `/Volumes/ExtSSD`. Starting via `inkling-pi start` from Terminal works immediately because it inherits Terminal's Removable Volumes permission. If you ever want a LaunchAgent, first grant Removable Volumes access to `/opt/homebrew/Cellar/python@3.12/.../Python.app` in **System Settings → Privacy & Security → Files & Folders**.
4. **Do not pin `--prefill-chunk-tokens 256` on MTPLX 2.13.3:** Leaving it unpinned enables 2,048-row flash prefill automatically (faster prefill with identical memory safety).
5. **Switching between `omlx` and `mtplx`/`q8`/`iq4`:** `inkling-pi` automatically keeps `~/.pi/agent/models.json` and `~/.pi/agent/settings.json` synchronized (MTPLX and `llama.cpp` expose model ID `inkling-pi`, while oMLX exposes the directory name).

---

## Artifact Inventory

| Purpose | Path |
|---|---|
| Management CLI | `bin/inkling-mac` (symlinked at `~/.local/bin/inkling-pi`) |
| Foreground server launcher | `~/.local/bin/inkling-pi-server` |
| Repo multi-runtime helper | `bin/inkling-mac` (symlinked at `~/.local/bin/inkling`) |
| Pi agent config | `~/.pi/agent/models.json`, `~/.pi/agent/settings.json` |
| **Recommended model (FP16)** | `/Volumes/ExtSSD/MTPLX/Inkling-2-Mini-pi-adapted-FP16-MTPLX-Optimized-Quality` (19 GB) |
| BF16 sibling model | `/Volumes/ExtSSD/MTPLX/Inkling-2-Mini-pi-adapted-MTPLX-Optimized-Quality` (19 GB) |
| Unmerged base pack | `/Volumes/ExtSSD/MTPLX/Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality` (19 GB) |
| Reproducible merge scripts | `/Volumes/ExtSSD/MTPLX/merge_pi_lora_fp16.py`, `/Volumes/ExtSSD/MTPLX/merge_pi_lora_mtplx.py` |
| Nov 30 Pi LoRA | `/Volumes/ExtSSD/Inkling-Pi/lora-pi-adapted-high` (59 MB) |
| Mainline DSpark GGUF drafter | `/Volumes/ExtSSD/Inkling-Pi/dspark-Inkling-2-Mini-Q8_0-mainline.gguf` (481 MB) |
| GGUF fallbacks | `/Volumes/ExtSSD/Inkling-Pi/Inkling-2-Mini-pi-adapted-Q8_0.gguf` (26 GB), `Inkling-2-Mini-IQ4_NL.gguf` (16 GB) + `Inkling-2-Mini-pi-adapted-lora-F16.gguf` (26 MB) |
| Benchmark report & raw data | `benchmarks/REPORT-2026-12-01.md` |
