# inkling-mac

One-command installer, interactive Hugging Face model setup, local inference runner, and Web Control Center GUI for **Inkling 2 Mini** (26.4B looped MoE, ~3.4B active per token) on Apple Silicon Macs, tuned for the **Pi** coding agent.

## Why This Stack

Benchmarked head-to-head on an idle MacBook Pro M4 Pro (48 GB unified memory, 128k context, `reasoning_effort=high`, seeds 41–43):

| Stack | Decode | 7k Cold Prefill | 7k Cached TTFT | RAM | LoRA Δ Fidelity | `more-itertools` #1257 |
|---|---:|---:|---:|---:|---:|---:|
| **MTPLX 2.13.3 · FP16 Pi-Adapted OQ** *(default)* | **44.0 tok/s** (54–63 live Pi) | **446 tok/s** | **0.579 s** | **22.0 GB** | **0.9904** | **122.8 s (3/3 pass, 4.77×)** |
| oMLX 0.8.4 · BF16 Pi-Adapted OQ | 45.3 tok/s | 515 tok/s | 0.724 s | 20.7 GB | 0.7483 | — |
| MTPLX 2.13.1 · Stock Bare-Speed | 52.6 tok/s | 382 tok/s | 0.500 s | 18.5 GB | n/a | 359.7 s (3/3 pass, 1.63×) |
| llama.cpp 2.84 · Q8_0 + DSpark | 21.4 tok/s | 118 tok/s | 1.518 s | ~29 GB | 1.0000 | 585.8 s (3/3 pass, 1.00×) |

**Key finding:** The Nov 30 `harness-hub/Inkling-2-Mini-pi-adapted` RL LoRA has small weight deltas (median RMS ~3.1e-5) that lose 68% of their signal when rounded to BF16. Merging the 96 attention projections in **FP32 -> FP16** preserves **0.9904** of the LoRA delta at the exact same 19 GB pack size.

Full benchmark reports and raw summary datasets:
- [`benchmarks/REPORT-2026-12-01.md`](benchmarks/REPORT-2026-12-01.md) — Full 2026-12-01 report, BF16 vs FP16 LoRA precision analysis, and per-seed coding results
- [`benchmarks/RECOMMENDATIONS.md`](benchmarks/RECOMMENDATIONS.md) — Profile decision guide and Apple Silicon operational guardrails
- [`benchmarks/data/`](benchmarks/data/) — Summary JSON/JSONL benchmark data and reproducible scripts

---

## Quick Install

Install the CLI, create the double-clickable `~/Applications/Inkling Mac.app` launcher, and launch the interactive setup wizard (with Hugging Face model downloader):

```bash
curl -fsSL https://raw.githubusercontent.com/ilyafedotov-ops/inkling-mac/main/install.sh | bash
```

Or install from a local clone:

```bash
git clone https://github.com/ilyafedotov-ops/inkling-mac.git
cd inkling-mac
./install.sh --local
```

Installer flags:
- `--no-setup` — Install CLI and macOS app without running the interactive wizard
- `--gui` — Install and immediately open the Web Control Center
- `--no-app` — Skip creating `~/Applications/Inkling Mac.app`
- `--dir <path>` — Custom installation directory (default: `~/.local/share/inkling-mac`)

---

## Interactive Web Control Center & macOS App

Launch the local management GUI at any time from Terminal, Spotlight, or `~/Applications/Inkling Mac.app`:

```bash
inkling-mac gui
```

Runs strictly on loopback (`http://127.0.0.1:8090`) using Python's standard library (zero Node or Docker build required):

- **Dashboard**: Live server status, RSS memory footprint, uptime, Apple Silicon & disk volume gauges, competing-port warnings, one-click Start / Stop / Restart / Profile Switcher, and quick links to MTPLX Web Chat & Pi.
- **Models & Hugging Face Hub**: Choose internal or external SSD storage, download curated Inkling 2 Mini packs (including automated **FP32 -> FP16 Pi-LoRA merge**), inspect and download **any custom Hugging Face repo (`owner/repo`)** with resumable `.part` downloads, live MB/s + ETA progress bars, cancel support, and optional `HF_TOKEN` for gated repos.
- **Playground & Tests**: One-click **Live API & MTP Speed Check**, **End-to-End Pi Coding Smoke Test** (edits a temp workspace and verifies assertions), and an inline quick prompt box.
- **Live Logs**: Real-time Server-Sent Events tail of `~/Library/Logs/inkling-pi-server.log` with live filtering and pause/resume.
- **Benchmarks**: Interactive view of the published M4 Pro 48 GB benchmark results.
- **Settings & Engines**: One-click MTPLX & Pi installers, Pi config sync (`~/.pi/agent/models.json` & `settings.json`), and tunable server flags (port, MTP depth, reasoning effort, context window, SSD session cache).

---

## Interactive Terminal Setup & CLI

If you prefer the terminal, run the guided setup wizard or any subcommand directly:

```bash
inkling-mac setup                         # Guided hardware check, drive picker, engine install & HF download
inkling-mac gui                           # Open Web Control Center at http://127.0.0.1:8090
inkling-mac start [PROFILE]               # Start server on 127.0.0.1:8089 (default: mtplx)
inkling-mac switch <PROFILE>              # Stop current server, sync Pi config, start <PROFILE>
inkling-mac stop                          # Stop running inference server cleanly
inkling-mac status                        # Server health, PID, RSS, Pi config, storage, competing ports
inkling-mac profiles                      # List all profiles and local readiness
inkling-mac models                        # Show detected local packs and curated HF recipes
inkling-mac download pi-adapted-fp16      # Download FP16 pack + Pi LoRA and merge automatically
inkling-mac download owner/repo           # Download any Hugging Face repo directly
inkling-mac inspect owner/repo            # Inspect HF repo files and sizes before downloading
inkling-mac test [--pi]                   # Live API/MTP speed test (+ full Pi smoke test with --pi)
inkling-mac pi install                    # Install/update Pi (auto-installs Node via Homebrew/mise if needed) & sync config
inkling-mac pi status                     # Show Pi binary version and ~/.pi/agent config
inkling-mac pi sync [PROFILE]             # Sync ~/.pi/agent/models.json & settings.json to a profile
inkling-mac pi config --thinking high --temperature 1.0 --reserve-tokens 32768
inkling-mac run                           # Auto-start server if stopped, then launch Pi
inkling-mac chat                          # Open MTPLX built-in web UI at http://127.0.0.1:8089/
inkling-mac logs [-f]                     # Show or stream server logs
inkling-mac app                           # Reinstall ~/Applications/Inkling Mac.app
```

### Curated Hugging Face Recipes

| Recipe ID | Hugging Face Source | Disk | RAM | Notes |
|---|---|---:|---:|---|
| `pi-adapted-fp16` *(default)* | `Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality-FP16` + `harness-hub/Inkling-2-Mini-pi-adapted` | 20.2 GB | ~22 GB | Recommended for Pi; auto-merges 96 attention layers in FP32 -> FP16 |
| `mtplx-bare-speed` | `Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed` | 16.0 GB | ~18.5 GB | Fastest raw decode (52.6 tok/s), fits internal SSD |
| `mtplx-oq-fp16` | `Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality-FP16` | 20.2 GB | ~22 GB | Unadapted FP16 Optimized-Quality base pack |
| `pi-adapted-bf16` | `Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality` + Pi LoRA | 20.2 GB | ~20.7 GB | Compatible with MTPLX & oMLX 0.8.4 (515 tok/s cold prefill) |
| `gguf-q8-dspark` | `harness-hub/Inkling-2-Mini-pi-adapted-GGUF` + `unsloth/Inkling-2-Mini-GGUF` | 28.3 GB | ~29 GB | Exact Q8_0 GGUF + mainline DSpark drafter for `llama.cpp 2.84+` |
| `gguf-iq4-lora-dspark` | `unsloth/Inkling-2-Mini-GGUF` + `harness-hub/Inkling-2-Mini-pi-adapted-GGUF` | 16.3 GB | ~18 GB | Compact IQ4 GGUF + F16 LoRA + DSpark drafter |

---

## Apple Silicon Operational Guardrails

1. **Run one large model at a time on 32–48 GB Macs:** Quit Docker Desktop (or cap its VM RAM) and unload models in Ollama (`:11434`) or LM Studio (`:1234`) while running MTPLX. `inkling-mac status` and the Web Control Center automatically warn if competing ports are active.
2. **Use an external SSD for 20 GB packs + 16 GB KV session cache** when internal `/` has limited headroom. Both the setup wizard and Web Control Center detect mounted `/Volumes/*` drives automatically.
3. **macOS Removable Volumes TCC:** Launch from Terminal or `Inkling Mac.app` rather than a headless `launchd` daemon when serving weights off an external drive so macOS grants Removable Volumes access cleanly.
4. **Loopback-only by default:** Both the inference endpoint (`127.0.0.1:8089`) and the Control Center (`127.0.0.1:8090`) bind strictly to `127.0.0.1`, and mutating GUI API routes reject cross-origin browser requests.

## Standalone Tools

- `tools/merge_pi_lora.py` — Standalone reproducible FP16/BF16 attention LoRA merger with SHA256 stamping
- `tools/bench.py` — Zero-dependency OpenAI streaming TTFT & decode benchmark
- `tools/eval_settings.py` — Reasoning effort & prompt quality evaluator across seeded tasks

## Credits & Upstream Projects

- [MTPLX](https://github.com/youssofal/MTPLX) — Native MTP speculative decoding on Apple Silicon
- [Youssofal MTPLX Inkling-2-Mini Packs](https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality-FP16)
- [harness-hub/Inkling-2-Mini-pi-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted) — Pi coding agent RL LoRA
- [Unsloth Inkling-2-Mini GGUF & Mainline DSpark](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
- [oMLX](https://github.com/jundot/omlx)

## License

MIT — see [`LICENSE`](LICENSE).
