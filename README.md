# vrc-jp-scribe — 日本語 文字起こし

Live **Japanese voice → Japanese text → VRChat chatbox**, using
**ReazonSpeech** (`reazon-research/reazonspeech-nemo-v2`, a Japanese-specialized
FastConformer RNN-T transducer). Transducers don't hallucinate/loop on short
clips the way Whisper does, so short sentences stay accurate — the same reason
the Thai sibling project uses Typhoon instead of Whisper.

This is the transcribe-only fork of `vrc-translate-typhoon`: no translation
layer, just clean Japanese text into the chatbox.

## Quick start

Needs **Rust 1.85+**, **Python 3.12**, and VRChat open with **OSC enabled**.

```sh
git clone https://github.com/ph-sophanat/vrc-jp-scribe
cd vrc-jp-scribe

# One-time: create the ASR service venv (downloads the model on first run)
cd service
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv\Scripts\python -m pip install -r requirements.txt
cd ..

# Run — auto-launches the ASR service and opens the status window
cargo run --release
```

Then speak Japanese — it appears in the VRChat chatbox. For CUDA/GPU, set
`device = "cuda"` in `config.toml` and install the CUDA build of torch instead.
Full details below.

## Architecture

```
cpal mic → resample 16k → Silero VAD ─(utterance WAV, HTTP)→ ReazonSpeech service (Python)
                                                                  │ Japanese text
                                          VRChat OSC chatbox ←────┘
```

The Rust app has **no whisper-rs** — STT is the local Python service it POSTs to.

## Requirements

| | |
|---|---|
| **OS** | Windows 10/11. Windows-first (system-tray icon, kill-on-close Job Object, cp1252 console handling); not tested on Linux/macOS. |
| **VRChat** | Running, with **OSC enabled** (Action Menu → Options → OSC → Enabled). |
| **Build toolchain** | [Rust](https://rustup.rs) **1.85+** (2024 edition). The crate has **no native deps** (no whisper-rs / LLVM / cmake), so it compiles in seconds. |
| **ASR service** | **Python 3.12** — NeMo pins numpy 1.26, which has no 3.14 wheel. Deps installed from `service/requirements.txt` into `service/.venv`. |
| **Disk** | First run downloads model weights: **~2.5 GB** (ReazonSpeech) or **~1.5 GB** (kotoba-whisper), cached under your HuggingFace home. |
| **RAM** | ~4 GB free for the loaded model. |
| **GPU** *(optional)* | NVIDIA GPU + CUDA build of torch in the venv for real-time latency (`device = "cuda"`). CPU works but is slower (~5.7 s vs ~1.3 s for a multi-sentence clip on an RTX 3070 with kotoba-whisper). |
| **Network** | Internet for the one-time model download only — capture, ASR, and OSC then run fully local/offline. |

**ASR backend** is selectable via `model` in `config.toml`:

- **`reazonspeech`** — `reazon-research/reazonspeech-nemo-v2`, a FastConformer RNN-T transducer. Robust and never hallucinates on short clips, but picks homophone kanji less reliably.
- **`kotoba-whisper`** — `kotoba-tech/kotoba-whisper-v2.0` (Whisper large-v3 distilled on ReazonSpeech). Chooses kanji from context far better; phantom-phrase hallucinations are filtered server-side. Slower on CPU — prefer `device = "cuda"`.

## Run (one step)

With VRChat open + OSC enabled:

```
cd C:\dev\vrc-jp-scribe
cargo run --release
```

The app **auto-launches the Python ASR service itself** (and stops it on exit),
so there's no second terminal. A small status window opens:

- **Health dots** — Mic / ASR / VRChat.
- **Input level meter** + a big **Mute** toggle.
- **Latest transcript** — the Japanese it heard, with latency.
- **System-tray icon** — right-click for Show/Hide · Toggle mute · Quit.
  Closing the window (✕) hides it to the tray; use **Quit** to actually exit.

On a cold start the window shows *“loading ReazonSpeech model…”* (first run
downloads ~2.5GB), then *“listening — speak Japanese.”* If a service is already
running on port 8765 it's reused instead of starting a second copy.

**Headless** (console-only, no window/tray): `cargo run --release -- --headless`

## Config (`config.toml`)

```toml
osc_addr = "127.0.0.1:9000"          # VRChat OSC listener
asr_url  = "http://127.0.0.1:8765"   # local ASR service
device   = "cpu"                      # "cpu" or "cuda" (NVIDIA + CUDA torch)
model    = "reazonspeech"             # "reazonspeech" or "kotoba-whisper"
```

## Setup notes

- The service needs **Python 3.12** (NeMo pins numpy 1.26, which has no 3.14 wheel).
  Venv lives at `service/.venv`. Recreate with:
  `py -3.12 -m venv .venv; .venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cpu torch; .venv\Scripts\pip install -r requirements.txt`
- GPU: set `device = "cuda"` in `config.toml` once CUDA torch is installed in the
  venv (ReazonSpeech is 619M, so CPU latency is higher than Typhoon's — measure
  and switch to CUDA if it feels laggy in VRChat).
- Quick service check (no mic): `cargo run --release --example post`
