# vrc-jp-scribe — 日本語 文字起こし

Live **Japanese voice → Japanese text → VRChat chatbox**, using
**ReazonSpeech** (`reazon-research/reazonspeech-nemo-v2`, a Japanese-specialized
FastConformer RNN-T transducer). Transducers don't hallucinate/loop on short
clips the way Whisper does, so short sentences stay accurate — the same reason
the Thai sibling project uses Typhoon instead of Whisper.

This is the transcribe-only fork of `vrc-translate-typhoon`: no translation
layer, just clean Japanese text into the chatbox.

## Architecture

```
cpal mic → resample 16k → Silero VAD ─(utterance WAV, HTTP)→ ReazonSpeech service (Python)
                                                                  │ Japanese text
                                          VRChat OSC chatbox ←────┘
```

The Rust app has **no whisper-rs** — STT is the local Python service it POSTs to.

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
osc_addr = "127.0.0.1:9000"        # VRChat OSC listener
asr_url  = "http://127.0.0.1:8765" # local ASR service
device   = "cpu"                    # "cpu" or "cuda" (RTX with CUDA torch)
```

## Setup notes

- The service needs **Python 3.12** (NeMo pins numpy 1.26, which has no 3.14 wheel).
  Venv lives at `service/.venv`. Recreate with:
  `py -3.12 -m venv .venv; .venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cpu torch; .venv\Scripts\pip install -r requirements.txt`
- GPU: set `device = "cuda"` in `config.toml` once CUDA torch is installed in the
  venv (ReazonSpeech is 619M, so CPU latency is higher than Typhoon's — measure
  and switch to CUDA if it feels laggy in VRChat).
- Quick service check (no mic): `cargo run --release --example post`
