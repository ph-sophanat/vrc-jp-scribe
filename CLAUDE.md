# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Live **Japanese voice → Japanese text → VRChat chatbox** (文字起こし). A Rust desktop app captures the mic, segments speech, and POSTs each utterance to a local Python ASR service. The Rust side never loads a model.

The ASR backend is **selectable** via `model` in `config.toml`:

- **`reazonspeech`** (default) — `reazon-research/reazonspeech-nemo-v2`, a Japanese FastConformer RNN-T transducer. Transducers don't hallucinate/loop on short clips the way Whisper does (that's why this is *not* whisper-rs), but their small internal LM picks homophone kanji less reliably.
- **`kotoba-whisper`** — `kotoba-tech/kotoba-whisper-v2.0` (Whisper large-v3 distilled on ReazonSpeech). Its strong decoder LM chooses homophone kanji from context far better (e.g. 当サイト vs the transducer's トーサイト). v2.0 emits **no punctuation**, so the service restores 。、 with the `punctuators` model (the same `pcs_47lang` v2.2 uses internally — but without v2.2's pyannote speaker-diarization deps, which are pointless for a single speaker). Whisper's phantom-phrase hallucinations on near-silence are caught by a ghost-phrase filter; the upstream Silero VAD already trims silence before clips arrive. Slower than the transducer on CPU — use `device = "cuda"` for acceptable real-time latency (~1.3s vs ~5.7s for a multi-sentence clip on an RTX 3070).

This is the transcribe-only fork of `vrc-translate-typhoon` (the Thai sibling project): no translation layer, just Japanese text into the chatbox.

## Commands

```sh
cargo run --release                  # normal: GUI window + tray, auto-launches the Python ASR service
cargo run --release -- --headless    # console-only, no window/tray
cargo run --release --example post   # POST a test clip to the service (no mic needed)
cargo run --release --example vadcheck  # exercise the VAD segmenter
cargo build --release
```

The Rust crate has **no native deps** (no whisper-rs / LLVM / cmake), so it compiles in seconds.

### Python ASR service

The Rust app spawns the service itself, but you can run it standalone:

```sh
cd service
.venv\Scripts\python server.py   # optional: --port 8765 --device cpu|cuda
                                 #           --model reazonspeech|kotoba-whisper
                                 #           --save-clips DIR  (dump posted WAVs)
```

`compare.py` A/B-compares both backends on the same audio (loads both, prints transcripts side by side incl. restored punctuation) — the tool for "which backend is more correct?":

```sh
.venv\Scripts\python compare.py clips\          # all *.wav in a dir, or list files
```

To capture real utterances to compare with, run the service (or app) with `--save-clips clips`, speak, then point `compare.py` at that folder.

Recreate the venv (**Python 3.12 required** — NeMo pins numpy 1.26, no 3.14 wheel):

```sh
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu torch  # or the cu### index for CUDA
.venv\Scripts\python -m pip install -r requirements.txt
```

⚠️ Use `python -m pip`, **not** the bare `pip.exe`: this venv was copied when the repo was forked, so `service\.venv\Scripts\pip.exe` has a stale path pointing at the sibling `vrc-translate-typhoon` venv and installs into the wrong site-packages. The `python.exe` is the real one.

First run downloads model weights (~2.5GB for ReazonSpeech, ~1.5GB for kotoba-whisper, on first use of each). There are no automated tests.

## Architecture

```
cpal mic → resample 16k → Silero VAD ─(utterance WAV, HTTP)→ ASR service (Python)
                                                                  │ Japanese text   (reazonspeech | kotoba-whisper)
                                          VRChat OSC chatbox ←────┘
```

Two processes, talking over plain HTTP on `127.0.0.1:8765`. The Rust side never loads a model.

### Rust app (`src/`)

`main.rs` is the wiring: it loads `config.toml`, spawns the ASR child process (`service::ServiceCtl`), starts a status-monitor thread and the pipeline thread, then hands the **main thread to eframe** (`ui::run`) which blocks until quit. `--headless` skips the UI and runs the pipeline directly.

- **`worker.rs`** — the pipeline thread. Connects to ASR (retrying up to 15 min while the model loads — see `connect_stt`), opens OSC + mic, then loops: mic batch → resample → VAD segment → `handle()` (transcribe → dedup repeat → OSC chatbox → log). It also feeds the UI level meter and respects the mute flag *before* segmenting. Appends every utterance to `transcript_log.txt` in the working dir.
- **`vad.rs`** — `Segmenter`: streaming Silero VAD with hysteresis endpointing. Tuned via the threshold constants at the top (onset/offset/peak-prob gates, pre-roll, end-silence). The **peak-probability gate** (`MIN_PEAK_PROB`) is what rejects steady noise that crosses the low onset threshold. Set `VRC_VAD_DEBUG=1` to print a per-chunk probability trace when tuning for a specific mic.
- **`asr.rs`** — `Asr`: HTTP client. Encodes 16kHz mono f32 → 16-bit PCM WAV by hand (no crate) and POSTs to `/transcribe`.
- **`audio.rs`** — cpal capture (downmixes to mono) + a rubato streaming resampler to 16kHz.
- **`osc.rs`** — `Vrc`: sends `/chatbox/input` (VRChat hard-limits to **144 chars**, truncated by *char* not byte) and `/chatbox/typing`.
- **`service.rs`** — owns the Python child. Spawns `server.py` with `--device` and `--model` from config. Idempotent spawn (reuses an existing server on the port instead of loading a 2nd model copy — so to switch model/device you must Kill the old server first, not just relaunch). On **Windows it encloses the child in a kill-on-close Job Object** so Python can't outlive the app even on a crash/forced quit. `ServiceCtl` backs the UI's Start/Kill buttons; Kill first POSTs `/shutdown` (works on a reused/orphan server too).
- **`state.rs`** — `Shared`: worker writes, UI reads. Hot values (mute, mic level) are lock-free atomics; the richer `Snapshot` (transcript, latency, health dots, server state) sits behind a short Mutex touched once per utterance / per frame.
- **`config.rs`** — loads `config.toml` (`osc_addr`, `asr_url`, `device`, `model`), all with serde defaults. `model_label()` maps a backend id to a display name so the UI/banner reflect the running backend.
- **`ui.rs`** — egui/eframe status window + tray icon. The header line and loading status show the active backend via `model_label()` (not a hardcoded "ReazonSpeech").

### Python service (`service/server.py`)

Stdlib `ThreadingHTTPServer` only — no FastAPI/uvicorn. Loads the selected backend (`--model`) **once** at startup (plus a zero-audio warmup pass), then serializes `transcribe` calls behind a lock (neither backend is thread-safe). Two backends share one `_transcribe_file` dispatch keyed on `BACKEND`:

- **reazonspeech** — NeMo `from_pretrained`; `MODEL.transcribe([path])`.
- **kotoba-whisper** — a transformers ASR pipeline. The WAV is decoded with `soundfile` and handed in as a **raw array** (`{"raw", "sampling_rate"}`) — passing a path would make transformers shell out to **ffmpeg** (not installed). Output runs through `_is_whisper_ghost` (drop phantom phrases) then `_punctuate` (the `punctuators` `pcs_47lang` model, loaded alongside, restores 。、).

Endpoints: `GET /health` (returns `{"ready", "service": "reazonspeech-asr", "model": BACKEND}` — `service` stays `"reazonspeech-asr"` regardless of backend because the Rust monitor's health probe keys on that substring to tell this service apart from the Thai Typhoon service on the same port; `model` reports the actually-loaded backend), `POST /transcribe` (WAV body → `{"text"}`), `POST /shutdown`. `--save-clips DIR` dumps each posted WAV for later A/B-ing with `compare.py`. Forces UTF-8 on stdout/stderr because the Windows console defaults to cp1252 and would 500 on Japanese output.

## Conventions worth knowing

- `config.toml`, `service/.venv`, and `service/server.py` are located **relative to the working dir or the exe's directory** (`service::locate` walks a few parents to cover `target/debug/`). Run from the repo root, or keep that layout intact.
- The repo is **Windows-first** (Job Objects, `CREATE_NO_WINDOW`, `.venv\Scripts\`, cp1252 handling). The Job Object code is `#[cfg(windows)]`-gated.
- Health state flows worker→`Shared`→UI as colored dots; surface failures in `Snapshot.status` / `Shared::log` rather than panicking (the worker thread bails cleanly on setup errors).
- `device` (`cpu`/`cuda`) and `model` (`reazonspeech`/`kotoba-whisper`) are passed through to the Python service as `--device` / `--model`; CUDA needs CUDA torch installed in the venv. kotoba-whisper is Whisper-large and slow on CPU — prefer `device = "cuda"` for it.
- Switching `model` or `device` in `config.toml` only takes effect on a **fresh** service spawn. Because spawn reuses any server already on the port, Kill the running server (UI button / fully quit the app) before relaunching, or the old one is reused with the old settings.
- The `service` field in `/health` is a stable service *identity* (`"reazonspeech-asr"`), not the model name — don't rename it without updating the `b.contains("reazonspeech")` check in `service.rs::probe_state`, or the UI will report the server as `Foreign`.
