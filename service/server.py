"""Tiny local Japanese ASR service for vrc-jp-scribe.

Loads a Japanese ASR model ONCE at startup, then transcribes each posted
utterance. The Rust app POSTs a 16 kHz mono WAV to /transcribe and gets back
{"text": "..."}. Stdlib HTTP only — no FastAPI/uvicorn dependency.

Two interchangeable backends, selected with --model:

  reazonspeech    reazon-research/reazonspeech-nemo-v2  (default)
                  FastConformer RNN-T transducer. Doesn't hallucinate / loop
                  on short clips the way Whisper does, but its small internal
                  LM picks homophone kanji less reliably.

  kotoba-whisper  kotoba-tech/kotoba-whisper-v2.0
                  Whisper large-v3 distilled on ReazonSpeech. Its strong
                  decoder LM chooses kanji from context far better, at the cost
                  of Whisper's tendency to hallucinate phantom phrases on
                  near-silence/noise — mitigated here by (a) the Rust-side
                  Silero VAD trimming silence before clips ever arrive and
                  (b) the ghost-phrase filter below.

Run:  .venv\\Scripts\\python server.py
        [--model reazonspeech|kotoba-whisper] [--device cpu|cuda] [--port 8765]
        [--save-clips DIR]   # dump every posted WAV (for A/B-ing with compare.py)
"""

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# The Windows console defaults to cp1252, which can't encode Japanese — printing
# a transcript would raise UnicodeEncodeError and 500 the request. Force UTF-8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

MODEL = None
BACKEND = None  # "reazonspeech" | "kotoba-whisper" — set in load_model()
PUNCT = None  # punctuation-restoration model, loaded for the kotoba-whisper backend
LOCK = threading.Lock()  # neither backend is guaranteed thread-safe; serialize
SAVE_CLIPS_DIR = None  # set from --save-clips

MODEL_IDS = {
    "reazonspeech": "reazon-research/reazonspeech-nemo-v2",
    "kotoba-whisper": "kotoba-tech/kotoba-whisper-v2.0",
}

# Whisper-family models reliably hallucinate these stock phrases on silence or
# steady noise (YouTube-subtitle artifacts baked into the training data). Our
# VAD already drops silence, but a borderline clip can still trigger one — so we
# blank an utterance that is *only* a known ghost. Compared after stripping
# trailing 、。!? so punctuation variants all match.
_WHISPER_GHOSTS = {
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "最後までご視聴いただきありがとうございます",
    "チャンネル登録お願いします",
    "チャンネル登録よろしくお願いします",
    "おやすみなさい",
    "ありがとうございました",
    "次の動画でお会いしましょう",
}


def load_model(device: str, backend: str):
    global MODEL, BACKEND
    BACKEND = backend
    model_id = MODEL_IDS[backend]
    t = time.time()
    print(f"loading {model_id} [{backend}] on {device} "
          f"(first run downloads model weights) ...", flush=True)

    if backend == "reazonspeech":
        import nemo.collections.asr as nemo_asr

        MODEL = nemo_asr.models.ASRModel.from_pretrained(model_id, map_location=device)
        MODEL.eval()
    elif backend == "kotoba-whisper":
        import torch
        from transformers import pipeline

        torch_dtype = torch.float16 if device == "cuda" else torch.float32
        torch_device = "cuda:0" if device == "cuda" else "cpu"
        MODEL = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            torch_dtype=torch_dtype,
            device=torch_device,
        )
        # v2.0 emits no punctuation. Restore 。、 with the same multilingual
        # punctuation model kotoba-whisper-v2.2 uses internally (punctuators'
        # pcs_47lang) — but without v2.2's pyannote diarization / gated weights.
        _load_punct()
    else:
        raise ValueError(f"unknown backend: {backend!r}")

    # Warm the graph so the first real utterance isn't slow.
    try:
        import numpy as np
        import soundfile as sf

        warm = os.path.join(tempfile.gettempdir(), "asr_warm.wav")
        sf.write(warm, np.zeros(16000, dtype="float32"), 16000)
        _transcribe_file(warm)
        os.unlink(warm)
    except Exception as e:
        print(f"  (warmup skipped: {e})", flush=True)
    print(f"model ready in {time.time() - t:.1f}s", flush=True)


def _load_punct():
    global PUNCT
    try:
        from punctuators.models import PunctCapSegModelONNX

        PUNCT = PunctCapSegModelONNX.from_pretrained("pcs_47lang")
        print("  punctuation model (pcs_47lang) loaded", flush=True)
    except Exception as e:
        # Degrade gracefully: kotoba still works, just without restored 。、
        print(f"  (punctuation disabled — install punctuators: {e})", flush=True)
        PUNCT = None


def _punctuate(text: str) -> str:
    if not PUNCT or not text:
        return text
    try:
        # infer() returns one list of segmented, punctuated sentences per input.
        # Japanese sentences join with no separator.
        out = PUNCT.infer([text])
        if out and out[0]:
            return "".join(out[0]).strip()
    except Exception as e:
        print(f"  (punctuate failed: {e})", flush=True)
    return text


def _clean_ja(t: str) -> str:
    return t.strip()


def _is_whisper_ghost(text: str) -> bool:
    stripped = text.strip().rstrip("、。.!?！？")
    return stripped in _WHISPER_GHOSTS


def _transcribe_file(path: str) -> str:
    if BACKEND == "reazonspeech":
        out = MODEL.transcribe([path], verbose=False)
        if not out:
            return ""
        item = out[0]
        # NeMo returns list[str] or list[Hypothesis] depending on version.
        text = item if isinstance(item, str) else getattr(item, "text", str(item))
        return _clean_ja(text)

    # kotoba-whisper: short-form (clips are already VAD-trimmed), forced ja.
    # Decode the WAV ourselves and hand the pipeline a raw array — passing a path
    # would make transformers shell out to ffmpeg (not installed) to decode it.
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    result = MODEL(
        {"raw": audio, "sampling_rate": sr},
        generate_kwargs={"language": "ja", "task": "transcribe"},
    )
    text = _clean_ja(result["text"] if isinstance(result, dict) else str(result))
    if _is_whisper_ghost(text):
        print(f"  (dropped whisper ghost: {text!r})", flush=True)
        return ""
    return _punctuate(text)


def _save_clip(data: bytes):
    if not SAVE_CLIPS_DIR:
        return
    try:
        os.makedirs(SAVE_CLIPS_DIR, exist_ok=True)
        name = f"clip_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.wav"
        with open(os.path.join(SAVE_CLIPS_DIR, name), "wb") as f:
            f.write(data)
    except Exception as e:
        print(f"  (save-clip failed: {e})", flush=True)


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            # `service` stays "reazonspeech-asr" regardless of backend — it
            # identifies *this app's* ASR service (vs. the Thai Typhoon service
            # on the same port), which is what the Rust client's health probe
            # keys on. `model` reports the actually-loaded backend.
            self._json(
                200 if MODEL is not None else 503,
                {
                    "ready": MODEL is not None,
                    "service": "reazonspeech-asr",
                    "model": BACKEND,
                },
            )
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/shutdown":
            self._handle_shutdown()
            return
        if self.path != "/transcribe":
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(length)
        _save_clip(data)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        try:
            tmp.write(data)
            tmp.close()
            t = time.time()
            with LOCK:
                text = _transcribe_file(tmp.name)
            print(f"  transcribe {int((time.time() - t) * 1000)}ms -> {text!r}", flush=True)
            self._json(200, {"text": text})
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._json(500, {"error": f"{type(e).__name__}: {e}"})
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    def _handle_shutdown(self):
        # Let the UI's "Kill server" stop even a service it didn't spawn (one it
        # reused, or an orphan). Reply first, then exit from a side thread so the
        # response actually flushes before the process dies.
        self._json(200, {"stopping": True})
        print("shutdown requested — exiting", flush=True)

        def _bye():
            time.sleep(0.2)
            os._exit(0)

        threading.Thread(target=_bye, daemon=True).start()

    def log_message(self, *_):  # silence default per-request logging
        pass


def main():
    global SAVE_CLIPS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    ap.add_argument(
        "--model",
        default="reazonspeech",
        choices=sorted(MODEL_IDS),
        help="ASR backend: reazonspeech (transducer) | kotoba-whisper",
    )
    ap.add_argument(
        "--save-clips",
        metavar="DIR",
        default=None,
        help="write every posted WAV here (to A/B with compare.py)",
    )
    args = ap.parse_args()
    SAVE_CLIPS_DIR = args.save_clips

    load_model(args.device, args.model)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"listening on http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
        sys.exit(0)


if __name__ == "__main__":
    main()
