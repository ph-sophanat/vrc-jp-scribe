"""A/B-compare the two ASR backends on the same audio, side by side.

Loads BOTH reazonspeech (NeMo transducer) and kotoba-whisper (Whisper) into one
process and transcribes each given WAV with both, so you can eyeball which picks
the right kanji. This is the tool to answer "which one is more correct?".

Usage:
    .venv\\Scripts\\python compare.py clip1.wav clip2.wav ...
    .venv\\Scripts\\python compare.py clips\\           # all *.wav in a folder
    .venv\\Scripts\\python compare.py --device cuda clips\\

Getting audio to test with: run the app (or server.py) with --save-clips DIR to
dump every real utterance, e.g.

    .venv\\Scripts\\python server.py --save-clips clips

then point this script at that folder. Each clip is already a 16 kHz mono WAV.
"""

import argparse
import glob
import os
import sys
import time

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

REAZON_ID = "reazon-research/reazonspeech-nemo-v2"
KOTOBA_ID = "kotoba-tech/kotoba-whisper-v2.0"


def collect_wavs(paths):
    wavs = []
    for p in paths:
        if os.path.isdir(p):
            found = sorted(glob.glob(os.path.join(p, "*.wav")))
            if not found:
                print(f"warning: no .wav files in directory: {p!r} "
                      f"(cwd={os.getcwd()})", flush=True)
            wavs.extend(found)
        elif os.path.isfile(p):
            wavs.append(p)
        else:
            print(f"warning: path not found, skipping: {p!r} "
                  f"(cwd={os.getcwd()})", flush=True)
    return wavs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="WAV files and/or directories")
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    args = ap.parse_args()

    wavs = collect_wavs(args.paths)
    if not wavs:
        print("no .wav files found", flush=True)
        sys.exit(1)

    print(f"loading {REAZON_ID} ...", flush=True)
    import nemo.collections.asr as nemo_asr

    reazon = nemo_asr.models.ASRModel.from_pretrained(REAZON_ID, map_location=args.device)
    reazon.eval()

    print(f"loading {KOTOBA_ID} ...", flush=True)
    import soundfile as sf
    import torch
    from transformers import pipeline

    kotoba = pipeline(
        "automatic-speech-recognition",
        model=KOTOBA_ID,
        torch_dtype=torch.float16 if args.device == "cuda" else torch.float32,
        device="cuda:0" if args.device == "cuda" else "cpu",
    )

    # Same punctuation restoration the server applies, so the comparison reflects
    # what actually reaches the chatbox.
    punct = None
    try:
        from punctuators.models import PunctCapSegModelONNX

        punct = PunctCapSegModelONNX.from_pretrained("pcs_47lang")
    except Exception as e:
        print(f"(punctuation disabled: {e})", flush=True)

    def punctuate(text):
        if not punct or not text:
            return text
        try:
            out = punct.infer([text])
            if out and out[0]:
                return "".join(out[0]).strip()
        except Exception:
            pass
        return text

    def t_reazon(path):
        out = reazon.transcribe([path], verbose=False)
        if not out:
            return ""
        item = out[0]
        return (item if isinstance(item, str) else getattr(item, "text", str(item))).strip()

    def t_kotoba(path):
        # Decode ourselves and pass a raw array — a path would make transformers
        # shell out to ffmpeg (not installed) to decode the WAV.
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        r = kotoba(
            {"raw": audio, "sampling_rate": sr},
            generate_kwargs={"language": "ja", "task": "transcribe"},
        )
        text = (r["text"] if isinstance(r, dict) else str(r)).strip()
        return punctuate(text)

    print(f"\ncomparing {len(wavs)} clip(s)\n" + "=" * 60, flush=True)
    for path in wavs:
        name = os.path.basename(path)
        try:
            r = t_reazon(path)
        except Exception as e:
            r = f"<error: {e}>"
        try:
            k = t_kotoba(path)
        except Exception as e:
            k = f"<error: {e}>"
        print(f"\n[{name}]", flush=True)
        print(f"  reazonspeech    : {r}", flush=True)
        print(f"  kotoba-whisper  : {k}", flush=True)
        if r == k:
            print("  → identical", flush=True)


if __name__ == "__main__":
    main()
