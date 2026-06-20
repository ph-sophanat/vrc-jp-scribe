//! The audio → ASR → OSC pipeline, running on a background thread and
//! publishing results into `Shared` for the UI. Japanese voice in, Japanese
//! text out to the VRChat chatbox — no translation layer.

use crate::asr::Asr;
use crate::audio;
use crate::config::Config;
use crate::osc::Vrc;
use crate::state::{Health, Shared};
use crate::vad::Segmenter;
use anyhow::Result;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Run the pipeline forever (until the audio stream ends / process exits),
/// reporting status into `shared`. Component setup failures are surfaced in the
/// status line rather than panicking.
pub fn run(cfg: Config, shared: Arc<Shared>) {
    shared.update(|s| {
        s.status = "connecting to ASR service…".into();
        s.stt = Health::Connecting;
    });

    let stt = match connect_stt(&cfg.asr_url, &cfg.model, &shared) {
        Some(t) => {
            shared.update(|s| s.stt = Health::Ok);
            t
        }
        None => {
            shared.update(|s| {
                s.stt = Health::Down;
                s.status = "ASR service unreachable".into();
            });
            return;
        }
    };

    let vrc = match Vrc::new(&cfg.osc_addr) {
        Ok(v) => {
            shared.update(|s| s.osc = Health::Ok);
            v
        }
        Err(e) => {
            shared.update(|s| {
                s.osc = Health::Down;
                s.status = "OSC socket error".into();
            });
            shared.log(format!("OSC: {e}"));
            return;
        }
    };

    let (stream, rx, device_rate) = match audio::start_capture() {
        Ok(t) => {
            shared.update(|s| s.mic = Health::Ok);
            t
        }
        Err(e) => {
            shared.update(|s| {
                s.mic = Health::Down;
                s.status = "no microphone".into();
            });
            shared.log(format!("mic: {e}"));
            return;
        }
    };

    let mut resampler = match audio::StreamResampler::new(device_rate) {
        Ok(r) => r,
        Err(e) => {
            shared.update(|s| s.status = format!("resampler error: {e}"));
            return;
        }
    };
    let mut segmenter = match Segmenter::new() {
        Ok(s) => s,
        Err(e) => {
            shared.update(|s| s.status = format!("VAD error: {e}"));
            return;
        }
    };

    shared.update(|s| s.status = "listening — speak Japanese".into());
    eprintln!("Listening. Speak Japanese, see the transcript in VRChat.");

    for batch in rx {
        // Feed the level meter even while muted, so the UI still reacts to voice.
        if !batch.is_empty() {
            let sum: f32 = batch.iter().map(|x| x * x).sum();
            shared.set_mic_level((sum / batch.len() as f32).sqrt());
        }
        if shared.muted.load(Ordering::Relaxed) {
            continue;
        }

        let s16 = resampler.push(&batch);
        if s16.is_empty() {
            continue;
        }
        for utterance in segmenter.push(&s16) {
            handle(&utterance, &stt, &vrc, &shared);
        }
    }

    drop(stream);
}

/// Wait for the ASR service to come up and finish loading its model.
///
/// On a cold start we auto-launch the service, so the worker races the model
/// load (first run also downloads the weights — ~2.5GB for ReazonSpeech,
/// ~1.5GB for kotoba-whisper). `/health` returns 503 (or the connection is
/// refused) until the model is ready, both of which fail `Asr::new`; we retry on
/// a generous budget rather than giving up on the first probe.
fn connect_stt(url: &str, model: &str, shared: &Arc<Shared>) -> Option<Asr> {
    let deadline = Instant::now() + Duration::from_secs(900);
    let mut announced = false;
    loop {
        match Asr::new(url) {
            Ok(t) => return Some(t),
            Err(e) if Instant::now() < deadline => {
                if !announced {
                    let label = crate::config::model_label(model);
                    shared.update(|s| s.status = format!("loading {label} model…"));
                    announced = true;
                }
                std::thread::sleep(Duration::from_secs(1));
                let _ = &e; // retrying; detail only matters if we run out of time
            }
            Err(e) => {
                shared.log(format!("STT: {e}"));
                eprintln!("STT init error: {e}");
                return None;
            }
        }
    }
}

/// Headless entry point: run the pipeline with throwaway shared state, keeping
/// the original console-only behavior (`--headless`).
pub fn run_headless(cfg: Config) -> Result<()> {
    run(cfg, Arc::new(Shared::new()));
    Ok(())
}

fn handle(samples: &[f32], stt: &Asr, vrc: &Vrc, shared: &Arc<Shared>) {
    let secs = samples.len() as f32 / 16_000.0;
    let t_total = Instant::now();

    let _ = vrc.typing(true);

    let t_stt = Instant::now();
    let text = match stt.transcribe(samples) {
        Ok(t) => {
            shared.update(|s| s.stt = Health::Ok);
            t
        }
        Err(e) => {
            shared.update(|s| s.stt = Health::Warn);
            shared.log(format!("transcribe error: {e}"));
            eprintln!("transcribe error: {e}");
            let _ = vrc.typing(false);
            return;
        }
    };
    let stt_ms = t_stt.elapsed().as_millis() as u32;

    let text = text.trim().to_string();
    if text.is_empty() {
        let _ = vrc.typing(false);
        return;
    }

    // Drop an immediate repeat of the last line (e.g. a held vowel re-segmented).
    if text == shared.snapshot().text {
        let _ = vrc.typing(false);
        return;
    }

    eprintln!("[{:.1}s] {}", secs, text);

    let osc_ok = vrc.chatbox(&text).is_ok();
    shared.update(|s| s.osc = if osc_ok { Health::Ok } else { Health::Warn });
    let _ = vrc.typing(false);

    let total = t_total.elapsed().as_millis() as u32;
    shared.update(|s| {
        s.text = text.clone();
        s.stt_ms = stt_ms;
        s.total_ms = total;
        s.utterances += 1;
    });
    let idx = shared.snapshot().utterances;

    eprintln!("  ⏱ audio {:.1}s | transcribe {}ms | total {}ms", secs, stt_ms, total);
    append_log(&text, secs, stt_ms, idx);
}

/// Append one utterance as a readable block to `transcript_log.txt` (in the
/// working dir), for reviewing ASR quality after a live session.
fn append_log(text: &str, secs: f32, stt_ms: u32, idx: u32) {
    use std::io::Write;
    let block = format!("#{idx}  audio {secs:.1}s | stt {stt_ms}ms\nJA: {text}\n\n");
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("transcript_log.txt")
    {
        let _ = f.write_all(block.as_bytes());
    }
}
