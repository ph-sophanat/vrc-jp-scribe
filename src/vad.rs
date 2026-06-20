use anyhow::{anyhow, Result};
use std::collections::VecDeque;
use voice_activity_detector::VoiceActivityDetector;

const CHUNK: usize = 512; // Silero v5 chunk for 16 kHz = 32 ms
const SAMPLE_RATE: i64 = 16_000;

// --- Endpointing thresholds (hysteresis) ---------------------------------
// Onset is intentionally LOW so we don't miss quiet or soft-onset speech;
// noise that merely brushes this level is thrown away later by the peak gate.
const ONSET_THRESHOLD: f32 = 0.35;
// Once we're in speech, only drop below this lower bar to count as silence —
// keeps quiet tails / between-mora dips from chopping a word in half.
const OFFSET_THRESHOLD: f32 = 0.25;

// A segment is only emitted if at least one chunk was *confidently* voiced.
// Real speech peaks near ~0.95; steady noise (fan, hum, AC) sits ~0.3-0.6 and
// never reaches this, so it's rejected even though it crossed the low onset.
const MIN_PEAK_PROB: f32 = 0.80;

const END_SILENCE_CHUNKS: usize = 14; // ~448 ms pause ends an utterance
const MIN_SPEECH_CHUNKS: usize = 4; // ~128 ms — catch short words (はい/今), peak gate rejects clicks
const PREROLL_CHUNKS: usize = 10; // ~320 ms kept before onset so the first phoneme isn't clipped
const MAX_UTTER_SAMPLES: usize = 20 * 16_000; // hard cap 20 s

/// Streaming voice-activity segmenter. Feed 16 kHz mono samples; get back
/// complete utterances whenever you pause.
///
/// Set the env var `VRC_VAD_DEBUG=1` to print a per-chunk probability trace and
/// per-segment decision — useful for tuning the thresholds to a specific mic.
pub struct Segmenter {
    vad: VoiceActivityDetector,
    pending: Vec<f32>,
    preroll: VecDeque<f32>,
    current: Vec<f32>,
    in_speech: bool,
    silence_chunks: usize,
    speech_chunks: usize,
    peak_prob: f32,
    debug: bool,
    chunk_idx: usize,
}

impl Segmenter {
    pub fn new() -> Result<Segmenter> {
        let vad = VoiceActivityDetector::builder()
            .chunk_size(CHUNK)
            .sample_rate(SAMPLE_RATE)
            .build()
            .map_err(|e| anyhow!("building Silero VAD: {e}"))?;
        Ok(Segmenter {
            vad,
            pending: Vec::new(),
            preroll: VecDeque::new(),
            current: Vec::new(),
            in_speech: false,
            silence_chunks: 0,
            speech_chunks: 0,
            peak_prob: 0.0,
            debug: std::env::var("VRC_VAD_DEBUG").is_ok(),
            chunk_idx: 0,
        })
    }

    /// Returns any utterances that completed within this batch of samples.
    pub fn push(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        self.pending.extend_from_slice(samples);
        while self.pending.len() >= CHUNK {
            let chunk: Vec<f32> = self.pending.drain(..CHUNK).collect();
            if let Some(utt) = self.process_chunk(&chunk) {
                out.push(utt);
            }
        }
        out
    }

    fn process_chunk(&mut self, chunk: &[f32]) -> Option<Vec<f32>> {
        let prob = self.vad.predict(chunk.iter().copied());
        self.chunk_idx += 1;
        if self.debug {
            let t = self.chunk_idx as f32 * CHUNK as f32 / SAMPLE_RATE as f32;
            eprintln!(
                "  [vad] {t:6.2}s prob {prob:.2} {}",
                if self.in_speech { "SPEECH" } else { "—" }
            );
        }

        if !self.in_speech {
            // Keep a rolling pre-roll so we don't clip the first phoneme.
            for &s in chunk {
                self.preroll.push_back(s);
            }
            let cap = PREROLL_CHUNKS * CHUNK;
            while self.preroll.len() > cap {
                self.preroll.pop_front();
            }
            if prob >= ONSET_THRESHOLD {
                self.in_speech = true;
                self.current = self.preroll.drain(..).collect();
                self.current.extend_from_slice(chunk);
                self.speech_chunks = 1;
                self.silence_chunks = 0;
                self.peak_prob = prob;
            }
            None
        } else {
            self.current.extend_from_slice(chunk);
            self.peak_prob = self.peak_prob.max(prob);
            // Hysteresis: stay "in speech" until we drop below the lower bar.
            if prob >= OFFSET_THRESHOLD {
                self.speech_chunks += 1;
                self.silence_chunks = 0;
            } else {
                self.silence_chunks += 1;
            }
            if self.silence_chunks >= END_SILENCE_CHUNKS
                || self.current.len() >= MAX_UTTER_SAMPLES
            {
                self.finalize()
            } else {
                None
            }
        }
    }

    fn finalize(&mut self) -> Option<Vec<f32>> {
        // Accept only segments that were long enough AND confidently voiced —
        // duration filters clicks, the peak gate filters steady noise.
        let accept = self.speech_chunks >= MIN_SPEECH_CHUNKS && self.peak_prob >= MIN_PEAK_PROB;
        let mut utt = std::mem::take(&mut self.current);
        // Trim most of the trailing silence, keeping ~3 chunks of decay.
        if self.silence_chunks > 3 {
            let trim = (self.silence_chunks - 3) * CHUNK;
            let keep = utt.len().saturating_sub(trim);
            utt.truncate(keep);
        }
        if self.debug {
            eprintln!(
                "  [vad] finalize: speech_chunks {} peak {:.2} -> {}",
                self.speech_chunks,
                self.peak_prob,
                if accept { "ACCEPT" } else { "reject" }
            );
        }
        self.in_speech = false;
        self.silence_chunks = 0;
        self.speech_chunks = 0;
        self.peak_prob = 0.0;
        self.preroll.clear();
        self.vad.reset();

        if accept {
            Some(utt)
        } else {
            None
        }
    }
}
