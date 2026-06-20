// Feed a WAV file through the REAL Silero Segmenter (src/vad.rs) to see how it
// splits the audio, and transcribe each segment via the ASR service. Lets us
// judge over/under-segmentation on real audio without a mic.
//
// Run (service must be up):  cargo run --release --example vadcheck -- path.wav
#[path = "../src/asr.rs"]
mod asr;
#[path = "../src/vad.rs"]
mod vad;
use asr::Asr;
use vad::Segmenter;

fn read_wav_mono16(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read wav");
    // Find the "data" chunk.
    let pos = bytes
        .windows(4)
        .position(|w| w == b"data")
        .expect("no data chunk");
    let data_start = pos + 8; // skip "data" + 4-byte size
    let pcm = &bytes[data_start..];
    pcm.chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect()
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| r"C:\dev\vrc-jp-scribe\service\vad_test.wav".into());
    let mut samples = read_wav_mono16(&path);
    eprintln!("loaded {:.2}s ({} samples) from {path}", samples.len() as f32 / 16000.0, samples.len());
    // Append 700 ms of silence so the final utterance gets endpointed (mic would
    // keep streaming silence; a file just stops mid-speech otherwise).
    samples.extend(std::iter::repeat(0.0).take(16000 * 7 / 10));

    let asr = Asr::new("http://127.0.0.1:8765")?;
    let mut seg = Segmenter::new()?;

    // Feed in 100 ms batches to mimic live streaming.
    const BATCH: usize = 1600;
    let mut fed = 0usize;
    let mut idx = 0;
    let mut total_speech = 0usize;
    for batch in samples.chunks(BATCH) {
        fed += batch.len();
        for utt in seg.push(batch) {
            idx += 1;
            let dur = utt.len() as f32 / 16000.0;
            let end_t = fed as f32 / 16000.0;
            total_speech += utt.len();
            let text = asr.transcribe(&utt).unwrap_or_else(|e| format!("<err: {e}>"));
            println!("#{idx}  ~ends {end_t:5.2}s  dur {dur:4.2}s  | {text}");
        }
    }
    println!("\n{idx} segment(s), {:.2}s of speech total", total_speech as f32 / 16000.0);
    Ok(())
}
