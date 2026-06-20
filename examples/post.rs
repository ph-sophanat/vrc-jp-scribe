// Exercises the real ASR client request path (pcm_to_wav + reqwest) without a
// mic — handy for confirming the service is up and measuring latency.
// To test real recognition, point WAV_PATH at a 16 kHz mono Japanese WAV.
// Run: cargo run --release --example post
#[path = "../src/asr.rs"]
mod asr;
use asr::Asr;

fn main() -> anyhow::Result<()> {
    let t = Asr::new("http://127.0.0.1:8765")?;

    // If a path is given as an arg, send that WAV's samples; otherwise send a
    // 2s tone (just verifies the request path + service health).
    let samples: Vec<f32> = match std::env::args().nth(1) {
        Some(_path) => {
            eprintln!("note: WAV decoding not built in here — feed real audio via the mic app.");
            return Ok(());
        }
        None => {
            let n = 32_000usize;
            (0..n)
                .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
                .collect()
        }
    };

    let start = std::time::Instant::now();
    match t.transcribe(&samples) {
        Ok(text) => println!("OK ({} ms): {text:?}", start.elapsed().as_millis()),
        Err(e) => println!("ERR: {e:#}"),
    }
    Ok(())
}
