use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
pub struct Config {
    /// VRChat OSC endpoint (default VRChat listener).
    #[serde(default = "default_osc")]
    pub osc_addr: String,
    /// Base URL of the local Japanese ASR service (service/server.py).
    #[serde(default = "default_asr_url")]
    pub asr_url: String,
    /// Inference device for the ASR service: "cpu" or "cuda".
    #[serde(default = "default_device")]
    pub device: String,
    /// ASR backend the service loads: "reazonspeech" or "kotoba-whisper".
    #[serde(default = "default_model")]
    pub model: String,
}

fn default_asr_url() -> String {
    "http://127.0.0.1:8765".into()
}
fn default_osc() -> String {
    "127.0.0.1:9000".into()
}
fn default_device() -> String {
    "cpu".into()
}
fn default_model() -> String {
    "reazonspeech".into()
}

/// Human-facing display name for an ASR backend id (config `model`). Used in the
/// UI header, the headless banner, and the loading status so they reflect the
/// backend that's actually running rather than a hardcoded one.
pub fn model_label(model: &str) -> &str {
    match model {
        "reazonspeech" => "ReazonSpeech",
        "kotoba-whisper" => "Kotoba-Whisper",
        other => other,
    }
}

impl Config {
    pub fn load(path: impl AsRef<Path>) -> Result<Config> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading config {}", path.display()))?;
        let cfg: Config = toml::from_str(&text).context("parsing config.toml")?;
        Ok(cfg)
    }
}
