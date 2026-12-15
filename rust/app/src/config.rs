//! Settings from the environment, with `.env` in the working directory as the fallback
//! (real environment variables win), as `server.py` reads them.

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};

pub struct Config {
    /// Folder holding the ONNX models and the OCR dictionary.
    pub model_dir: PathBuf,
    pub conf: f64,
    pub max_rows: i64,
    pub output_dir: PathBuf,
    pub api_keys: Vec<String>,
}

/// The `KEY=value` lines of a `.env` file: lines without `=` and keys starting with `#`
/// are skipped, values lose surrounding spaces and quotes.
fn parse_env_file(text: &str) -> HashMap<String, String> {
    let mut found = HashMap::new();
    for line in text.lines() {
        let Some((key, value)) = line.trim().split_once('=') else {
            continue;
        };
        if !key.starts_with('#') {
            let value = value.trim().trim_matches(['"', '\'']);
            found
                .entry(key.trim().to_owned())
                .or_insert_with(|| value.to_owned());
        }
    }
    found
}

/// `API_KEYS`: a comma-separated list, empty entries dropped.
fn parse_keys(text: &str) -> Vec<String> {
    text.split(',')
        .map(str::trim)
        .filter(|key| !key.is_empty())
        .map(str::to_owned)
        .collect()
}

impl Config {
    pub fn load() -> Result<Self> {
        let file = std::fs::read_to_string(".env")
            .map(|text| parse_env_file(&text))
            .unwrap_or_default();
        let get = |name: &str, default: &str| {
            std::env::var(name)
                .ok()
                .or_else(|| file.get(name).cloned())
                .unwrap_or_else(|| default.to_owned())
        };
        let api_keys = parse_keys(&get("API_KEYS", ""));
        if api_keys.is_empty() {
            bail!("API_KEYS env var is required (comma-separated keys)");
        }
        Ok(Self {
            model_dir: get("MODEL_PATH", "model_onnx").into(),
            conf: get("CONF", "0.25")
                .trim()
                .parse()
                .context("CONF is not a number")?,
            max_rows: get("MAX_ROWS", "2")
                .trim()
                .parse()
                .context("MAX_ROWS is not an integer")?,
            output_dir: get("OUTPUT_DIR", "outputs").into(),
            api_keys,
        })
    }

    /// Whether `key` is one of the API keys, compared without stopping at the first
    /// differing byte.
    pub fn key_is_valid(&self, key: &str) -> bool {
        let mut valid = false;
        for known in &self.api_keys {
            let (a, b) = (known.as_bytes(), key.as_bytes());
            let differs = a
                .iter()
                .zip(b)
                .fold(a.len() ^ b.len(), |acc, (x, y)| acc | usize::from(x ^ y));
            valid |= differs == 0;
        }
        valid
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_file_lines_are_parsed_as_the_original_does() {
        let found =
            parse_env_file("# note\nAPI_KEYS = \"a,b\" \n#OFF=1\nCONF=0.3\nnoequals\nCONF=9\n");
        assert_eq!(found.get("API_KEYS").map(String::as_str), Some("a,b"));
        assert_eq!(found.get("CONF").map(String::as_str), Some("0.3"));
        assert_eq!(found.len(), 2);
    }

    #[test]
    fn keys_are_split_and_trimmed() {
        assert_eq!(parse_keys(" a, b ,,c "), ["a", "b", "c"]);
        assert!(parse_keys(" , ").is_empty());
    }

    #[test]
    fn only_a_whole_key_is_valid() {
        let config = Config {
            model_dir: "m".into(),
            conf: 0.25,
            max_rows: 2,
            output_dir: "o".into(),
            api_keys: vec!["secret".into(), "other".into()],
        };
        assert!(config.key_is_valid("secret"));
        assert!(config.key_is_valid("other"));
        assert!(!config.key_is_valid("secre"));
        assert!(!config.key_is_valid("secret1"));
        assert!(!config.key_is_valid(""));
    }
}
