//! ONNX MiniLM wiring.
//!
//! Enable with `--features onnx` after exporting the model:
//!   python scripts/export_minilm_onnx.py
//!   set SEMANTIC_ONNX_MODEL=models\minilm\model.onnx
//!
//! Required files under `models/minilm/`:
//! - model.onnx
//! - tokenizer.json
//!
//! Hot path: `OnnxEmbedder` in `embed.rs` tokenizes with HuggingFace `tokenizers`,
//! runs ORT inference, mean-pools token states, L2-normalizes to 384-d.

use std::path::Path;

/// Expected layout helper used by startup checks / docs examples.
pub fn model_files_present(dir: impl AsRef<Path>) -> bool {
    let dir = dir.as_ref();
    dir.join("model.onnx").is_file() && dir.join("tokenizer.json").is_file()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn detects_missing_model_dir() {
        let tmp = std::env::temp_dir().join("semantic-cache-no-model");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        assert!(!model_files_present(&tmp));
    }
}
