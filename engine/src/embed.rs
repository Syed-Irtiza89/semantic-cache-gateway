//! Embedding backends: deterministic hash (dev/tests) and ONNX MiniLM (prod).

use anyhow::{bail, Result};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::distance::l2_normalize;

#[cfg(feature = "onnx")]
use anyhow::Context;

pub const EMBED_DIM: usize = 384;
#[cfg(feature = "onnx")]
const MAX_SEQ_LEN: usize = 128;

pub trait Embedder: Send + Sync {
    fn embed(&self, text: &str) -> Result<Vec<f32>>;
    fn dim(&self) -> usize {
        EMBED_DIM
    }
    fn name(&self) -> &'static str;
}

/// Fast deterministic 384-d embedder for tests and offline demos.
/// Uses SHA-256 expanded into a projected bag-of-tokens space so semantically
/// similar short paraphrases that share tokens land closer than unrelated text.
pub struct HashEmbedder;

impl HashEmbedder {
    pub fn new() -> Self {
        Self
    }
}

impl Default for HashEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

impl Embedder for HashEmbedder {
    fn name(&self) -> &'static str {
        "hash-minilm-dim"
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut v = vec![0.0f32; EMBED_DIM];
        let normalized = text.to_lowercase();
        for token in normalized.split(|c: char| !c.is_alphanumeric()) {
            if token.is_empty() {
                continue;
            }
            let mut hasher = Sha256::new();
            hasher.update(token.as_bytes());
            let digest = hasher.finalize();
            for (i, chunk) in digest.chunks(4).enumerate() {
                if chunk.len() < 4 {
                    break;
                }
                let idx = ((digest[i % digest.len()] as usize)
                    .wrapping_mul(31)
                    .wrapping_add(i * 17))
                    % EMBED_DIM;
                let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let val = (bits as f32 / u32::MAX as f32) * 2.0 - 1.0;
                v[idx] += val;
                v[(idx + 1) % EMBED_DIM] += val * 0.25;
                v[(idx + EMBED_DIM - 1) % EMBED_DIM] += val * 0.25;
            }
        }
        let bytes = normalized.as_bytes();
        for w in bytes.windows(3) {
            let mut hasher = Sha256::new();
            hasher.update(w);
            let digest = hasher.finalize();
            let idx = (digest[0] as usize | ((digest[1] as usize) << 8)) % EMBED_DIM;
            let sign = if digest[2] & 1 == 0 { 1.0 } else { -1.0 };
            v[idx] += 0.15 * sign;
        }
        l2_normalize(&mut v);
        Ok(v)
    }
}

/// ONNX Runtime MiniLM encoder.
///
/// Expected layout next to `model.onnx`:
/// - `tokenizer.json` (HuggingFace tokenizers format)
pub struct OnnxEmbedder {
    model_path: String,
    #[cfg(feature = "onnx")]
    session: std::sync::Mutex<ort::session::Session>,
    #[cfg(feature = "onnx")]
    tokenizer: tokenizers::Tokenizer,
    #[cfg(not(feature = "onnx"))]
    _fallback: HashEmbedder,
}

impl OnnxEmbedder {
    pub fn try_new(model_path: impl AsRef<Path>) -> Result<Self> {
        let path = model_path.as_ref();
        if !path.exists() {
            bail!("ONNX model not found at {}", path.display());
        }
        #[cfg(feature = "onnx")]
        {
            let tokenizer_path = path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("tokenizer.json");
            let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path).map_err(|e| {
                anyhow::anyhow!(
                    "failed to load tokenizer at {}: {e}",
                    tokenizer_path.display()
                )
            })?;
            let session = ort::session::Session::builder()?
                .commit_from_file(path)
                .with_context(|| format!("load ONNX model {}", path.display()))?;
            tracing::info!(
                model = %path.display(),
                tokenizer = %tokenizer_path.display(),
                "ONNX MiniLM session ready"
            );
            Ok(Self {
                model_path: path.display().to_string(),
                session: std::sync::Mutex::new(session),
                tokenizer,
            })
        }
        #[cfg(not(feature = "onnx"))]
        {
            tracing::warn!(
                path = %path.display(),
                "onnx feature disabled — using hash projection (build with --features onnx)"
            );
            Ok(Self {
                model_path: path.display().to_string(),
                _fallback: HashEmbedder::new(),
            })
        }
    }

    #[cfg(feature = "onnx")]
    fn embed_onnx(&self, text: &str) -> Result<Vec<f32>> {
        use ort::value::Tensor;

        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        let mut ids: Vec<i64> = encoding.get_ids().iter().map(|&x| x as i64).collect();
        let mut mask: Vec<i64> = encoding
            .get_attention_mask()
            .iter()
            .map(|&x| x as i64)
            .collect();
        if ids.len() > MAX_SEQ_LEN {
            ids.truncate(MAX_SEQ_LEN);
            mask.truncate(MAX_SEQ_LEN);
        }
        let seq = ids.len();
        let type_ids = vec![0i64; seq];

        let mut session = self
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("onnx session lock poisoned"))?;

        let outputs = {
            let ids_t = Tensor::from_array(([1usize, seq], ids.clone()))?;
            let mask_t = Tensor::from_array(([1usize, seq], mask.clone()))?;
            let type_t = Tensor::from_array(([1usize, seq], type_ids))?;
            match session.run(ort::inputs![
                "input_ids" => ids_t,
                "attention_mask" => mask_t,
                "token_type_ids" => type_t,
            ]) {
                Ok(o) => o,
                Err(_) => {
                    let ids_t = Tensor::from_array(([1usize, seq], ids))?;
                    let mask_t = Tensor::from_array(([1usize, seq], mask.clone()))?;
                    session
                        .run(ort::inputs![
                            "input_ids" => ids_t,
                            "attention_mask" => mask_t,
                        ])
                        .with_context(|| format!("onnx run {}", self.model_path))?
                }
            }
        };

        let (_shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .context("extract embedding tensor")?;
        let hidden = if data.len() == EMBED_DIM {
            data.to_vec()
        } else if data.len() >= seq * EMBED_DIM {
            let mut acc = vec![0.0f32; EMBED_DIM];
            let mut count = 0.0f32;
            for (t, &m) in mask.iter().enumerate() {
                if m == 0 {
                    continue;
                }
                let off = t * EMBED_DIM;
                for d in 0..EMBED_DIM {
                    acc[d] += data[off + d];
                }
                count += 1.0;
            }
            if count > 0.0 {
                for x in &mut acc {
                    *x /= count;
                }
            }
            acc
        } else {
            bail!(
                "unexpected ONNX output length {} (seq={seq}, dim={EMBED_DIM})",
                data.len()
            );
        };
        let mut v = hidden;
        if v.len() != EMBED_DIM {
            v.resize(EMBED_DIM, 0.0);
        }
        l2_normalize(&mut v);
        Ok(v)
    }
}

impl Embedder for OnnxEmbedder {
    fn name(&self) -> &'static str {
        "onnx-minilm"
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        #[cfg(feature = "onnx")]
        {
            self.embed_onnx(text)
        }
        #[cfg(not(feature = "onnx"))]
        {
            let _ = &self.model_path;
            self._fallback.embed(text)
        }
    }
}

/// Select embedder: ONNX if `SEMANTIC_ONNX_MODEL` points at a file, else hash.
pub fn default_embedder() -> Arc<dyn Embedder> {
    if let Ok(path) = std::env::var("SEMANTIC_ONNX_MODEL") {
        match OnnxEmbedder::try_new(PathBuf::from(&path)) {
            Ok(e) => {
                tracing::info!(path = %path, backend = e.name(), "embedder ready");
                return Arc::new(e);
            }
            Err(err) => {
                tracing::warn!(%err, "falling back to HashEmbedder");
            }
        }
    }
    tracing::info!(backend = "hash-minilm-dim", "embedder ready");
    Arc::new(HashEmbedder::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similar_queries_closer_than_unrelated() {
        let e = HashEmbedder::new();
        let a = e.embed("How do I reset my password?").unwrap();
        let b = e.embed("Steps to change lost password").unwrap();
        let c = e.embed("What is the weather in Paris today").unwrap();
        let sim_ab = crate::distance::cosine_unit(&a, &b);
        let sim_ac = crate::distance::cosine_unit(&a, &c);
        assert!(
            sim_ab > sim_ac,
            "paraphrase sim {sim_ab} should exceed unrelated {sim_ac}"
        );
    }
}
