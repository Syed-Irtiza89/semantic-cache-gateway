# Export all-MiniLM-L6-v2 to ONNX for the Rust engine (`--features onnx`).
# Requires: pip install optimum[onnxruntime] transformers
#
# Usage:
#   python scripts/export_minilm_onnx.py
#   set SEMANTIC_ONNX_MODEL=models\minilm\model.onnx

from pathlib import Path

def main():
    out = Path("models/minilm")
    out.mkdir(parents=True, exist_ok=True)
    try:
        from optimum.onnxruntime import ORTModelForFeatureExtraction
        from transformers import AutoTokenizer
    except ImportError as e:
        raise SystemExit(
            "Install: pip install 'optimum[onnxruntime]' transformers\n" + str(e)
        )

    model_id = "sentence-transformers/all-MiniLM-L6-v2"
    print(f"Exporting {model_id} -> {out}")
    model = ORTModelForFeatureExtraction.from_pretrained(model_id, export=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    # Normalize filename expected by engine
    onnx_files = list(out.glob("*.onnx"))
    if onnx_files and not (out / "model.onnx").exists():
        onnx_files[0].replace(out / "model.onnx")
    print("Done. Set SEMANTIC_ONNX_MODEL to", out / "model.onnx")

if __name__ == "__main__":
    main()
