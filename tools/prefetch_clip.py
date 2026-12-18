"""Optional build-time download: no PyTorch or TensorFlow model is loaded."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import settings
from huggingface_hub import snapshot_download

def main():
    reference = settings.CLIP_MODEL
    if Path(reference).is_dir():
        print("Using existing local CLIP checkpoint:", reference)
        return
    if reference != settings.CLIP_REPO:
        # A custom model reference should resolve through the standard HF cache.
        # Do not overwrite the default model's local directory with another model.
        snapshot_download(repo_id=reference, allow_patterns=["*.json", "*.txt", "*.safetensors"])
        print("Custom CLIP model downloaded to Hugging Face cache.")
        return
    target = settings.LOCAL_CLIP_DIR
    snapshot_download(
        repo_id=reference, local_dir=target,
        allow_patterns=["config.json", "preprocessor_config.json",
                        "tokenizer.json", "tokenizer_config.json",
                        "special_tokens_map.json", "vocab.json", "merges.txt",
                        "model.safetensors"],
    )
    if not (target / "model.safetensors").is_file():
        raise RuntimeError("Expected CLIP safetensors checkpoint was not downloaded.")
    print("Local CLIP checkpoint ready:", target)

if __name__ == "__main__":
    main()
