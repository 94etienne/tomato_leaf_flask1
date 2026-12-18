import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import settings
from huggingface_hub import snapshot_download


def main():
    target = settings.MODEL_DIR / "clip_guard"

    snapshot_download(
        repo_id="openai/clip-vit-base-patch32",
        local_dir=target,
        allow_patterns=[
            "config.json",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "pytorch_model.bin"
        ]
    )

    if not (target / "pytorch_model.bin").is_file():
        raise RuntimeError("CLIP checkpoint download failed.")

    print("CLIP checkpoint downloaded successfully.")


if __name__ == "__main__":
    main()
