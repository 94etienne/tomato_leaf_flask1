"""Runtime configuration for local and CPU-only Render deployment."""
import os
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

def env_float(name, default):
    value = float(os.getenv(name, str(default)))
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value

def env_int(name, default, minimum=1):
    value = int(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value

def env_bool(name, default=False):
    value = os.getenv(name, "true" if default else "false").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false.")

# Set runtime limits before importing NumPy, PyTorch or TensorFlow.
CPU_THREADS = env_int("CPU_THREADS", 1)
FORCE_CPU = env_bool("FORCE_CPU", True)
if FORCE_CPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ.setdefault(key, str(CPU_THREADS))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0")  # Transformers integration only
os.environ.setdefault("USE_TORCH", "1")

MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000
MIN_IMAGE_SIDE = 64
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

# A local, pre-fetched checkpoint is preferred over downloading during analysis.
LOCAL_CLIP_DIR = MODEL_DIR / "clip_guard"
CLIP_REPO = "openai/clip-vit-base-patch32"

CLIP_MODEL = os.getenv(
    "CLIP_MODEL",
    str(LOCAL_CLIP_DIR)
    if (LOCAL_CLIP_DIR / "config.json").is_file()
    and (
        (LOCAL_CLIP_DIR / "model.safetensors").is_file()
        or (LOCAL_CLIP_DIR / "pytorch_model.bin").is_file()
    )
    else CLIP_REPO
)

# Preserve the original experimental screening and confidence thresholds.
LEAF_MARGIN = env_float("LEAF_MARGIN", 2.0)
TOMATO_MARGIN = env_float("TOMATO_MARGIN", 0.5)
MIN_DISEASE_CONFIDENCE = env_float("MIN_DISEASE_CONFIDENCE", 0.70)
MIN_DISEASE_MARGIN = env_float("MIN_DISEASE_MARGIN", 0.15)
if not (0 <= MIN_DISEASE_CONFIDENCE <= 1 and 0 <= MIN_DISEASE_MARGIN <= 1):
    raise ValueError("Disease confidence and margin must be between zero and one.")

# True: run CLIP and the disease model in separate sequential processes.
# False: keep both lazily loaded for faster repeat predictions (more RAM).
ISOLATE_MODELS = env_bool("ISOLATE_MODELS", False)
MODEL_STAGE_TIMEOUT_SECONDS = env_int("MODEL_STAGE_TIMEOUT_SECONDS", 120)
ENABLE_GRADCAM = env_bool("ENABLE_GRADCAM", True)
HOST = os.getenv("HOST", "0.0.0.0")
PORT = env_int("PORT", 5000)
if PORT > 65535:
    raise ValueError("PORT must not exceed 65535.")
