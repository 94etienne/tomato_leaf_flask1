"""The validation and inference layers are kept independent of Flask for testing."""
from __future__ import annotations

import base64
import io
import json
import logging
import subprocess
import sys
import time
from contextlib import redirect_stdout
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import settings  # Must precede numerical libraries: sets CPU limits.

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# All uploaded data remains local. These flags affect Transformers only,
# preventing its TensorFlow integration while the disease model uses TensorFlow.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
Image.MAX_IMAGE_PIXELS = settings.MAX_PIXELS
logger = logging.getLogger(__name__)

class RejectedInput(Exception):
    """Input not suitable for a disease diagnosis."""
    def __init__(self, code, message, status=422):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status

class ModelUnavailable(Exception):
    """A required model could not be loaded or run. Fail closed."""

@dataclass(frozen=True)
class ScreenResult:
    accepted: bool
    leaf_margin: float
    tomato_margin: float

def decode_image(data: bytes) -> Image.Image:
    """Validate by decoding contents, never trust filenames or MIME types."""
    if not data:
        raise RejectedInput("empty_file", "Please choose a non-empty image.", 400)
    if len(data) > settings.MAX_FILE_BYTES:
        raise RejectedInput("file_too_large", "Choose an image smaller than 8 MB.", 413)
    try:
        with Image.open(io.BytesIO(data)) as src:
            if src.format not in settings.ALLOWED_FORMATS:
                raise RejectedInput("unsupported_format", "Use a JPG, PNG or WebP image.", 415)
            if src.width * src.height > settings.MAX_PIXELS:
                raise RejectedInput("image_too_large", "Image resolution is too large. Use a smaller photograph.", 413)
            if getattr(src, "n_frames", 1) != 1:
                raise RejectedInput("animated_image", "Upload one still photograph, not an animation.", 415)
            if min(src.size) < settings.MIN_IMAGE_SIDE:
                raise RejectedInput("image_too_small", "Choose a clearer image at least 64 × 64 pixels.")
            src.verify()
        # Reopen after verify(), apply EXIF orientation and match training RGB conversion.
        with Image.open(io.BytesIO(data)) as src:
            img = ImageOps.exif_transpose(src).convert("RGB")
            img.load()
    except RejectedInput:
        raise
    except Image.DecompressionBombError as exc:
        raise RejectedInput("image_too_large", "Image resolution is too large.", 413) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise RejectedInput("invalid_image", "This file is not a readable photograph. No diagnosis was made.", 415) from exc
    thumbnail = np.asarray(img.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    # A constant field contains no visible leaf structure; avoid rejecting by color
    # alone because brown/yellow diseased leaves may be valid.
    if float(thumbnail.std(axis=(0, 1)).mean()) < 3.0:
        raise RejectedInput("blank_image", "This image is blank or nearly uniform. Upload a clear tomato leaf photograph.")
    return img

# Two independent semantic comparisons over one CLIP image/text inference.
# These are explicit positive and negative hypotheses, not calibrated probabilities.
TOMATO_PROMPTS = (
    "a close-up photo of a tomato plant leaf with serrated lobed leaflets",
    "a tomato leaf photographed on a plain background",
    "a diseased tomato plant leaf with brown or yellow spots",
    "a healthy green tomato plant leaf",
)
OTHER_LEAF_PROMPTS = (
    "a potato plant leaf",
    "a pepper plant leaf",
    "an eggplant leaf",
    "a cucumber leaf",
    "a squash or pumpkin leaf",
    "a bean plant leaf",
    "a grape vine leaf",
    "a maple tree leaf",
    "an apple tree leaf",
    "a strawberry plant leaf",
    "a palm leaf or fern",
    "a grass blade or maize leaf",
    "a houseplant or ornamental plant leaf",
)
NON_LEAF_PROMPTS = (
    "a tomato fruit or other vegetable",
    "a person or face",
    "a dog cat or other animal",
    "a car or vehicle",
    "a piece of furniture or household object",
    "a landscape or building",
    "a document or text screenshot",
    "a flower or bouquet",
    "cooked food on a plate",
    "a smartphone or electronic device",
    "an abstract drawing or icon",
    "an empty background or random texture",
)
PROMPTS = TOMATO_PROMPTS + OTHER_LEAF_PROMPTS + NON_LEAF_PROMPTS

def semantic_margins(logits) -> tuple[float, float]:
    logits = np.asarray(logits, dtype=np.float32).reshape(-1)
    if logits.size != len(PROMPTS) or not np.isfinite(logits).all():
        raise ModelUnavailable("Invalid semantic screening output")
    n = len(TOMATO_PROMPTS)
    m = n + len(OTHER_LEAF_PROMPTS)
    tomato = float(logits[:n].max())
    other_leaf = float(logits[n:m].max())
    nonleaf = float(logits[m:].max())
    # First ask: any recognizable leaf vs nonleaf? Then: tomato vs other leaf?
    return max(tomato, other_leaf) - nonleaf, tomato - other_leaf

class TomatoLeafGuard:
    """CPU CLIP gate. Loads once; if unavailable, never bypasses screening."""
    def __init__(self, model_ref=None):
        self.model_ref = model_ref or settings.CLIP_MODEL
        self._lock = threading.RLock()
        self.model = self.processor = self.torch = None

    @property
    def loaded(self):
        return self.model is not None

    def load(self):
        with self._lock:
            if self.model is not None:
                return
            try:
                logger.warning("CLIP: importing PyTorch and Transformers")
                import torch
                torch.set_num_threads(settings.CPU_THREADS)
                from transformers import CLIPModel, CLIPProcessor
                logger.warning("CLIP: loading checkpoint %s", self.model_ref)
                processor = CLIPProcessor.from_pretrained(self.model_ref, use_fast=False)
                model = CLIPModel.from_pretrained(
                    self.model_ref,
                    use_safetensors=None,
                    weights_only=True,
                    low_cpu_mem_usage=True
                ).to("cpu").eval()
                self.torch, self.processor, self.model = torch, processor, model
                logger.warning("CLIP: checkpoint loaded")
            except Exception as exc:
                raise ModelUnavailable("Tomato-leaf screening is unavailable. Install the CLIP checkpoint and dependencies.") from exc

    def scores(self, image):
        self.load()
        # Letterbox to preserve the full leaf rather than crop it to a center square.
        fill = tuple(map(int, np.asarray(image.resize((8, 8))).reshape(-1, 3).mean(axis=0)))
        square = ImageOps.pad(image, (224, 224), method=Image.Resampling.BILINEAR, color=fill)
        try:
            with self._lock, self.torch.inference_mode():
                inputs = self.processor(text=list(PROMPTS), images=square, return_tensors="pt", padding=True)
                outputs = self.model(**inputs)
                logits = outputs.logits_per_image[0].cpu().numpy()
            return semantic_margins(logits)
        except ModelUnavailable:
            raise
        except Exception as exc:
            raise ModelUnavailable("Tomato-leaf screening could not process this image.") from exc

    def screen(self, image):
        leaf, tomato = self.scores(image)
        return ScreenResult(leaf >= settings.LEAF_MARGIN and tomato >= settings.TOMATO_MARGIN, leaf, tomato)

def validate_probabilities(probabilities, num_classes):
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if probs.shape != (num_classes,) or not np.isfinite(probs).all() or (probs < 0).any():
        raise ModelUnavailable("Classifier returned invalid probabilities.")
    total = probs.sum()
    if not np.isclose(total, 1.0, atol=.02):
        raise ModelUnavailable("Classifier returned invalid probabilities.")
    return probs / total

def disease_is_confident(probs):
    ranked = np.sort(probs)
    return (float(ranked[-1]) >= settings.MIN_DISEASE_CONFIDENCE
            and float(ranked[-1] - ranked[-2]) >= settings.MIN_DISEASE_MARGIN)

class DiseaseClassifier:
    """Uses the *selected original* Keras checkpoint, not the rejected float32 clone."""
    def __init__(self, model_dir=settings.MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / "model_config.json").read_text(encoding="utf-8"))
        self.class_names = self.config["class_names"]
        if self.class_names != ["early_blight", "healthy", "late_blight", "leaf_mold"]:
            raise ValueError("Unexpected class order in the trained model metadata.")
        self.height, self.width, self.channels = self.config["input_shape"][1:]
        if self.channels != 3 or self.config["pixel_range"] != [0, 255]:
            raise ValueError("Unexpected model input preprocessing.")
        self.path = self.model_dir / self.config["deployment_model_filename"]
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.model = self.tf = None
        self._lock = threading.RLock()

    @property
    def loaded(self):
        return self.model is not None

    def load(self):
        with self._lock:
            if self.model is not None:
                return
            try:
                logger.warning("Disease: importing TensorFlow")
                import tensorflow as tf
                for gpu in tf.config.list_physical_devices("GPU"):
                    try:
                        tf.config.experimental.set_memory_growth(gpu, True)
                    except RuntimeError:
                        pass
                logger.warning("Disease: loading selected checkpoint %s", self.path.name)
                model = tf.keras.models.load_model(self.path, compile=False, safe_mode=True)
                if tuple(model.input_shape[1:]) != (self.height, self.width, 3):
                    raise ValueError("Saved model input shape differs from metadata.")
                if int(model.output_shape[-1]) != len(self.class_names):
                    raise ValueError("Saved model class count differs from metadata.")
                self.tf, self.model = tf, model
                logger.warning("Disease: checkpoint loaded")
            except Exception as exc:
                raise ModelUnavailable("The selected Keras model could not be loaded. Check the runtime versions.") from exc

    def preprocess(self, image):
        # Exactly the same preprocessing as the training notebook.
        rgb = image.convert("RGB").resize((self.width, self.height), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32)[None]

    def predict(self, image):
        self.load()
        try:
            with self._lock:
                raw = self.model(self.preprocess(image), training=False).numpy()[0]
            return validate_probabilities(raw, len(self.class_names))
        except ModelUnavailable:
            raise
        except Exception as exc:
            raise ModelUnavailable("Disease inference failed. Check the TensorFlow runtime and model precision.") from exc

    def explain(self, image, target_index, expected_probs):
        """Grad-CAM applied to the actual deployed model's exact backbone/head."""
        self.load()
        tf = self.tf
        with self._lock:
            batch = tf.convert_to_tensor(self.preprocess(image), dtype=tf.float32)
            # Use the same training-disabled augmentation path as the saved graph.
            try:
                batch = self.model.get_layer("data_augmentation")(batch, training=False)
            except ValueError:
                pass
            backbone = self.model.get_layer("feature_extractor")
            head = self.model.get_layer("classifier_head")
            features = tf.cast(backbone(batch, training=False), tf.float32)
            with tf.GradientTape() as tape:
                tape.watch(features)
                logits = head(features, training=False)
                target_logit = logits[0, int(target_index)]
            grads = tape.gradient(target_logit, features)
            if grads is None:
                raise RuntimeError("Grad-CAM gradient is unavailable.")
            # Confirm the interpretation path agrees with the model being served.
            reconstructed = tf.nn.softmax(logits, axis=-1)[0].numpy()
            if (int(np.argmax(reconstructed)) != target_index
                    or not np.allclose(reconstructed, expected_probs, atol=.01, rtol=.02)):
                raise RuntimeError("Explanation output does not match the deployed prediction.")
            channel_weights = tf.reduce_mean(tf.cast(grads, tf.float32), axis=(1, 2), keepdims=True)
            heat = tf.nn.relu(tf.reduce_sum(features * channel_weights, axis=-1)[0])
            heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat))
            heat = tf.image.resize(heat[..., None], (self.height, self.width))[..., 0].numpy()
        if not np.isfinite(heat).all():
            raise RuntimeError("Invalid explanation heatmap.")
        # Pillow-only color ramp (blue -> cyan -> yellow -> red) and overlay.
        x = np.clip(heat, 0, 1)
        colored = np.stack([
            np.clip(1.5 - abs(4*x - 3), 0, 1),
            np.clip(1.5 - abs(4*x - 2), 0, 1),
            np.clip(1.5 - abs(4*x - 1), 0, 1)
        ], axis=-1)
        original = self.preprocess(image)[0] / 255.0
        alpha = .55 * x[..., None]
        overlay = np.uint8(np.clip((1-alpha)*original + alpha*colored, 0, 1)*255)
        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

def require_tomato(result):
    if not result.accepted:
        raise RejectedInput("not_tomato_leaf", "This image does not clearly show a tomato leaf. No diagnosis was made.")


def classify_diagnosis(image, classifier, explain=True):
    start = time.monotonic()
    logger.warning("STEP 2: starting disease prediction")
    probs = validate_probabilities(classifier.predict(image), len(classifier.class_names))
    logger.warning("STEP 2: disease prediction completed in %.2fs", time.monotonic() - start)
    if not disease_is_confident(probs):
        raise RejectedInput("uncertain_prediction", "The leaf was screened, but the disease prediction is uncertain. Try a sharper, well-lit photo. No diagnosis was made.")
    target = int(np.argmax(probs))
    response = {
        "status": "accepted",
        "class": classifier.class_names[target],
        "confidence": float(probs[target]),
        "probabilities": {name: float(p) for name, p in zip(classifier.class_names, probs)},
        "screened": True,
        "gradcam": None,
        "explanation_warning": None
    }
    if explain and not settings.ENABLE_GRADCAM:
        response["explanation_warning"] = "Grad-CAM is disabled in this server configuration."
    elif explain:
        try:
            start = time.monotonic()
            logger.warning("STEP 3: starting Grad-CAM")
            response["gradcam"] = classifier.explain(image, target, probs)
            logger.warning("STEP 3: Grad-CAM completed in %.2fs", time.monotonic() - start)
        except Exception:
            # A failed heatmap must not be presented as a valid explanation.
            logger.exception("Grad-CAM unavailable")
            response["explanation_warning"] = "Grad-CAM could not be verified for this prediction."
    return response


def run_diagnosis(image, guard, classifier, explain=True):
    # Mandatory gate. A rejected image must never reach the disease classifier.
    start = time.monotonic()
    logger.warning("STEP 1: starting CLIP screening")
    result = guard.screen(image)
    logger.warning("STEP 1: CLIP screening completed in %.2fs", time.monotonic() - start)
    require_tomato(result)
    return classify_diagnosis(image, classifier, explain)



# Optional lower-peak-memory execution. The parent process never loads either
# ML framework in this mode. Each stage completes and exits before the next
# starts, so CLIP and TensorFlow model memory do not overlap.
_WORKER_PREFIX = "TOMATO_WORKER_RESULT:"

def _call_stage(stage, payload, explain=False):
    command = [sys.executable, "-u", "-m", "inference", "--worker", stage]
    if explain:
        command.append("--explain")
    logger.warning("Isolated %s: starting child process", stage)
    try:
        completed = subprocess.run(
            command, input=payload, stdout=subprocess.PIPE,
            # Send diagnostic logs straight to the server log, not to a buffer.
            stderr=None, cwd=str(settings.ROOT),
            timeout=settings.MODEL_STAGE_TIMEOUT_SECONDS, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        logger.exception("Isolated %s: timed out", stage)
        raise ModelUnavailable(f"The {stage} model timed out.") from exc
    except OSError as exc:
        logger.exception("Isolated %s: unable to launch worker", stage)
        raise ModelUnavailable(f"The {stage} worker could not start.") from exc
    if completed.returncode != 0:
        logger.error("Isolated %s: process exited with code %s (check memory and runtime logs)",
                     stage, completed.returncode)
        raise ModelUnavailable(f"The {stage} worker stopped unexpectedly.")
    try:
        lines = completed.stdout.decode("utf-8", errors="replace").splitlines()
        raw = next(line[len(_WORKER_PREFIX):] for line in reversed(lines)
                   if line.startswith(_WORKER_PREFIX))
        result = json.loads(raw)
        kind = result["kind"]
    except (StopIteration, ValueError, KeyError, TypeError) as exc:
        logger.exception("Isolated %s: invalid worker response", stage)
        raise ModelUnavailable(f"The {stage} worker returned an invalid response.") from exc
    if kind == "rejected":
        raise RejectedInput(result["code"], result["message"], result["status"])
    if kind != "ok":
        raise ModelUnavailable(f"The {stage} model was unavailable. Check server logs.")
    logger.warning("Isolated %s: child process completed", stage)
    return result["data"]


def run_isolated_diagnosis(image, explain=True):
    # Lossless IPC of an already validated RGB image. No user image is saved.
    # The decoder's original MAX_PIXELS check bounds decoded image size.
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG", compress_level=1)
        payload = buffer.getvalue()
    screen = _call_stage("guard", payload)
    # Fail closed: classification runs only after an explicit successful gate.
    if screen.get("accepted") is not True:
        require_tomato(ScreenResult(False, 0.0, 0.0))
    return _call_stage("disease", payload, explain=explain)


def _worker_main(stage, explain):
    """Internal worker. Only receives data from the validated parent route."""
    try:
        with redirect_stdout(sys.stderr):
            with Image.open(io.BytesIO(sys.stdin.buffer.read())) as im:
                image = im.convert("RGB")
                image.load()
            if stage == "guard":
                result = TomatoLeafGuard().screen(image)
                require_tomato(result)
                data = {"accepted": True}
            elif stage == "disease":
                data = classify_diagnosis(image, DiseaseClassifier(), explain)
            else:
                raise ValueError("Unexpected inference worker stage.")
        result = {"kind": "ok", "data": data}
    except RejectedInput as exc:
        result = {"kind": "rejected", "code": exc.code, "message": exc.message, "status": exc.status}
    except Exception:
        logger.exception("Inference worker %s failed", stage)
        result = {"kind": "error"}
    print(_WORKER_PREFIX + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Internal inference subprocess")
    parser.add_argument("--worker", choices=("guard", "disease"), required=True)
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()
    _worker_main(args.worker, args.explain)
