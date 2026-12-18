> **Render deployment:** Follow [RENDER_DEPLOYMENT.md](RENDER_DEPLOYMENT.md) for the updated CPU configuration, optional sequential model isolation, build-time CLIP download and validation status. Earlier model verification notes refer to the original runtime.

# LeafScope — Tomato leaf disease deployment

An interactive HTML/CSS/JavaScript frontend and Flask REST API using **the actual selected model from NTAMBARA Etienne's training archive**.

## 1. What is included

- `models/tomato_disease_deploy.keras`: selected fine-tuned EfficientNetB0 Keras model, byte-for-byte copied from the uploaded project archive.
- `models/model_config.json` and `class_names.json`: original saved preprocessing, labels and reported evaluation results.
- `app.py`: Flask routes and JSON API.
- `inference.py`: content validation, semantic input screening, disease inference, uncertainty rejection and Grad-CAM.
- `templates/index.html`, `static/style.css`, `static/app.js`: responsive UI with upload, drag-and-drop, preview, live results, probabilities, and optional explanation.
- `static/samples/`: four illustration crops from the uploaded project’s EDA montage. They are demonstration assets, **not independent test images**.
- `warmup.py`: download/cache the separate semantic validator and check the selected disease model.
- `tools/evaluate_guard.py`: evaluate or calibrate the screening thresholds on labelled images you supply.
- `tests/test_api.py`: API and rejection-control tests using mocked inference models.

The original archive records **92.5% accuracy and 0.9245 macro F1 on 120 held-out disease images** for the selected model. These are the previous notebook's recorded results, not a new evaluation performed by the Flask app. The exported float32 reconstruction obtained only 55% validation accuracy and was rejected. It is not included or used by this deployment. No Lite model was available in the archive. The original model_config.json is preserved for traceability; its trained_keras_filename and xai_keras_filename refer to earlier notebook files that are deliberately not bundled. The app loads deployment_model_filename and explains that exact model.

## 2. Install on Windows (recommended: 64-bit Python 3.11 or 3.12)

Extract the ZIP. Open PowerShell in the extracted `tomato_leaf_flask` directory. The commands below use the virtual environment directly so you do not need to change PowerShell's script execution policy:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe warmup.py
.\.venv\Scripts\python.exe app.py
```

If Python 3.12 is installed instead, replace `py -3.11` with `py -3.12`.

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python warmup.py
python app.py
```

For Linux/Windows CPU-only use, you may install the CPU build of PyTorch first to avoid large CUDA downloads (see https://pytorch.org/get-started/locally/). The actual classifier was saved with TensorFlow 2.21.0 / Keras 3.13.2, which are pinned in requirements. A compatible CPU runtime is sufficient; accelerator and wheel availability vary by platform.

### First use of the screening model

The optional warmup step is **strongly recommended**. It downloads the public `openai/clip-vit-base-patch32` checkpoint from Hugging Face and saves it under `models/clip_guard/` (hundreds of MB, require internet and disk space). The weights are not bundled in this small project archive. Once cached in this directory, images are processed by the local Flask server without an external image API. If skipped, the app downloads the checkpoint on the first request; that request may take longer. If the validator cannot load or execute, the API returns 503 and **does not classify**. Do not disable this gate.

You can point `CLIP_MODEL` to a local folder containing a compatible CLIP model/processor instead. The semantic gate uses the locally loaded weights, not a hosted inference service.

Open **http://127.0.0.1:5000** in your browser. Select a leaf image and click **Analyze leaf**. To stop the server, press Ctrl+C.

For local deployment with a WSGI server instead of Flask's development server:

```bash
waitress-serve --listen=127.0.0.1:5000 app:app
```

Do not expose the app to the public internet without adding HTTPS, authentication/rate limiting as appropriate, resource quotas, and deployment monitoring. The app does not store user-uploaded photos; browser previews and API results remain in memory.

## 3. Mandatory rejection workflow

```text
Image upload
    |
    v
File decoding and size/format/quality checks
    | invalid --> ignored, no disease inference
    v
Independent CLIP tomato-leaf screening
    | non-tomato / unclear / validator unavailable --> ignored, no disease inference
    v
Selected trained EfficientNetB0 (four classes)
    | low softmax confidence or small top-two margin --> ignored, no diagnosis
    v
Class + probabilities + optional Grad-CAM
```

The first check uses file **contents** rather than trusting the extension. Blank, unreadable, animated, oversized and too-small inputs are rejected. The second model compares tomato-leaf prompts to other plant-leaf prompts and non-leaf prompts. It requires both leaf-vs-non-leaf and tomato-vs-other-leaf similarity margins. An input rejected by this gate is never sent to EfficientNetB0.

After the gate, another abstention check rejects predictions with low maximum softmax score or insufficient separation of the best and second-best classes. Only accepted results show class probabilities. Rejected or failed requests never contain a disease label or probabilities. The UI also removes old predictions when a new file is chosen or rejected.

**Important limitation:** CLIP is a general-purpose zero-shot image model, not a supervised tomato-species validator. Neither CLIP scores nor disease softmax confidence certify that an image is a tomato leaf. False acceptance of visually similar leaves and false rejection of genuine tomato leaves are possible. Default screening thresholds are conservative experimental settings, not validated operating points. For research-grade screening, evaluate independently collected tomato leaves and diverse negative examples (other crops, non-leaf objects, fruit, mixed images, photographs and screenshots). A trained binary tomato-leaf/not-tomato-leaf model with independently assessed sensitivity and specificity is a stronger long-term solution.

Reference model: https://huggingface.co/openai/clip-vit-base-patch32

### Configurable margins

| Environment variable | Default | Function |
|---|---:|---|
| LEAF_MARGIN | 2.0 | Require stronger visual leaf support than non-leaf prompts |
| TOMATO_MARGIN | 0.5 | Require stronger tomato-leaf support than other-leaf prompts |
| MIN_DISEASE_CONFIDENCE | 0.70 | Abstain below this maximum softmax score |
| MIN_DISEASE_MARGIN | 0.15 | Abstain below this top-one vs top-two difference |
| PORT | 5000 | Flask local port |

Example on PowerShell:

```powershell
$env:LEAF_MARGIN="2.0"
$env:TOMATO_MARGIN="0.5"
python app.py
```

### Calibrate the screening gate (optional, recommended)

Prepare labelled calibration photographs in this format:

```text
guard_calibration/
  tomato_leaf/
  not_tomato_leaf/
```

Then run:

```bash
python tools/evaluate_guard.py guard_calibration --suggest --max-false-accept 0.05
```

The tool tests margin pairs, reports the tomato acceptance rate and non-tomato false acceptance rate, and writes a CSV. The 5% target is only an example. It must be assessed statistically on a separate hold-out set; small calibration sets cannot establish a reliable false acceptance rate. Set the recommended margins in your environment after review and run the tool again on independent validation photos **without** `--suggest`. Do not weaken the guard merely to force a result.

## 4. REST API

### POST /api/predict
- Body: multipart/form-data
- Image field: `image` (exactly one file)
- Optional: `explain=true` (default) or `false`

```bash
curl -X POST http://127.0.0.1:5000/api/predict -F "image=@/path/to/tomato_leaf.jpg" -F "explain=true"
```

On Windows PowerShell, use `curl.exe` instead of the `curl` alias.

Python example:

```python
import requests

with open("tomato_leaf.jpg", "rb") as source:
    r = requests.post(
        "http://127.0.0.1:5000/api/predict",
        files={"image": ("tomato_leaf.jpg", source, "image/jpeg")},
        data={"explain": "true"},
        timeout=180,
    )
print(r.status_code, r.json())
```

Illustrative accepted JSON structure (actual probabilities depend on the uploaded image):

```json
{
  "status": "accepted",
  "class": "healthy",
  "confidence": 0.95,
  "probabilities": {
    "early_blight": 0.02,
    "healthy": 0.95,
    "late_blight": 0.02,
    "leaf_mold": 0.01
  },
  "screened": true,
  "gradcam": null,
  "explanation_warning": null
}
```

Rejected non-tomato input (HTTP 422):

```json
{
  "status": "rejected",
  "code": "not_tomato_leaf",
  "message": "This image does not clearly show a tomato leaf. No diagnosis was made."
}
```

Other errors: 400 missing/empty file; 413 too large; 415 invalid/unsupported image; 422 blank, too small, not tomato or uncertain; 503 required model unavailable; 500 unexpected inference failure. Rejected responses do not include a class, confidence, probability vector, or Grad-CAM.

### GET /api/health
Reports server availability and whether the two lazy-loaded models are currently loaded. A server online response does not mean the models have finished loading.

### GET /api/model
Reports the original trained architecture, classes, input shape, selected model format and original recorded test metrics.

## 5. Explainable AI

Grad-CAM is generated from the **same selected deployed Keras model**, using final spatial EfficientNet features and class-logit gradients. The app checks that the Grad-CAM calculation agrees with the actual deployed prediction. If the explanation fails or disagrees, it is omitted and a warning appears. The overlay highlights positive class evidence, not a verified lesion mask or causal proof.

The image is converted to EXIF-corrected RGB, resized to 224×224 using Pillow bilinear interpolation and converted to float32 with pixel values 0–255. Do not divide the pixels by 255 because this checkpoint includes internal EfficientNet preprocessing.

## 6. Tests

```bash
python -m unittest discover -s tests -v
```

The automated tests use mocked guard and classifier responses to isolate API behavior, including non-tomato rejection, low-confidence abstention, invalid uploads, missing models and requests that disable Grad-CAM. Model tests against real photographs require CLIP and TensorFlow locally.

## 7. Research considerations

The classifier supports exactly four labels. It is not trained to identify all tomato diseases, pests, nutritional disorders or unknown plants. A rejected image should not be interpreted as unhealthy or healthy. Confirm with a domain expert and validate in the target farming environment before real decisions. No automated screening system can guarantee that every unrelated or ambiguous image is rejected.
