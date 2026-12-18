# Render deployment — CPU, Python 3.11.18

Replace the old project files with the corrected files in this package. Keep
the original models, static sample images, and templates. This package includes
all of them. No trained model was replaced or converted.

## Build and start

In the Render web service's Environment page set:

| Key | Value |
| --- | --- |
| PYTHON_VERSION | 3.11.18 |
| FORCE_CPU | true |
| CPU_THREADS | 1 |
| ISOLATE_MODELS | true |
| MODEL_STAGE_TIMEOUT_SECONDS | 120 |
| ENABLE_GRADCAM | true |

Use the following Build Command (the second step downloads the public screening
checkpoint without loading the ML frameworks):

```bash
pip install --no-cache-dir -r requirements.txt && python tools/prefetch_clip.py
```

The CLIP checkpoint is about 579 MiB; this is a build-time download, not bundled
in the ZIP. If prefetching fails due to connectivity or storage, inspect the
build log. Do not bypass the guard. The application can also fetch its CLIP
checkpoint on the first prediction, but that is slower.

Start Command (single model-serving worker with two request threads so health
checks can run while an analysis is in progress):

```bash
gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 300 --access-logfile - --error-logfile - --log-level info
```

Remove any old Python-version override pointing to 3.14. Push changes to your
own existing GitHub repository; do not copy or commit .git from another archive.
On Render choose Manual Deploy > Clear build cache & deploy.

## Memory considerations

The supplied CLIP checkpoint is approximately 579 MiB before accounting for
PyTorch, activations, the Flask process, or other runtime memory. A 512 MB service
should **not** be expected to run this unchanged full-precision checkpoint. Start
testing with approximately 4 GB RAM if available; this is an estimate, not a
measured requirement. Isolation reduces overlapping allocations but does not
guarantee that the largest individual model fits.

With ISOLATE_MODELS=true, the CLIP stage executes in a separate child process.
After successful screening, that child exits and releases its framework/model
memory. A separate child runs TensorFlow prediction and optional Grad-CAM.
Both use the original checkpoint and settings. This reduces peak overlapping
memory and keeps the API process separate, but each prediction reloads the
models and may be slower. A hosting-level OOM may still kill the whole service.

With sufficient RAM, set ISOLATE_MODELS=false to keep both models cached after
their first use. This is the original behavior and faster for subsequent photos.
The API limits analysis to one in-flight request per process.

The Grad-CAM UI checkbox is unchecked by default. To disable Grad-CAM completely
during diagnostics, set ENABLE_GRADCAM=false. Requested but disabled explanations
produce a warning, never a fake heatmap. Leave it enabled if the instance has
sufficient memory and check the box for explanations.

## Health and prediction smoke tests

In a browser open /api/health and /api/model on the deployed site.
The health endpoint reports service online, loaded flags and inference_mode.
The loaded flags stay false in isolated mode because children exit and the
parent does not retain loaded weights.

In Windows CMD or PowerShell, from your repository directory, run:

```powershell
curl.exe -i https://tomato-leaf-flask-2.onrender.com/api/health
curl.exe -i -X POST "https://tomato-leaf-flask-2.onrender.com/api/predict" -F "image=@static/samples/healthy.jpg" -F "explain=false"
```

Then request Grad-CAM separately:

```powershell
curl.exe -i -X POST "https://tomato-leaf-flask-2.onrender.com/api/predict" -F "image=@static/samples/healthy.jpg" -F "explain=true"
```

Run the sample photos as smoke tests; they are not new independent accuracy
results. Check logs for:

- CLIP: importing PyTorch and Transformers / loading checkpoint / loaded
- STEP 2: disease prediction, completed
- STEP 3: Grad-CAM (when requested), completed
- Isolated guard/disease process exited with code -9: a kill signal, possibly
  memory exhaustion. Confirm with Render metrics/logs.
- Model timed out: download, load, or inference exceeded the stage timeout.
- HTTP 422: intentionally rejected image or uncertain result.
- HTTP 503: analysis busy or model unavailable; check the traceback in logs.
- HTTP 502/504 or non-JSON response: proxy/worker/service failure; check logs.

## Local use (existing Conda environment)

```bat
conda activate mltot
python --version
python -m pip install -r requirements.txt
python tools/prefetch_clip.py
python app.py
```

Open http://127.0.0.1:5000. Do not commit the downloaded clip_guard directory
(the existing .gitignore excludes it). A private local .keras checkpoint is
not modified.

## Validation performed for these replacements

- All 23 original and added API/control-flow unit tests passed using mock model
  outcomes under Python 3.12 in the preparation environment.
- Python source compilation and JavaScript syntax checks passed.
- The original selected Keras checkpoint is preserved byte-for-byte.
- The updated dependency set was not installed as a whole; real CLIP and
  TensorFlow model loading, actual predictions, prefetching, and Render
  memory/latency have not been verified with this revision.
- The previous project's recorded test accuracy is unchanged; it is not a
  new assessment of the altered runtime or of zero-shot screening.
