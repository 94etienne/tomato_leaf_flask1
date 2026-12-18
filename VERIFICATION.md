> Historical verification of the original project. For tests performed on the updated CPU/Render code, see RENDER_DEPLOYMENT.md.

# Deployment verification

## Verified with supplied model
- Selected `tomato_disease_deploy.keras` copied byte-for-byte from the user's uploaded archive.
- Tested TensorFlow CPU 2.21.0, Keras 3.13.2, PyTorch CPU 2.7.1 and Transformers 4.57.6.
- Warmup downloaded the screening weights and saved a local checkpoint; the complete API then ran with Hugging Face offline mode enabled.
- All four curated UI illustration examples reached HTTP 200, produced the expected disease labels and returned verified Grad-CAM PNG overlays. The examples are EDA crops chosen for demonstration, not independent accuracy estimates.
- Two unrelated real photographs (a building/landscape and flowers) were rejected with HTTP 422. Neither response contained a disease label or probabilities.
- Exploratory screening on 20 genuine tomato-leaf illustration crops accepted 16 and rejected 4. These thumbnails are not a representative independent screening test set; the false-acceptance rate on other plant species is not established.
- All 16 automated API/control-flow tests passed with simulated model outcomes.
- Python compilation and JavaScript syntax checks passed.

## Known limitations
The separate CLIP verifier is zero-shot and its default margins are not scientifically calibrated. Visually similar non-tomato leaves can pass, and genuine tomato leaves can be rejected; a larger labelled, independent screening study is necessary. The app does not retrain or change the selected disease classifier.

The disease model's original held-out test metrics are in model_config.json. The lower-performing float32 inference reconstruction is not used.

The first setup requires the separate approximately 579 MiB CLIP model download plus Python dependencies. The packaged disease checkpoint itself is included. 

The HTML/JavaScript UI state logic also passed a DOM integration test: example selection, preview, accepted results, Grad-CAM, rejected results clearing prior diagnosis, and reset. A full graphical browser rendering check could not be completed because the local Chromium executable was unavailable and its download failed; the responsive layout has been statically checked but not visually rendered here.
