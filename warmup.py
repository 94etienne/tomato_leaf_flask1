"""Download the semantic guard and verify the selected classifier before launch."""
from pathlib import Path
import os
from PIL import Image
from inference import TomatoLeafGuard, DiseaseClassifier
import settings

# Download weights locally so the deployed app can work offline after setup.
guard = TomatoLeafGuard(settings.CLIP_MODEL)
print("Loading/downloading the tomato-leaf screening model...")
guard.load()
target = settings.MODEL_DIR / "clip_guard"
if (target / "model.safetensors").is_file() and Path(str(guard.model_ref)).resolve() == target.resolve():
    print("Existing local screening model verified.")
else:
    target.mkdir(parents=True, exist_ok=True)
    guard.model.save_pretrained(target, safe_serialization=True)
    guard.processor.save_pretrained(target)
    print("Screening model stored in", target)

classifier = DiseaseClassifier()
classifier.load()
sample = settings.ROOT / "static" / "samples" / "healthy.jpg"
with Image.open(sample) as im:
    p = classifier.predict(im.convert("RGB"))
print("Selected classifier loaded successfully. Output classes:", classifier.class_names)
print("Classifier smoke-test probability sum:", float(p.sum()))
print("Ready. Start the server with: python app.py")
