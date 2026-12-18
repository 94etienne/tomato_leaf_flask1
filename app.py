"""Flask app factory. All routes support local inference without saving uploads."""
import logging
import threading

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

import settings
from inference import DiseaseClassifier, ModelUnavailable, RejectedInput, TomatoLeafGuard, decode_image, run_diagnosis, run_isolated_diagnosis

def create_app(guard=None, classifier=None):
    app = Flask(__name__)
    # Allow multipart overhead above the actual 8 MB per-file limit.
    app.config["MAX_CONTENT_LENGTH"] = settings.MAX_FILE_BYTES + 512 * 1024
    isolate = settings.ISOLATE_MODELS and guard is None and classifier is None
    guard = guard if guard is not None else TomatoLeafGuard()
    classifier = classifier if classifier is not None else DiseaseClassifier()

    # A single in-flight analysis avoids multiple concurrent copies of model tensors.
    analysis_slot = threading.BoundedSemaphore(1)

    def reject(code, message, status):
        return jsonify(status="rejected", code=code, message=message), status

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        # Do not falsely claim the checkpoint is ready until it has loaded.
        return jsonify(status="online", screening_loaded=bool(guard.loaded),
                       disease_model_loaded=bool(classifier.loaded),
                       inference_mode="isolated" if isolate else "cached",
                       gradcam_enabled=settings.ENABLE_GRADCAM)

    @app.get("/api/model")
    def model_info():
        cfg = classifier.config
        return jsonify(
            architecture=cfg["architecture"],
            classes=classifier.class_names,
            selected_stage=cfg["selected_stage"],
            deployment_format=cfg["selected_deployment_format"],
            test_metrics=cfg["selected_deployment_test_metrics"],
            test_images=cfg["split_counts"]["test"],
            input_shape=cfg["input_shape"],
            model_screening="CLIP zero-shot semantic screening plus confidence abstention"
        )

    @app.post("/api/predict")
    def predict():
        if not analysis_slot.acquire(blocking=False):
            return jsonify(status="error", code="server_busy",
                           message="Another analysis is in progress. Please retry shortly."), 503
        try:
            files = request.files.getlist("image")
            if len(files) != 1 or not files[0].filename:
                return reject("missing_image", "Upload exactly one image in the image field.", 400)
            app.logger.warning("Prediction requested: mode=%s", "isolated" if isolate else "cached")
            img = decode_image(files[0].stream.read(settings.MAX_FILE_BYTES + 1))
            explain = request.form.get("explain", "false").strip().lower() in {"1", "true", "yes", "on"}
            if isolate:
                result = run_isolated_diagnosis(img, explain=explain)
            else:
                result = run_diagnosis(img, guard, classifier, explain=explain)
            return jsonify(result)
        except RejectedInput as exc:
            app.logger.info("Prediction rejected: %s", exc.code)
            return reject(exc.code, exc.message, exc.status)
        except ModelUnavailable:
            app.logger.exception("Required inference service unavailable")
            return jsonify(status="error", code="model_unavailable",
                           message="A validation or prediction model is unavailable. No diagnosis was made. Check the inference logs and retry."), 503
        except HTTPException:
            raise
        except Exception:
            app.logger.exception("Unexpected inference error")
            return jsonify(status="error", code="inference_error",
                           message="Analysis could not be completed. No diagnosis was made."), 500
        finally:
            analysis_slot.release()

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return reject("file_too_large", "Choose an image smaller than 8 MB.", 413)

    @app.after_request
    def secure_response(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response
    return app

# Gunicorn/Waitress use this module-level WSGI app. Models are loaded on demand.
app = create_app()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host=settings.HOST, port=settings.PORT, debug=False, use_reloader=False)
