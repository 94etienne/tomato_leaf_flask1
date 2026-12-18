"""Tests of Render-specific execution without ML frameworks or weights."""
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app
import inference
import settings
from test_api import sample_bytes

def worker_response(kind="ok", data=None, **kwargs):
    payload = {"kind": kind, **kwargs}
    if data is not None:
        payload["data"] = data
    return subprocess.CompletedProcess(
        [], 0, stdout=("noise\n" + inference._WORKER_PREFIX + json.dumps(payload) + "\n").encode()
    )

class RenderTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.open(io.BytesIO(sample_bytes())).convert("RGB")

    def test_sequential_isolated_stages(self):
        prediction = {"status": "accepted", "class": "healthy"}
        with patch.object(inference.subprocess, "run", side_effect=[
            worker_response(data={"accepted": True}),
            worker_response(data=prediction),
        ]) as call:
            self.assertEqual(inference.run_isolated_diagnosis(self.image, False), prediction)
        self.assertEqual(call.call_count, 2)
        self.assertEqual(call.call_args_list[0].args[0][-1], "guard")
        self.assertEqual(call.call_args_list[1].args[0][-1], "disease")
        self.assertNotIn("--explain", call.call_args_list[1].args[0])

    def test_rejected_screen_never_starts_disease_worker(self):
        with patch.object(inference.subprocess, "run", return_value=worker_response(
            "rejected", code="not_tomato_leaf", message="No diagnosis.", status=422,
        )) as call:
            with self.assertRaises(inference.RejectedInput):
                inference.run_isolated_diagnosis(self.image)
            call.assert_called_once()

    def test_killed_process_never_starts_disease_worker(self):
        with patch.object(inference.subprocess, "run",
                          return_value=subprocess.CompletedProcess([], -9, stdout=b"")) as call:
            with self.assertRaises(inference.ModelUnavailable):
                inference.run_isolated_diagnosis(self.image)
            call.assert_called_once()

    def test_timed_out_process_never_starts_disease_worker(self):
        with patch.object(inference.subprocess, "run",
                          side_effect=subprocess.TimeoutExpired("inference", 1)) as call:
            with self.assertRaises(inference.ModelUnavailable):
                inference.run_isolated_diagnosis(self.image)
            call.assert_called_once()

    def test_route_isolation_and_default_no_gradcam(self):
        with patch.object(settings, "ISOLATE_MODELS", True):
            client = app.create_app().test_client()
        self.assertEqual(client.get("/api/health").get_json()["inference_mode"], "isolated")
        with patch.object(app, "run_isolated_diagnosis",
                          return_value={"status": "accepted", "class": "healthy"}) as call:
            result = client.post("/api/predict", data={"image": (io.BytesIO(sample_bytes()), "test.png")})
            self.assertEqual(result.status_code, 200)
            self.assertIs(call.call_args.kwargs["explain"], False)

    def test_isolated_worker_failure_is_json(self):
        with patch.object(settings, "ISOLATE_MODELS", True):
            client = app.create_app().test_client()
        with patch.object(app, "run_isolated_diagnosis", side_effect=inference.ModelUnavailable("failed")):
            result = client.post("/api/predict", data={"image": (io.BytesIO(sample_bytes()), "test.png")})
        self.assertEqual(result.status_code, 503)
        self.assertEqual(result.get_json()["code"], "model_unavailable")
        self.assertNotIn("class", result.get_json())

    def test_gradcam_disabled_still_returns_real_prediction(self):
        from unittest.mock import Mock
        m = Mock()
        m.class_names = ["early_blight", "healthy", "late_blight", "leaf_mold"]
        m.predict.return_value = [.04, .90, .04, .02]
        with patch.object(settings, "ENABLE_GRADCAM", False):
            result = inference.classify_diagnosis(self.image, m, explain=True)
        self.assertEqual(result["class"], "healthy")
        self.assertIsNone(result["gradcam"])
        self.assertTrue(result["explanation_warning"])
        m.explain.assert_not_called()

if __name__ == "__main__":
    unittest.main()
