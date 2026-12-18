"""Unit and API integration tests — no external model download required."""
import io
import unittest
from unittest.mock import Mock
from pathlib import Path
import sys

import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import create_app
import settings
from inference import ModelUnavailable, ScreenResult, semantic_margins, PROMPTS, TOMATO_PROMPTS, OTHER_LEAF_PROMPTS

def sample_bytes(size=(128, 128), blank=False, fmt="PNG"):
    x = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    if not blank:
        x[:, :size[0]//2] = (60, 140, 80)
        x[:, size[0]//2:] = (180, 60, 20)
    buf = io.BytesIO()
    Image.fromarray(x).save(buf, format=fmt)
    return buf.getvalue()

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.guard = Mock(loaded=True)
        self.guard.screen.return_value = ScreenResult(True, 5., 5.)
        self.model = Mock(loaded=True)
        self.model.class_names = ["early_blight","healthy","late_blight","leaf_mold"]
        self.model.config = {
            "architecture":"EfficientNetB0", "selected_stage":"fine_tuned",
            "selected_deployment_format":"keras_trained",
            "selected_deployment_test_metrics":{"accuracy":.925}, "split_counts":{"test":120},
            "input_shape":[None,224,224,3]
        }
        self.model.predict.return_value = np.array([.04,.90,.04,.02])
        self.model.explain.return_value = "data:image/png;base64,AA=="
        app = create_app(self.guard,self.model)
        app.testing = True
        self.client = app.test_client()

    def upload(self, content, filename="leaf.png", explain="true"):
        return self.client.post("/api/predict",data={"image":(io.BytesIO(content),filename),"explain":explain})

    def assert_ignored(self, response, status):
        self.assertEqual(response.status_code,status)
        body=response.get_json()
        self.assertIn(body["status"],["rejected","error"])
        for field in ["class","confidence","probabilities","gradcam"]:
            self.assertNotIn(field,body)

    def test_home_and_metadata(self):
        self.assertEqual(self.client.get("/").status_code,200)
        self.assertEqual(self.client.get("/api/model").get_json()["test_metrics"]["accuracy"],.925)

    def test_valid_accepted(self):
        r=self.upload(sample_bytes())
        self.assertEqual(r.status_code,200)
        body=r.get_json()
        self.assertEqual(body["status"],"accepted")
        self.assertEqual(body["class"],"healthy")
        self.assertAlmostEqual(body["confidence"],.90)
        self.assertEqual(set(body["probabilities"]),set(self.model.class_names))
        self.guard.screen.assert_called_once()
        self.model.predict.assert_called_once()
        self.model.explain.assert_called_once()

    def test_guard_rejection_never_classifies(self):
        self.guard.screen.return_value=ScreenResult(False,4.,-1.)
        self.assert_ignored(self.upload(sample_bytes()),422)
        self.model.predict.assert_not_called()
        self.model.explain.assert_not_called()

    def test_guard_unavailable_fails_closed(self):
        self.guard.screen.side_effect=ModelUnavailable("offline")
        self.assert_ignored(self.upload(sample_bytes()),503)
        self.model.predict.assert_not_called()

    def test_corrupt_file(self):
        self.assert_ignored(self.upload(b"not an image","fake.jpg"),415)
        self.guard.screen.assert_not_called()

    def test_empty_file(self):
        self.assert_ignored(self.upload(b""),400)
        self.guard.screen.assert_not_called()

    def test_missing_file(self):
        self.assert_ignored(self.client.post("/api/predict",data={}),400)

    def test_blank_image(self):
        self.assert_ignored(self.upload(sample_bytes(blank=True)),422)
        self.guard.screen.assert_not_called()

    def test_too_small(self):
        self.assert_ignored(self.upload(sample_bytes((20,20))),422)

    def test_file_too_large(self):
        self.assert_ignored(self.upload(b"x"*(settings.MAX_FILE_BYTES+1)),413)

    def test_unsupported_image_format(self):
        self.assert_ignored(self.upload(sample_bytes(fmt="BMP"),"leaf.bmp"),415)

    def test_low_confidence_no_diagnosis(self):
        self.model.predict.return_value=np.array([.29,.33,.18,.20])
        self.assert_ignored(self.upload(sample_bytes()),422)
        self.model.explain.assert_not_called()

    def test_disable_gradcam(self):
        r=self.upload(sample_bytes(),explain="false")
        self.assertEqual(r.status_code,200)
        self.assertIsNone(r.get_json()["gradcam"])
        self.model.explain.assert_not_called()

    def test_classifier_error_no_diagnosis(self):
        self.model.predict.side_effect=ModelUnavailable("runtime error")
        self.assert_ignored(self.upload(sample_bytes()),503)

    def test_gradcam_failure_returns_warning(self):
        self.model.explain.side_effect=RuntimeError("unverified")
        body=self.upload(sample_bytes()).get_json()
        self.assertEqual(body["status"],"accepted")
        self.assertIsNone(body["gradcam"])
        self.assertTrue(body["explanation_warning"])

    def test_semantic_score_logic(self):
        x=np.zeros(len(PROMPTS)); x[0]=12
        leaf,tomato=semantic_margins(x)
        self.assertEqual((leaf,tomato),(12.,12.))
        x[len(TOMATO_PROMPTS)]=20
        self.assertLess(semantic_margins(x)[1],0)
        x[len(TOMATO_PROMPTS)+len(OTHER_LEAF_PROMPTS)]=30
        self.assertLess(semantic_margins(x)[0],0)

if __name__ == "__main__":
    unittest.main()
