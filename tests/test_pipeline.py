"""
tests/test_pipeline.py — End-to-end verification tests for config, models, predict, and Web UI API.

Run with:
    python -m unittest discover -s tests -v
"""

import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import torch

from app import IDSRuntime, make_handler
from config import (
    CLASS_MAP,
    Critic,
    FEATURE_COLUMNS,
    FEATURE_DIM,
    GAN_PATH,
    Generator,
    LATENT_DIM,
    NUM_CLASSES,
    STATS_PATH,
    XGB_AUG_PATH,
    XGB_PATH,
    denormalize_features,
    load_generator,
    load_global_stats,
    load_xgb_model,
    normalize_features,
)
from predict import generate_samples, predict_class


class TestConfigAndModels(unittest.TestCase):
    def test_generator_and_critic_shapes(self):
        G = Generator(FEATURE_DIM)
        C = Critic(FEATURE_DIM)
        z = torch.randn(6, LATENT_DIM)
        labels = torch.arange(NUM_CLASSES, dtype=torch.long)
        fake = G(z, labels)
        score, cls_logits = C(fake, labels)

        self.assertEqual(fake.shape, (6, FEATURE_DIM))
        self.assertEqual(score.shape, (6, 1))
        self.assertEqual(cls_logits.shape, (6, NUM_CLASSES))

    def test_normalization_roundtrip(self):
        mean, std = load_global_stats(STATS_PATH)
        self.assertEqual(len(mean), FEATURE_DIM)
        self.assertEqual(len(std), FEATURE_DIM)

        raw = np.tile(mean + 0.5 * std, (4, 1))
        norm = normalize_features(raw, mean, std)
        rec = denormalize_features(norm, mean, std)
        np.testing.assert_allclose(rec, raw, rtol=1e-4, atol=1e-3)

    def test_saved_models_load_and_predict_all_classes(self):
        gan = load_generator(FEATURE_DIM, GAN_PATH)
        xgb_aug = load_xgb_model(XGB_AUG_PATH)
        xgb_base = load_xgb_model(XGB_PATH)
        self.assertIsNotNone(xgb_base)

        for label_id in range(NUM_CLASSES):
            df = generate_samples(gan, label_id, n_samples=100, seed=10 + label_id)
            self.assertEqual(df.shape, (100, FEATURE_DIM))
            self.assertTrue(np.isfinite(df.values).all())

            res = predict_class(gan, xgb_aug, label_id, n_samples=200)
            self.assertTrue(res["match"], f"Expected {CLASS_MAP[label_id]}, got {res['top_pred']}")
            self.assertGreater(res["diversity"], 0.1)


class TestWebDashboardAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = IDSRuntime()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.runtime))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _get(self, path):
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8")

    def _post(self, path, payload):
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_static_assets_and_health(self):
        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("SentinelLab", html)

        for asset in ("/ui/styles.css", "/ui/app.js"):
            st, _ = self._get(asset)
            self.assertEqual(st, 200)

        st, health_raw = self._get("/api/health")
        self.assertEqual(st, 200)
        health = json.loads(health_raw)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["num_classes"], NUM_CLASSES)
        self.assertEqual(len(health["features"]), FEATURE_DIM)

    def test_simulate_sample_and_classify_endpoints(self):
        for label_id in range(NUM_CLASSES):
            st, sim = self._post("/api/simulate", {"label_id": label_id, "n_samples": 60, "model": "augmented"})
            self.assertEqual(st, 200)
            self.assertEqual(sim["target_label_id"], label_id)
            self.assertTrue(sim["match"], f"Simulate failed for {CLASS_MAP[label_id]}: {sim}")

        st, sample = self._post("/api/sample", {"label_id": 5, "source": "gan"})
        self.assertEqual(st, 200)
        self.assertEqual(len(sample["features"]), len(FEATURE_COLUMNS))

        st, clf = self._post("/api/classify", {"features": sample["features"], "model": "augmented"})
        self.assertEqual(st, 200)
        self.assertIn(clf["predicted_class"], CLASS_MAP.values())
        self.assertEqual(len(clf["probabilities"]), NUM_CLASSES)


if __name__ == "__main__":
    unittest.main()
