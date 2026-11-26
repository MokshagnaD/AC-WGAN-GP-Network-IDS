"""
app.py — Interactive Web UI/UX & JSON API server for AC-WGAN-GP + XGBoost IDS.

Zero external web framework dependencies (built on Python's ThreadingHTTPServer).
Works standalone with pre-trained models in models/ even without raw CSV datasets.

Usage:
    python app.py
    python app.py --port 8080 --no-browser
"""

import argparse
import json
import mimetypes
import os
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
import torch

from config import (
    BASE_DIR,
    CLASS_DESCRIPTIONS,
    CLASS_MAP,
    FEATURE_COLUMNS,
    FEATURE_DIM,
    GAN_PATH,
    LATENT_DIM,
    NUM_CLASSES,
    RESULTS_DIR,
    STATS_PATH,
    XGB_AUG_PATH,
    XGB_PATH,
    datasets_available,
    denormalize_features,
    load_dataset_splits,
    load_generator,
    load_global_stats,
    load_xgb_model,
    make_dmatrix,
    normalize_features,
)

UI_DIR = os.path.join(BASE_DIR, "ui")


class IDSRuntime:
    """Thread-safe container for loaded GAN, XGBoost models, and normalization stats."""

    def __init__(self):
        self.lock = threading.Lock()
        self.mean, self.std = load_global_stats(STATS_PATH)
        self.gan = load_generator(FEATURE_DIM, GAN_PATH)
        self.models = {}
        if os.path.exists(XGB_PATH):
            self.models["baseline"] = load_xgb_model(XGB_PATH)
        if os.path.exists(XGB_AUG_PATH):
            self.models["augmented"] = load_xgb_model(XGB_AUG_PATH)
        self._real_cache = None

    def get_model(self, kind="augmented"):
        if kind in self.models:
            return self.models[kind]
        if self.models:
            return next(iter(self.models.values()))
        raise FileNotFoundError("No trained XGBoost model found in models/.")

    def reload_models(self):
        with self.lock:
            self.mean, self.std = load_global_stats(STATS_PATH)
            self.gan = load_generator(FEATURE_DIM, GAN_PATH)
            if os.path.exists(XGB_PATH):
                self.models["baseline"] = load_xgb_model(XGB_PATH)
            if os.path.exists(XGB_AUG_PATH):
                self.models["augmented"] = load_xgb_model(XGB_AUG_PATH)

    def simulate_batch(self, label_id, n_samples=250, model_kind="augmented"):
        n_samples = max(10, min(int(n_samples), 2000))
        label_id = int(label_id)
        if label_id not in CLASS_MAP:
            raise ValueError(f"Invalid class label_id: {label_id}")

        with self.lock:
            z = torch.randn(n_samples, LATENT_DIM)
            labels = torch.full((n_samples,), label_id, dtype=torch.long)
            with torch.no_grad():
                fake_norm = self.gan(z, labels).numpy().astype(np.float32)

            booster = self.get_model(model_kind)
            probs = booster.predict(make_dmatrix(fake_norm))

        preds = probs.argmax(axis=1)
        mean_probs = probs.mean(axis=0)
        top_pred = int(np.argmax(mean_probs))
        sample_acc = float((preds == label_id).mean())
        diversity = float(np.std(fake_norm, axis=0).mean())

        raw_samples = denormalize_features(fake_norm[:5], self.mean, self.std)
        preview_cols = [
            "Flow Duration",
            "Tot Fwd Pkts",
            "Tot Bwd Pkts",
            "Pkt Len Mean",
            "Flow Byts/s",
            "Flow IAT Mean",
        ]
        preview_idxs = [FEATURE_COLUMNS.index(c) for c in preview_cols]
        previews = []
        for idx_row in range(len(raw_samples)):
            row_dict = {col: round(float(raw_samples[idx_row, ci]), 2) for col, ci in zip(preview_cols, preview_idxs)}
            row_dict["predicted"] = CLASS_MAP[int(preds[idx_row])]
            row_dict["confidence"] = round(float(probs[idx_row, preds[idx_row]]), 4)
            previews.append(row_dict)

        return {
            "target_label_id": label_id,
            "target_class": CLASS_MAP[label_id],
            "model_used": model_kind if model_kind in self.models else next(iter(self.models.keys())),
            "n_samples": n_samples,
            "predicted_class": CLASS_MAP[top_pred],
            "predicted_label_id": top_pred,
            "match": bool(top_pred == label_id),
            "sample_accuracy": round(sample_acc, 4),
            "diversity": round(diversity, 4),
            "probabilities": [
                {
                    "label_id": c,
                    "class": CLASS_MAP[c],
                    "mean_prob": round(float(mean_probs[c]), 4),
                    "sample_share": round(float((preds == c).mean()), 4),
                }
                for c in range(NUM_CLASSES)
            ],
            "preview_rows": previews,
            "timestamp": time.strftime("%H:%M:%S"),
        }

    def sample_flow(self, label_id=0, source="gan"):
        label_id = int(label_id)
        if label_id not in CLASS_MAP:
            raise ValueError(f"Invalid class label_id: {label_id}")

        if source == "real" and datasets_available():
            with self.lock:
                if self._real_cache is None:
                    _, _, X_te_raw, y_te = load_dataset_splits(samples_per_class=5000, test_fraction=0.2, random_state=42)
                    self._real_cache = (X_te_raw, y_te)
                X_te_raw, y_te = self._real_cache
                pool = X_te_raw[y_te == label_id]
                idx = int(np.random.randint(0, len(pool)))
                raw = pool[idx]
        else:
            with self.lock:
                z = torch.randn(1, LATENT_DIM)
                lbl = torch.tensor([label_id], dtype=torch.long)
                with torch.no_grad():
                    fake_norm = self.gan(z, lbl).numpy().astype(np.float32)
            raw = denormalize_features(fake_norm, self.mean, self.std)[0]

        return {
            "label_id": label_id,
            "class": CLASS_MAP[label_id],
            "source": "real" if (source == "real" and datasets_available()) else "gan",
            "features": {col: round(float(raw[i]), 4) for i, col in enumerate(FEATURE_COLUMNS)},
        }

    def classify_flow(self, raw_features, model_kind="augmented"):
        if isinstance(raw_features, dict):
            vec = np.array([float(raw_features.get(col, 0.0)) for col in FEATURE_COLUMNS], dtype=np.float32)
        elif isinstance(raw_features, list) and len(raw_features) == FEATURE_DIM:
            vec = np.array([float(v) for v in raw_features], dtype=np.float32)
        else:
            raise ValueError(f"Expected dict or list of {FEATURE_DIM} feature values.")

        X_norm = normalize_features(vec.reshape(1, -1), self.mean, self.std)
        with self.lock:
            booster = self.get_model(model_kind)
            probs = booster.predict(make_dmatrix(X_norm))[0]

        pred_id = int(np.argmax(probs))
        z_abs = np.abs(X_norm[0])
        top_feat_idxs = np.argsort(z_abs)[::-1][:6]

        return {
            "predicted_label_id": pred_id,
            "predicted_class": CLASS_MAP[pred_id],
            "is_attack": pred_id != 0,
            "confidence": round(float(probs[pred_id]), 4),
            "model_used": model_kind if model_kind in self.models else next(iter(self.models.keys())),
            "probabilities": [
                {"label_id": c, "class": CLASS_MAP[c], "prob": round(float(probs[c]), 4)}
                for c in range(NUM_CLASSES)
            ],
            "top_z_features": [
                {
                    "feature": FEATURE_COLUMNS[i],
                    "raw_value": round(float(vec[i]), 3),
                    "z_score": round(float(X_norm[0, i]), 3),
                }
                for i in top_feat_idxs
            ],
        }


def make_handler(runtime: IDSRuntime):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, payload, status=HTTPStatus.OK):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, base_dir, rel_path):
            safe_rel = os.path.normpath(rel_path).lstrip("\\/")
            full_path = os.path.abspath(os.path.join(base_dir, safe_rel))
            if not full_path.startswith(os.path.abspath(base_dir)) or not os.path.isfile(full_path):
                self._send_json({"error": "File not found"}, status=HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(full_path)
            with open(full_path, "rb") as f:
                data = f.read()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self):
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self._send_file(UI_DIR, "index.html")
            elif path.startswith("/ui/"):
                self._send_file(UI_DIR, path[len("/ui/"):])
            elif path.startswith("/results/"):
                self._send_file(RESULTS_DIR, path[len("/results/"):])
            elif path == "/api/health":
                self._send_json({
                    "status": "ok",
                    "models": list(runtime.models.keys()),
                    "gan_loaded": runtime.gan is not None,
                    "datasets_available": datasets_available(),
                    "num_classes": NUM_CLASSES,
                    "feature_dim": FEATURE_DIM,
                    "classes": [
                        {"id": cid, "name": CLASS_MAP[cid], "description": CLASS_DESCRIPTIONS[cid]}
                        for cid in range(NUM_CLASSES)
                    ],
                    "features": FEATURE_COLUMNS,
                })
            elif path == "/api/metrics":
                metrics_path = os.path.join(RESULTS_DIR, "evaluation_metrics.json")
                history_path = os.path.join(RESULTS_DIR, "training_history.json")
                metrics_data = None
                history_summary = None

                if os.path.exists(metrics_path):
                    with open(metrics_path, "r", encoding="utf-8") as f:
                        metrics_data = json.load(f)

                if os.path.exists(history_path):
                    with open(history_path, "r", encoding="utf-8") as f:
                        hist = json.load(f)
                    history_summary = {
                        "rounds": len(hist["Train"]["merror"]),
                        "train_acc": [round(1.0 - v, 4) for v in hist["Train"]["merror"]],
                        "real_val_acc": [round(1.0 - v, 4) for v in hist["RealVal"]["merror"]],
                        "gan_val_acc": [round(1.0 - v, 4) for v in hist["GANVal"]["merror"]],
                    }

                graphs = [
                    f for f in (
                        "metrics_comparison.png",
                        "confusion_matrix_baseline.png",
                        "confusion_matrix_proposed.png",
                        "epoch_vs_accuracy.png",
                        "epoch_vs_loss.png",
                    )
                    if os.path.exists(os.path.join(RESULTS_DIR, f))
                ]
                self._send_json({
                    "metrics": metrics_data,
                    "training_history": history_summary,
                    "graphs": graphs,
                })
            else:
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()
                if path == "/api/simulate":
                    label_id = body.get("label_id", 0)
                    n_samples = body.get("n_samples", 250)
                    model_kind = body.get("model", "augmented")
                    result = runtime.simulate_batch(label_id, n_samples=n_samples, model_kind=model_kind)
                    self._send_json(result)
                elif path == "/api/sample":
                    label_id = body.get("label_id", 0)
                    source = body.get("source", "gan")
                    self._send_json(runtime.sample_flow(label_id=label_id, source=source))
                elif path == "/api/classify":
                    features = body.get("features")
                    model_kind = body.get("model", "augmented")
                    self._send_json(runtime.classify_flow(features, model_kind=model_kind))
                elif path == "/api/evaluate":
                    from evaluate import run_evaluation
                    from generate_graphs import generate_all
                    samples = int(body.get("samples_per_class", 30000))
                    payload = run_evaluation(samples_per_class=samples)
                    generate_all()
                    runtime.reload_models()
                    self._send_json({"status": "ok", "metrics": payload})
                else:
                    self._send_json({"error": "Unknown endpoint"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return DashboardHandler


def start_server(host="127.0.0.1", port=8000, open_browser=True):
    runtime = IDSRuntime()
    server = ThreadingHTTPServer((host, port), make_handler(runtime))
    url = f"http://{host}:{port}"
    print(f"WGAN-IDS Dashboard running at {url}")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down WGAN-IDS Dashboard.")
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the WGAN-IDS Web UI/UX Dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    start_server(host=args.host, port=args.port, open_browser=not args.no_browser)
