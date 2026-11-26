"""
diagnose.py — Diagnose per-sample accuracy & feature correlations (Real vs AC-WGAN-GP).

Compares both Baseline XGBoost (real-only) and Proposed XGBoost (augmented)
against held-out real samples and freshly generated synthetic traffic.
"""

import os
import numpy as np
import torch

from config import (
    CLASS_MAP,
    FEATURE_COLUMNS,
    FEATURE_DIM,
    GAN_PATH,
    LATENT_DIM,
    NUM_CLASSES,
    STATS_PATH,
    XGB_AUG_PATH,
    XGB_PATH,
    datasets_available,
    load_dataset_splits,
    load_generator,
    load_global_stats,
    load_xgb_model,
    make_dmatrix,
    normalize_features,
)

TOP_FEATURES = ["Flow IAT Mean", "Bwd Pkts/s", "Fwd IAT Mean", "Init Fwd Win Byts", "Flow Byts/s"]
CORR_PAIRS = [(0, 1), (0, 2), (1, 3), (2, 4)]


def run_diagnostics(n_samples=1000):
    """Run per-class accuracy and correlation alignment diagnostics."""
    global_mean, global_std = load_global_stats(STATS_PATH)
    gan = load_generator(FEATURE_DIM, GAN_PATH)
    xgb_base = load_xgb_model(XGB_PATH) if os.path.exists(XGB_PATH) else None
    xgb_aug = load_xgb_model(XGB_AUG_PATH) if os.path.exists(XGB_AUG_PATH) else None

    X_test_norm, y_test = None, None
    if datasets_available():
        _, _, X_test_raw, y_test = load_dataset_splits(samples_per_class=25000, test_fraction=0.2, random_state=42)
        X_test_norm = normalize_features(X_test_raw, global_mean, global_std)

    top_idxs = [FEATURE_COLUMNS.index(f) for f in TOP_FEATURES]
    torch.manual_seed(42)

    print("=" * 72)
    print("PER-CLASS CORRELATION & PER-SAMPLE ACCURACY DIAGNOSTICS")
    print("=" * 72)

    for label_id in range(NUM_CLASSES):
        name = CLASS_MAP[label_id]
        z = torch.randn(n_samples, LATENT_DIM)
        lbls = torch.full((n_samples,), label_id, dtype=torch.long)
        with torch.no_grad():
            X_fake = gan(z, lbls).numpy().astype(np.float32)

        dm_fake = make_dmatrix(X_fake)
        print(f"\n[{name}]")

        if X_test_norm is not None:
            X_real = X_test_norm[y_test == label_id][:n_samples]
            dm_real = make_dmatrix(X_real)
            if xgb_base is not None:
                r_acc = (xgb_base.predict(dm_real).argmax(axis=1) == label_id).mean() * 100
                f_acc = (xgb_base.predict(dm_fake).argmax(axis=1) == label_id).mean() * 100
                print(f"  Baseline XGB  -> Real acc: {r_acc:5.1f}% | GAN acc: {f_acc:5.1f}%")
            if xgb_aug is not None:
                r_acc = (xgb_aug.predict(dm_real).argmax(axis=1) == label_id).mean() * 100
                f_acc = (xgb_aug.predict(dm_fake).argmax(axis=1) == label_id).mean() * 100
                print(f"  Proposed XGB  -> Real acc: {r_acc:5.1f}% | GAN acc: {f_acc:5.1f}%")

            print("  Feature correlations (Real vs GAN):")
            for i, j in CORR_PAIRS:
                fi, fj = top_idxs[i], top_idxs[j]
                c_real = float(np.corrcoef(X_real[:, fi], X_real[:, fj])[0, 1]) if np.std(X_real[:, fi]) > 1e-6 and np.std(X_real[:, fj]) > 1e-6 else 0.0
                c_fake = float(np.corrcoef(X_fake[:, fi], X_fake[:, fj])[0, 1]) if np.std(X_fake[:, fi]) > 1e-6 and np.std(X_fake[:, fj]) > 1e-6 else 0.0
                diff = abs(c_real - c_fake)
                flag = " ***" if diff > 0.25 else ""
                print(f"    {TOP_FEATURES[i][:15]:>15} x {TOP_FEATURES[j][:15]:<15}: real={c_real:+.3f} GAN={c_fake:+.3f} diff={diff:.3f}{flag}")
        else:
            if xgb_aug is not None:
                f_acc = (xgb_aug.predict(dm_fake).argmax(axis=1) == label_id).mean() * 100
                print(f"  Proposed XGB  -> GAN acc: {f_acc:5.1f}% (real CSVs not present locally)")


if __name__ == "__main__":
    run_diagnostics()
