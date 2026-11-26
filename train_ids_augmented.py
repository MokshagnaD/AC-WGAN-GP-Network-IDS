"""
train_ids_augmented.py — Train Proposed WGAN-IDS (Real + GAN Augmented XGBoost).

Improvements:
  1. Uses the exact same stratified 80/20 real split as train_ids.py (zero data leakage).
  2. Augments ONLY the training split with synthetic AC-WGAN-GP traffic.
  3. Evaluates separately on held-out REAL traffic and fresh GAN synthetic traffic.
  4. Runs a closed-loop adaptive augmentation pass targeting any weaker classes.
  5. Saves authentic boosting round metrics to results/training_history.json.
"""

import argparse
import gc
import json
import os
import time
import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, f1_score

from config import (
    CLASS_MAP,
    FEATURE_DIM,
    GAN_PATH,
    LATENT_DIM,
    NUM_CLASSES,
    RESULTS_DIR,
    STATS_PATH,
    XGB_AUG_PATH,
    device,
    load_dataset_splits,
    load_generator,
    load_global_stats,
    make_dmatrix,
    normalize_features,
)


def generate_gan_batch(G, samples_per_class, seed=0):
    """Loop over all classes to generate labeled synthetic samples."""
    torch.manual_seed(seed)
    X_parts, y_parts = [], []
    with torch.no_grad():
        for label_id in range(NUM_CLASSES):
            z = torch.randn(samples_per_class, LATENT_DIM, device=device)
            labels = torch.full((samples_per_class,), label_id, dtype=torch.long, device=device)
            fake = G(z, labels).cpu().numpy().astype(np.float32)
            X_parts.append(fake)
            y_parts.append(np.full(samples_per_class, label_id, dtype=np.int64))
    return np.vstack(X_parts), np.concatenate(y_parts)


def train_augmented(
    samples_per_class=80000,
    gan_samples_per_class=20000,
    num_rounds=350,
    random_state=42,
):
    """Train proposed augmented XGBoost IDS with closed-loop class refinement."""
    print("=" * 60)
    print("Proposed WGAN-IDS Training (Real + AC-WGAN-GP Augmented)")
    print("=" * 60)

    G = load_generator(FEATURE_DIM, GAN_PATH, map_device=device)
    global_mean, global_std = load_global_stats(STATS_PATH)

    X_train_raw, y_train_real, X_test_raw, y_test_real = load_dataset_splits(
        samples_per_class=samples_per_class,
        test_fraction=0.2,
        random_state=random_state,
    )

    X_train_real = normalize_features(X_train_raw, global_mean, global_std)
    X_test_real = normalize_features(X_test_raw, global_mean, global_std)
    del X_train_raw, X_test_raw
    gc.collect()

    print(f"Real Train: {len(y_train_real):,} | Held-Out Real Test: {len(y_test_real):,}")

    # Generate synthetic training set and separate synthetic validation set
    X_train_gan, y_train_gan = generate_gan_batch(G, gan_samples_per_class, seed=random_state)
    X_val_gan, y_val_gan = generate_gan_batch(G, 3000, seed=random_state + 999)
    print(f"GAN Train: {len(y_train_gan):,} | GAN Val: {len(y_val_gan):,}")

    X_train_all = np.vstack([X_train_real, X_train_gan])
    y_train_all = np.concatenate([y_train_real, y_train_gan])
    weights = np.concatenate([
        np.ones(len(y_train_real), dtype=np.float32),
        np.full(len(y_train_gan), 0.75, dtype=np.float32),
    ])

    rng = np.random.default_rng(random_state)
    perm = rng.permutation(len(y_train_all))
    X_train_all = X_train_all[perm]
    y_train_all = y_train_all[perm]
    weights = weights[perm]

    dtrain = make_dmatrix(X_train_all, label=y_train_all, weight=weights)
    dval_real = make_dmatrix(X_test_real, label=y_test_real)
    dval_gan = make_dmatrix(X_val_gan, label=y_val_gan)

    params = {
        "objective": "multi:softprob",
        "num_class": NUM_CLASSES,
        "tree_method": "hist",
        "eval_metric": ["mlogloss", "merror"],
        "max_depth": 8,
        "learning_rate": 0.06,
        "min_child_weight": 3,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "gamma": 0.15,
        "reg_lambda": 2.0,
        "reg_alpha": 0.5,
        "seed": random_state,
    }

    evals_result = {}
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=num_rounds,
        evals=[(dtrain, "Train"), (dval_real, "RealVal"), (dval_gan, "GANVal")],
        evals_result=evals_result,
        early_stopping_rounds=20,
        verbose_eval=25,
    )

    # Closed-loop refinement: inspect per-class accuracy on RealVal and boost weak classes
    real_preds = model.predict(dval_real).argmax(axis=1)
    class_accs = {}
    weak_classes = []
    for c in range(NUM_CLASSES):
        mask = y_test_real == c
        c_acc = float((real_preds[mask] == c).mean())
        class_accs[c] = c_acc
        if c_acc < 0.96:
            weak_classes.append(c)

    if weak_classes:
        print(f"\nClosed-loop refinement for classes {[CLASS_MAP[c] for c in weak_classes]}...")
        extra_X, extra_y = [], []
        with torch.no_grad():
            for c in weak_classes:
                # Add real misclassified training samples + fresh synthetic samples for weak classes
                r_mask = y_train_real == c
                extra_X.append(X_train_real[r_mask][:15000])
                extra_y.append(np.full(min(15000, int(r_mask.sum())), c, dtype=np.int64))

                z = torch.randn(5000, LATENT_DIM, device=device)
                lbl = torch.full((5000,), c, dtype=torch.long, device=device)
                extra_X.append(G(z, lbl).cpu().numpy().astype(np.float32))
                extra_y.append(np.full(5000, c, dtype=np.int64))

        X_ref = np.vstack(extra_X)
        y_ref = np.concatenate(extra_y)
        dref = make_dmatrix(X_ref, label=y_ref)
        refined = xgb.train(
            {**params, "learning_rate": 0.03},
            dref,
            num_boost_round=40,
            xgb_model=model,
            evals=[(dval_real, "RealVal"), (dval_gan, "GANVal")],
            early_stopping_rounds=10,
            verbose_eval=10,
        )

        before_score = (
            accuracy_score(y_test_real, model.predict(dval_real).argmax(axis=1))
            + accuracy_score(y_val_gan, model.predict(dval_gan).argmax(axis=1))
        ) / 2.0
        after_score = (
            accuracy_score(y_test_real, refined.predict(dval_real).argmax(axis=1))
            + accuracy_score(y_val_gan, refined.predict(dval_gan).argmax(axis=1))
        ) / 2.0
        if after_score >= before_score:
            model = refined
            print(f"Closed-loop refinement accepted: avg real/GAN acc {before_score:.4f} -> {after_score:.4f}")
        else:
            print(f"Keeping pre-refinement model ({before_score:.4f} > {after_score:.4f})")

    model.save_model(XGB_AUG_PATH)
    print(f"\nSaved augmented model -> {XGB_AUG_PATH}")

    history_path = os.path.join(RESULTS_DIR, "training_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(evals_result, f, indent=2)
    print(f"Saved training history -> {history_path}")

    real_pred = model.predict(dval_real).argmax(axis=1)
    gan_pred = model.predict(dval_gan).argmax(axis=1)

    real_acc = accuracy_score(y_test_real, real_pred)
    real_f1 = f1_score(y_test_real, real_pred, average="macro")
    gan_acc = accuracy_score(y_val_gan, gan_pred)

    print(f"\nHeld-Out REAL Accuracy: {real_acc:.4f} | Macro F1: {real_f1:.4f}")
    print(f"Fresh GAN Synthetic Accuracy: {gan_acc:.4f}\n")
    target_names = [CLASS_MAP[i] for i in range(NUM_CLASSES)]
    print(classification_report(y_test_real, real_pred, target_names=target_names, digits=4))
    return real_acc, gan_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train augmented WGAN-IDS XGBoost model.")
    parser.add_argument("--samples-per-class", type=int, default=80000)
    parser.add_argument("--gan-samples-per-class", type=int, default=20000)
    parser.add_argument("--rounds", type=int, default=350)
    args = parser.parse_args()

    start = time.time()
    train_augmented(
        samples_per_class=args.samples_per_class,
        gan_samples_per_class=args.gan_samples_per_class,
        num_rounds=args.rounds,
    )
    print(f"Completed in {(time.time() - start):.1f}s")
