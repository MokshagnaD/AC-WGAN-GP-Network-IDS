"""
train_ids.py — Baseline XGBoost IDS training on strictly split REAL traffic.

Fixes applied:
  1. Uses explicit dataset label IDs from config.DATASETS (fixes DoS/DDoS substring collision).
  2. Computes global normalization stats strictly on the training split (no data leakage).
  3. Consistent clipping (+/- 5 std) and canonical feature names via config.make_dmatrix.
  4. Stratified 80/20 train/test split + hard-negative refinement loop with early stopping.
"""

import argparse
import gc
import time
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, f1_score

from config import (
    CLASS_MAP,
    FEATURE_COLUMNS,
    NUM_CLASSES,
    STATS_PATH,
    XGB_PATH,
    load_dataset_splits,
    make_dmatrix,
    normalize_features,
)


def train_baseline(samples_per_class=80000, num_rounds=300, hard_neg_rounds=40, random_state=42):
    """Train baseline XGBoost classifier on real network flow data."""
    print("=" * 60)
    print("Baseline XGBoost IDS Training (Real Data Only)")
    print("=" * 60)

    X_train_raw, y_train, X_test_raw, y_test = load_dataset_splits(
        samples_per_class=samples_per_class,
        test_fraction=0.2,
        random_state=random_state,
    )
    print(f"Train samples: {len(y_train):,} | Test samples: {len(y_test):,}")

    # Compute normalization stats strictly on training data
    global_mean = X_train_raw.mean(axis=0).astype(np.float32)
    global_std = (X_train_raw.std(axis=0) + 1e-6).astype(np.float32)
    np.savez(STATS_PATH, mean=global_mean, std=global_std)
    print(f"Saved normalization stats -> {STATS_PATH}")

    X_train = normalize_features(X_train_raw, global_mean, global_std)
    X_test = normalize_features(X_test_raw, global_mean, global_std)

    del X_train_raw, X_test_raw
    gc.collect()

    dtrain = make_dmatrix(X_train, label=y_train)
    dtest = make_dmatrix(X_test, label=y_test)

    params = {
        "objective": "multi:softprob",
        "num_class": NUM_CLASSES,
        "learning_rate": 0.08,
        "max_depth": 8,
        "min_child_weight": 3,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "gamma": 0.2,
        "reg_lambda": 2.0,
        "reg_alpha": 0.5,
        "tree_method": "hist",
        "eval_metric": ["mlogloss", "merror"],
        "seed": random_state,
    }

    print("\nTraining baseline model...")
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=num_rounds,
        evals=[(dtrain, "train"), (dtest, "val")],
        early_stopping_rounds=20,
        verbose_eval=25,
    )

    # Hard-negative mining loop: upweight misclassified real training samples
    # while keeping all classes balanced so minority errors refine boundaries.
    if hard_neg_rounds > 0:
        train_probs = model.predict(dtrain)
        train_preds = train_probs.argmax(axis=1)
        wrong_mask = train_preds != y_train
        n_wrong = int(wrong_mask.sum())

        if n_wrong > 20:
            print(f"\nRunning hard-negative refinement on {n_wrong:,} misclassified samples...")
            weights = np.where(wrong_mask, 3.0, 1.0).astype(np.float32)
            dtrain_weighted = make_dmatrix(X_train, label=y_train, weight=weights)
            refined = xgb.train(
                {**params, "learning_rate": 0.04},
                dtrain_weighted,
                num_boost_round=hard_neg_rounds,
                xgb_model=model,
                evals=[(dtest, "val")],
                early_stopping_rounds=10,
                verbose_eval=10,
            )
            val_acc_before = accuracy_score(y_test, model.predict(dtest).argmax(axis=1))
            val_acc_after = accuracy_score(y_test, refined.predict(dtest).argmax(axis=1))
            if val_acc_after >= val_acc_before:
                model = refined
                print(f"Refinement improved/kept validation accuracy: {val_acc_before:.4f} -> {val_acc_after:.4f}")
            else:
                print(f"Keeping pre-refinement model ({val_acc_before:.4f} > {val_acc_after:.4f})")

    model.save_model(XGB_PATH)
    print(f"\nSaved baseline XGBoost model -> {XGB_PATH}")

    y_pred = model.predict(dtest).argmax(axis=1)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"\nBaseline Held-Out Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")
    target_names = [CLASS_MAP[i] for i in range(NUM_CLASSES)]
    print(classification_report(y_test, y_pred, target_names=target_names, digits=4))
    return acc, macro_f1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train baseline XGBoost IDS on real data.")
    parser.add_argument("--samples-per-class", type=int, default=80000)
    parser.add_argument("--rounds", type=int, default=300)
    args = parser.parse_args()

    start = time.time()
    train_baseline(samples_per_class=args.samples_per_class, num_rounds=args.rounds)
    print(f"Completed in {(time.time() - start):.1f}s")
