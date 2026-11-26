"""
evaluate.py — Comprehensive evaluation of the AC-WGAN-GP + XGBoost IDS pipeline.

Evaluates:
  1. GAN Quality: per-class diversity (std ratio), mean error, uniqueness, correlation MAE.
  2. Real-Data IDS Performance: Baseline vs Proposed XGBoost on strictly held-out real test split.
  3. End-to-End Synthetic Traffic: Per-sample & batch accuracy for GAN -> XGBoost across all 6 classes.

Saves:
  - results/evaluation_report.txt
  - results/evaluation_metrics.json
"""

import argparse
import json
import os
import time
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import (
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
    load_dataset_splits,
    load_generator,
    load_global_stats,
    load_xgb_model,
    make_dmatrix,
    normalize_features,
)

N_EVAL_SAMPLES = 1000


def _corr_matrix(arr):
    centered = arr - arr.mean(axis=0, keepdims=True)
    std = np.clip(centered.std(axis=0, keepdims=True), 1e-2, None)
    normed = centered / std
    return (normed.T @ normed) / max(len(arr), 1)


def evaluate_gan_quality(gan, global_mean, global_std, X_test_norm=None, y_test=None):
    """Test 1: Per-class GAN diversity, uniqueness, and correlation alignment."""
    print("=" * 64)
    print("TEST 1: AC-WGAN-GP SYNTHETIC TRAFFIC QUALITY")
    print("=" * 64)

    results = []
    torch.manual_seed(42)

    for label_id, name in CLASS_MAP.items():
        z = torch.randn(N_EVAL_SAMPLES, LATENT_DIM)
        labels = torch.full((N_EVAL_SAMPLES,), label_id, dtype=torch.long)
        with torch.no_grad():
            fake = gan(z, labels).numpy().astype(np.float32)

        fake_std = float(np.std(fake, axis=0).mean())
        unique_ratio = float(len(np.unique(np.round(fake, 2), axis=0)) / len(fake))

        if X_test_norm is not None and y_test is not None:
            real = X_test_norm[y_test == label_id][:2000]
            real_std = float(np.std(real, axis=0).mean())
            std_ratio = fake_std / (real_std + 1e-8)
            mean_err = float(np.abs(fake.mean(axis=0) - real.mean(axis=0)).mean())
            corr_mae = float(np.mean(np.abs(_corr_matrix(real) - _corr_matrix(fake))))
            quality = "GOOD" if std_ratio >= 0.5 and unique_ratio >= 0.90 and corr_mae < 0.20 else "WARN"
        else:
            real_std = None
            std_ratio = None
            mean_err = None
            corr_mae = None
            quality = "GOOD" if fake_std >= 0.15 and unique_ratio >= 0.90 else "WARN"

        row = {
            "label_id": label_id,
            "class": name,
            "fake_std": round(fake_std, 4),
            "real_std": round(real_std, 4) if real_std is not None else None,
            "std_ratio": round(std_ratio, 3) if std_ratio is not None else None,
            "mean_error": round(mean_err, 4) if mean_err is not None else None,
            "corr_mae": round(corr_mae, 4) if corr_mae is not None else None,
            "unique_pct": round(unique_ratio * 100.0, 1),
            "quality": quality,
        }
        results.append(row)

        if std_ratio is not None:
            print(
                f"  {name:<12} std_ratio={std_ratio:.3f} | corr_mae={corr_mae:.4f} | "
                f"mean_err={mean_err:.4f} | unique={unique_ratio*100:.1f}% [{quality}]"
            )
        else:
            print(f"  {name:<12} fake_std={fake_std:.4f} | unique={unique_ratio*100:.1f}% [{quality}]")

    return results


def _score_real_model(booster, dtest, y_test, title):
    probs = booster.predict(dtest)
    y_pred = probs.argmax(axis=1)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=list(range(NUM_CLASSES))).tolist()

    per_class = {}
    print(f"\n  [{title}]")
    print(f"  {'Class':<12} {'Correct':>9} {'Total':>8} {'Accuracy':>10}")
    print(f"  {'-'*12} {'-'*9} {'-'*8} {'-'*10}")
    for lid in range(NUM_CLASSES):
        mask = y_test == lid
        total = int(mask.sum())
        correct = int((y_pred[mask] == lid).sum()) if total else 0
        c_acc = correct / total if total else 0.0
        per_class[CLASS_MAP[lid]] = {"correct": correct, "total": total, "accuracy": round(c_acc, 4)}
        print(f"  {CLASS_MAP[lid]:<12} {correct:>9,} {total:>8,} {c_acc:>9.2%}")

    print(f"  Overall Acc: {acc:.4f} | Macro Prec: {prec:.4f} | Macro Rec: {rec:.4f} | Macro F1: {f1:.4f}")
    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "f1_macro": round(f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "report": classification_report(
            y_test, y_pred, target_names=[CLASS_MAP[i] for i in range(NUM_CLASSES)], digits=4, zero_division=0
        ),
    }


def evaluate_real_models(baseline_xgb, augmented_xgb, X_test_norm, y_test):
    """Test 2: Compare Baseline vs Proposed XGBoost on strictly held-out real traffic."""
    print("\n" + "=" * 64)
    print("TEST 2: HELD-OUT REAL DATA EVALUATION (BASELINE VS PROPOSED)")
    print("=" * 64)

    dtest = make_dmatrix(X_test_norm, label=y_test)
    metrics = {}
    if baseline_xgb is not None:
        metrics["baseline"] = _score_real_model(baseline_xgb, dtest, y_test, "Baseline XGBoost (Real Only)")
    if augmented_xgb is not None:
        metrics["proposed"] = _score_real_model(augmented_xgb, dtest, y_test, "Proposed WGAN-IDS (Augmented)")
    return metrics


def evaluate_end_to_end(gan, booster, title="Proposed WGAN-IDS"):
    """Test 3: Per-sample and batch-level GAN -> XGBoost classification across all classes."""
    print("\n" + "=" * 64)
    print(f"TEST 3: END-TO-END SYNTHETIC CLASSIFICATION ({title})")
    print("=" * 64)

    torch.manual_seed(123)
    per_class = []
    all_true, all_pred = [], []

    for label_id, name in CLASS_MAP.items():
        z = torch.randn(N_EVAL_SAMPLES, LATENT_DIM)
        labels = torch.full((N_EVAL_SAMPLES,), label_id, dtype=torch.long)
        with torch.no_grad():
            fake = gan(z, labels).numpy().astype(np.float32)

        dtest = make_dmatrix(fake)
        probs = booster.predict(dtest)
        preds = probs.argmax(axis=1)

        sample_acc = float((preds == label_id).mean())
        mean_probs = probs.mean(axis=0)
        top_pred = int(np.argmax(mean_probs))
        top_prob = float(mean_probs[top_pred])
        target_conf = float(mean_probs[label_id])

        all_true.append(np.full(N_EVAL_SAMPLES, label_id, dtype=np.int64))
        all_pred.append(preds)

        row = {
            "label_id": label_id,
            "class": name,
            "sample_accuracy": round(sample_acc, 4),
            "batch_pred_class": CLASS_MAP[top_pred],
            "batch_pred_prob": round(top_prob, 4),
            "target_class_prob": round(target_conf, 4),
            "match": bool(top_pred == label_id),
        }
        per_class.append(row)
        flag = "OK" if sample_acc >= 0.80 and top_pred == label_id else "WARN"
        print(
            f"  {name:<12} -> pred={CLASS_MAP[top_pred]:<12} "
            f"sample_acc={sample_acc:>6.1%} | conf={target_conf:.4f} [{flag}]"
        )

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    overall_sample_acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    batch_acc = sum(1 for r in per_class if r["match"]) / len(per_class)

    print(
        f"\n  Per-Sample Synthetic Acc: {overall_sample_acc:.2%} | "
        f"Macro F1: {macro_f1:.4f} | Batch Match: {int(batch_acc * len(per_class))}/{len(per_class)}"
    )
    return {
        "overall_sample_accuracy": round(overall_sample_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "batch_match_accuracy": round(batch_acc, 4),
        "per_class": per_class,
    }


def save_reports(payload):
    """Write evaluation_metrics.json and evaluation_report.txt."""
    json_path = os.path.join(RESULTS_DIR, "evaluation_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    txt_path = os.path.join(RESULTS_DIR, "evaluation_report.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 64 + "\n")
        f.write("AC-WGAN-GP + XGBOOST IDS EVALUATION REPORT\n")
        f.write(f"Generated: {payload['generated_at']}\n")
        f.write("=" * 64 + "\n\n")

        f.write("1. GAN QUALITY\n" + "-" * 40 + "\n")
        for r in payload["gan_quality"]:
            f.write(
                f"  {r['class']:<12} std_ratio={r['std_ratio']} corr_mae={r['corr_mae']} "
                f"unique={r['unique_pct']}% [{r['quality']}]\n"
            )

        if payload["real_evaluation"]:
            f.write("\n2. HELD-OUT REAL DATA EVALUATION\n" + "-" * 40 + "\n")
            for key, m in payload["real_evaluation"].items():
                f.write(
                    f"  {key.upper():<10} Acc={m['accuracy']:.4f} Prec={m['precision_macro']:.4f} "
                    f"Rec={m['recall_macro']:.4f} F1={m['f1_macro']:.4f}\n"
                )

        f.write("\n3. END-TO-END SYNTHETIC EVALUATION (GAN -> XGBOOST)\n" + "-" * 40 + "\n")
        for key, e2e in payload["end_to_end"].items():
            f.write(
                f"  {key.upper():<10} SampleAcc={e2e['overall_sample_accuracy']:.4f} "
                f"MacroF1={e2e['macro_f1']:.4f} BatchAcc={e2e['batch_match_accuracy']:.4f}\n"
            )
            for row in e2e["per_class"]:
                f.write(
                    f"    {row['class']:<12} -> {row['batch_pred_class']:<12} "
                    f"sample_acc={row['sample_accuracy']:.2%} conf={row['target_class_prob']:.4f}\n"
                )

    print(f"\nSaved evaluation reports -> {txt_path} & {json_path}")


def run_evaluation(samples_per_class=80000):
    """Run all evaluation stages and save JSON + text reports."""
    start = time.time()
    global_mean, global_std = load_global_stats(STATS_PATH)
    gan = load_generator(FEATURE_DIM, GAN_PATH)

    baseline_xgb = load_xgb_model(XGB_PATH) if os.path.exists(XGB_PATH) else None
    augmented_xgb = load_xgb_model(XGB_AUG_PATH) if os.path.exists(XGB_AUG_PATH) else None

    X_test_norm, y_test = None, None
    if datasets_available():
        _, _, X_test_raw, y_test = load_dataset_splits(
            samples_per_class=samples_per_class,
            test_fraction=0.2,
            random_state=42,
        )
        X_test_norm = normalize_features(X_test_raw, global_mean, global_std)

    gan_quality = evaluate_gan_quality(gan, global_mean, global_std, X_test_norm, y_test)
    real_eval = (
        evaluate_real_models(baseline_xgb, augmented_xgb, X_test_norm, y_test)
        if X_test_norm is not None
        else {}
    )

    e2e = {}
    if baseline_xgb is not None:
        e2e["baseline"] = evaluate_end_to_end(gan, baseline_xgb, "Baseline XGBoost")
    if augmented_xgb is not None:
        e2e["proposed"] = evaluate_end_to_end(gan, augmented_xgb, "Proposed WGAN-IDS")

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "feature_dim": FEATURE_DIM,
        "num_classes": NUM_CLASSES,
        "gan_quality": gan_quality,
        "real_evaluation": real_eval,
        "end_to_end": e2e,
    }
    save_reports(payload)
    print(f"Evaluation completed in {time.time() - start:.1f}s")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate AC-WGAN-GP + XGBoost IDS pipeline.")
    parser.add_argument("--samples-per-class", type=int, default=80000)
    args = parser.parse_args()
    run_evaluation(samples_per_class=args.samples_per_class)
