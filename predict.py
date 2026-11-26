"""
predict.py — Generate synthetic network traffic with AC-WGAN-GP and classify with XGBoost.

Works standalone without raw CSV datasets (uses config.FEATURE_COLUMNS and models/).

Usage:
    python predict.py                         # predict all 6 classes (500 samples each)
    python predict.py 1 4                     # predict Bot & BruteForce
    python predict.py --classes 0 1 5 --samples 1000 --loop 3 --delay 0.5
"""

import argparse
import sys
import time
import numpy as np
import pandas as pd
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
    denormalize_features,
    load_generator,
    load_global_stats,
    load_xgb_model,
    make_dmatrix,
)


def generate_samples(gan, label_id, n_samples=500, seed=None):
    """Generate normalized synthetic network flows for a given class label."""
    if seed is not None:
        torch.manual_seed(seed)
    z = torch.randn(n_samples, LATENT_DIM)
    labels = torch.full((n_samples,), label_id, dtype=torch.long)
    with torch.no_grad():
        fake = gan(z, labels).numpy().astype(np.float32)
    return pd.DataFrame(fake, columns=FEATURE_COLUMNS)


def predict_class(gan, xgb_model, label_id, n_samples=500, global_mean=None, global_std=None, denorm=False):
    """Generate traffic for one attack class and classify every sample with XGBoost."""
    class_name = CLASS_MAP[label_id]
    df_norm = generate_samples(gan, label_id, n_samples=n_samples)
    diversity = float(df_norm.std().mean())

    dtest = make_dmatrix(df_norm)
    probs = xgb_model.predict(dtest)
    preds = probs.argmax(axis=1)

    sample_acc = float((preds == label_id).mean())
    mean_probs = probs.mean(axis=0)
    top_idx = np.argsort(mean_probs)[::-1]
    top_pred = int(top_idx[0])

    print(f"\n{'='*56}")
    print(f"Class: {class_name} (label={label_id}) | Samples={n_samples} | Diversity(std)={diversity:.4f}")
    print(f"{'='*56}")
    print(f"  {'Class':<14} {'Mean Prob':>10} {'Sample Share':>14}")
    print(f"  {'-'*14} {'-'*10} {'-'*14}")
    for idx in top_idx:
        if idx >= NUM_CLASSES:
            continue
        share = float((preds == idx).mean())
        mark = " <-- target" if idx == label_id else ""
        print(f"  {CLASS_MAP[idx]:<14} {mean_probs[idx]:>10.4f} {share:>13.1%}{mark}")

    if denorm and global_mean is not None and global_std is not None:
        raw_df = pd.DataFrame(denormalize_features(df_norm.values, global_mean, global_std), columns=FEATURE_COLUMNS)
        print(
            f"  Sample Raw Flow Preview: FlowDur={raw_df['Flow Duration'].mean():.1f}, "
            f"PktLenMean={raw_df['Pkt Len Mean'].mean():.1f}, FlowByts/s={raw_df['Flow Byts/s'].mean():.1f}"
        )

    matched = top_pred == label_id
    status = "PASS" if matched else "MISMATCH"
    print(f"  Result [{status}]: top={CLASS_MAP[top_pred]} ({mean_probs[top_pred]:.4f}), per-sample acc={sample_acc:.1%}")

    return {
        "class": class_name,
        "label_id": label_id,
        "top_pred": CLASS_MAP[top_pred],
        "top_prob": float(mean_probs[top_pred]),
        "sample_accuracy": sample_acc,
        "diversity": diversity,
        "match": matched,
    }


def run_prediction_loop(labels, n_samples=500, model_kind="augmented", loops=1, delay=0.5, denorm=False):
    """Run 1 or more continuous generation + classification loops."""
    xgb_path = XGB_AUG_PATH if model_kind == "augmented" else XGB_PATH
    xgb_model = load_xgb_model(xgb_path)
    gan = load_generator(FEATURE_DIM, GAN_PATH)
    global_mean, global_std = load_global_stats(STATS_PATH)

    print(f"Loaded GAN: {GAN_PATH}")
    print(f"Loaded XGBoost ({model_kind}): {xgb_path}")

    iteration = 0
    cumulative_correct = 0
    cumulative_total = 0

    try:
        while loops == 0 or iteration < loops:
            iteration += 1
            if loops != 1:
                print(f"\n>>> LOOP ITERATION {iteration}" + (f"/{loops}" if loops > 0 else " (Ctrl+C to stop)"))

            iter_results = []
            for lbl in labels:
                if lbl not in CLASS_MAP:
                    print(f"Skipping unknown class label: {lbl}")
                    continue
                res = predict_class(
                    gan,
                    xgb_model,
                    lbl,
                    n_samples=n_samples,
                    global_mean=global_mean,
                    global_std=global_std,
                    denorm=denorm,
                )
                iter_results.append(res)

            correct = sum(1 for r in iter_results if r["match"])
            total = len(iter_results)
            avg_sample_acc = float(np.mean([r["sample_accuracy"] for r in iter_results])) if iter_results else 0.0
            cumulative_correct += correct
            cumulative_total += total

            print(f"\n{'-'*56}")
            print(
                f"Iteration {iteration} Summary: Batch Match {correct}/{total} ({(correct/max(total,1)):.0%}) | "
                f"Avg Per-Sample Acc: {avg_sample_acc:.1%}"
            )
            if loops != 1:
                print(
                    f"Cumulative Batch Match: {cumulative_correct}/{cumulative_total} "
                    f"({cumulative_correct/max(cumulative_total,1):.1%})"
                )

            if (loops == 0 or iteration < loops) and delay > 0:
                time.sleep(delay)
    except KeyboardInterrupt:
        print("\nStopped continuous prediction loop cleanly.")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="AC-WGAN-GP + XGBoost synthetic traffic predictor.")
    parser.add_argument("positional_classes", nargs="*", type=int, help="Optional class IDs (0-5)")
    parser.add_argument("--classes", nargs="+", type=int, help="Class IDs (0-5) to generate and classify")
    parser.add_argument("--samples", type=int, default=500, help="Synthetic samples per class (default: 500)")
    parser.add_argument("--model", choices=["augmented", "baseline"], default="augmented")
    parser.add_argument("--loop", type=int, default=1, help="Number of loop iterations (0 = run continuously)")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds between loop iterations")
    parser.add_argument("--denorm", action="store_true", help="Print denormalized traffic feature preview")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    chosen = args.classes if args.classes is not None else (args.positional_classes or list(range(NUM_CLASSES)))
    run_prediction_loop(
        labels=chosen,
        n_samples=args.samples,
        model_kind=args.model,
        loops=args.loop,
        delay=args.delay,
        denorm=args.denorm,
    )
