"""
generate_graphs.py — Generate publication-ready evaluation & training figures into results/.

Consolidates generate_paper_graphs.py and plot_epoch_accuracy.py:
  1. results/metrics_comparison.png/.pdf (Baseline vs Proposed metrics bar chart)
  2. results/confusion_matrix_baseline.png/.pdf
  3. results/confusion_matrix_proposed.png/.pdf
  4. results/epoch_vs_accuracy.png/.pdf (from results/training_history.json)
  5. results/epoch_vs_loss.png/.pdf (from results/training_history.json)
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from config import CLASS_MAP, NUM_CLASSES, RESULTS_DIR

plt.rcParams.update({"font.size": 11, "axes.labelsize": 13, "axes.titlesize": 14})


def save_fig(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(RESULTS_DIR, f"{stem}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(real_eval):
    base = real_eval.get("baseline")
    prop = real_eval.get("proposed")
    if not base or not prop:
        print("Skipping metrics_comparison (missing baseline or proposed real evaluation).")
        return

    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    base_scores = [base["accuracy"], base["precision_macro"], base["recall_macro"], base["f1_macro"]]
    prop_scores = [prop["accuracy"], prop["precision_macro"], prop["recall_macro"], prop["f1_macro"]]

    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5.5))
    r1 = ax.bar(x - width / 2, base_scores, width, label="Baseline IDS (Real Only)", color="#64748b")
    r2 = ax.bar(x + width / 2, prop_scores, width, label="Proposed WGAN-IDS (Augmented)", color="#0284c7")

    min_val = max(0.0, min(base_scores + prop_scores) - 0.05)
    ax.set_ylim([min_val, 1.015])
    ax.set_ylabel("Score")
    ax.set_title("Held-Out Real Data Performance: Baseline vs Proposed WGAN-IDS")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for rects in (r1, r2):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    save_fig(fig, "metrics_comparison")


def plot_confusion_matrices(real_eval):
    class_names = [CLASS_MAP[i] for i in range(NUM_CLASSES)]
    configs = [
        ("baseline", "Confusion Matrix: Baseline IDS (Real Only)", "confusion_matrix_baseline"),
        ("proposed", "Confusion Matrix: Proposed WGAN-IDS (Augmented)", "confusion_matrix_proposed"),
    ]
    for key, title, stem in configs:
        data = real_eval.get(key)
        if not data or "confusion_matrix" not in data:
            continue
        cm = np.array(data["confusion_matrix"], dtype=np.float64)
        row_sums = np.clip(cm.sum(axis=1, keepdims=True), 1.0, None)
        cm_perc = cm / row_sums

        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(
            cm_perc,
            annot=True,
            fmt=".2%",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_ylabel("True Class")
        ax.set_xlabel("Predicted Class")
        ax.set_title(title)
        plt.xticks(rotation=30)
        save_fig(fig, stem)


def plot_training_curves():
    history_path = os.path.join(RESULTS_DIR, "training_history.json")
    if not os.path.exists(history_path):
        print(f"Skipping epoch curves ({history_path} not found).")
        return

    with open(history_path, "r", encoding="utf-8") as f:
        hist = json.load(f)

    epochs = range(1, len(hist["Train"]["merror"]) + 1)
    train_acc = [1.0 - v for v in hist["Train"]["merror"]]
    real_acc = [1.0 - v for v in hist["RealVal"]["merror"]]
    gan_acc = [1.0 - v for v in hist["GANVal"]["merror"]]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(epochs, train_acc, label="Training Accuracy", linewidth=2, color="#16a34a")
    ax.plot(epochs, real_acc, label="Held-Out Real Val Accuracy", linewidth=2, color="#0284c7", linestyle="--")
    ax.plot(epochs, gan_acc, label="Fresh GAN Val Accuracy", linewidth=2, color="#9333ea", linestyle=":")
    ax.set_xlabel("Boosting Round")
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Accuracy Across Boosting Rounds (Proposed WGAN-IDS)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    save_fig(fig, "epoch_vs_accuracy")

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(epochs, hist["Train"]["mlogloss"], label="Training Log-Loss", linewidth=2, color="#dc2626")
    ax.plot(epochs, hist["RealVal"]["mlogloss"], label="Held-Out Real Val Log-Loss", linewidth=2, color="#0284c7", linestyle="--")
    ax.plot(epochs, hist["GANVal"]["mlogloss"], label="Fresh GAN Val Log-Loss", linewidth=2, color="#9333ea", linestyle=":")
    ax.set_xlabel("Boosting Round")
    ax.set_ylabel("Multiclass Log-Loss")
    ax.set_title("Model Log-Loss Across Boosting Rounds (Proposed WGAN-IDS)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    save_fig(fig, "epoch_vs_loss")


def generate_all():
    metrics_path = os.path.join(RESULTS_DIR, "evaluation_metrics.json")
    if not os.path.exists(metrics_path):
        from evaluate import run_evaluation
        payload = run_evaluation()
    else:
        with open(metrics_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

    real_eval = payload.get("real_evaluation", {})
    plot_metrics_comparison(real_eval)
    plot_confusion_matrices(real_eval)
    plot_training_curves()
    print(f"Generated publication graphs in {RESULTS_DIR}")


if __name__ == "__main__":
    generate_all()
