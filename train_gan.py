"""
train_gan.py — AC-WGAN-GP training with vectorized per-class correlation & moment matching.

Fixes applied:
  1. Uses models/global_stats.npz (via config.STATS_PATH) instead of obsolete ids_models2/.
  2. Trains strictly on the training split (never sees held-out test data).
  3. Uses class-balanced mini-batches (96 samples/class) with vectorized per-class
     correlation loss + moment matching (preserves class-specific covariance).
  4. Numerically safe correlation matrix (no explosion on near-constant flag features).
  5. Saves best EMA checkpoint immediately whenever validation CorrMAE improves.
"""

import argparse
import copy
import gc
import time
import numpy as np
import torch
import torch.autograd as autograd
import torch.nn as nn

from config import (
    CLASS_MAP,
    Critic,
    FEATURE_DIM,
    GAN_PATH,
    Generator,
    LAMBDA_CLS,
    LAMBDA_CORR,
    LAMBDA_GP,
    LATENT_DIM,
    LR_C,
    LR_G,
    NUM_CLASSES,
    STATS_PATH,
    device,
    load_dataset_splits,
    load_global_stats,
    normalize_features,
)

LAMBDA_MOMENT = 1.5
EMA_DECAY = 0.999


def safe_corr_matrix_batched(x):
    """Compute correlation matrices for shape (C, N, D) -> (C, D, D) safely."""
    centered = x - x.mean(dim=1, keepdim=True)
    std = torch.clamp(centered.std(dim=1, keepdim=True, unbiased=False), min=1e-2)
    normed = centered / std
    return torch.bmm(normed.transpose(1, 2), normed) / max(x.size(1), 1)


def per_class_alignment_loss(real, fake, per_cls_bs):
    """Vectorized per-class correlation and mean/std alignment across all classes."""
    r = real.view(NUM_CLASSES, per_cls_bs, FEATURE_DIM)
    f = fake.view(NUM_CLASSES, per_cls_bs, FEATURE_DIM)

    corr_loss = torch.mean((safe_corr_matrix_batched(r) - safe_corr_matrix_batched(f)) ** 2)
    mean_err = torch.mean(torch.abs(r.mean(dim=1) - f.mean(dim=1)))
    std_err = torch.mean(torch.abs(r.std(dim=1, unbiased=False) - f.std(dim=1, unbiased=False)))
    return corr_loss, mean_err + std_err


def gradient_penalty(critic, real, fake, labels):
    """Compute WGAN-GP gradient penalty on interpolated samples."""
    alpha = torch.rand(real.size(0), 1, device=device)
    interpolated = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    scores = critic.score_only(interpolated, labels)

    grad = autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
    )[0]
    return ((grad.norm(2, dim=1) - 1.0) ** 2).mean()


def update_ema(ema_model, model, decay=EMA_DECAY):
    """Update exponential moving average of generator weights."""
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def evaluate_gan_checkpoint(G_eval, X_np, y_np, n_samples=600):
    """Evaluate per-class diversity ratio and correlation MAE against real training data."""
    G_eval.eval()
    corr_errors = []
    std_ratios = []

    with torch.no_grad():
        for c in range(NUM_CLASSES):
            real_c = X_np[y_np == c]
            if len(real_c) > n_samples:
                idx = np.random.default_rng(42 + c).choice(len(real_c), n_samples, replace=False)
                real_c = real_c[idx]

            z = torch.randn(n_samples, LATENT_DIM, device=device)
            labels = torch.full((n_samples,), c, dtype=torch.long, device=device)
            fake_c = G_eval(z, labels).cpu().numpy()

            real_std = np.std(real_c, axis=0).mean()
            fake_std = np.std(fake_c, axis=0).mean()
            std_ratios.append(fake_std / (real_std + 1e-6))

            r_corr = safe_corr_matrix_batched(torch.from_numpy(real_c).unsqueeze(0)).squeeze(0).numpy()
            f_corr = safe_corr_matrix_batched(torch.from_numpy(fake_c).unsqueeze(0)).squeeze(0).numpy()
            corr_errors.append(np.mean(np.abs(r_corr - f_corr)))

    G_eval.train()
    return float(np.mean(corr_errors)), float(np.mean(std_ratios)), std_ratios


def train_gan(epochs=25, samples_per_class=15000, per_cls_bs=96, n_critic=2, random_state=42):
    """Train AC-WGAN-GP with class-balanced batches and per-class correlation matching."""
    print("=" * 60, flush=True)
    print("AC-WGAN-GP Training (Vectorized Per-Class Correlation)", flush=True)
    print("=" * 60, flush=True)

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    X_train_raw, y_train, _, _ = load_dataset_splits(
        samples_per_class=samples_per_class,
        test_fraction=0.2,
        random_state=random_state,
    )
    global_mean, global_std = load_global_stats(STATS_PATH)
    X_np = normalize_features(X_train_raw, global_mean, global_std)
    del X_train_raw
    gc.collect()

    per_class_tensors = []
    for c in range(NUM_CLASSES):
        Xc = torch.tensor(X_np[y_train == c], dtype=torch.float32, device=device)
        per_class_tensors.append(Xc)
        print(f"  {CLASS_MAP[c]:<12}: {len(Xc):,} training samples", flush=True)

    min_class_len = min(len(t) for t in per_class_tensors)
    steps_per_epoch = max(min_class_len // per_cls_bs, 1)

    print(
        f"\nDevice: {device} | Epochs: {epochs} | Steps/Epoch: {steps_per_epoch} | "
        f"Batch: {per_cls_bs * NUM_CLASSES} ({per_cls_bs}/class) | N_CRITIC: {n_critic}",
        flush=True,
    )

    G = Generator(FEATURE_DIM).to(device)
    C = Critic(FEATURE_DIM).to(device)
    G_ema = copy.deepcopy(G)
    G_ema.eval()

    opt_G = torch.optim.Adam(G.parameters(), lr=LR_G, betas=(0.0, 0.9))
    opt_C = torch.optim.Adam(C.parameters(), lr=LR_C, betas=(0.0, 0.9))
    cls_criterion = nn.CrossEntropyLoss()

    best_score = float("inf")
    best_state = copy.deepcopy(G_ema.state_dict())

    fixed_labels = torch.cat([
        torch.full((per_cls_bs,), c, dtype=torch.long, device=device)
        for c in range(NUM_CLASSES)
    ])
    bs = per_cls_bs * NUM_CLASSES

    for epoch in range(1, epochs + 1):
        shuffled = [t[torch.randperm(len(t), device=device)] for t in per_class_tensors]
        epoch_c_loss = 0.0
        epoch_g_loss = 0.0

        for step in range(steps_per_epoch):
            s = step * per_cls_bs
            e = s + per_cls_bs
            real = torch.cat([shuffled[c][s:e] for c in range(NUM_CLASSES)], dim=0)

            for _ in range(n_critic):
                z = torch.randn(bs, LATENT_DIM, device=device)
                fake = G(z, fixed_labels).detach()

                gp = gradient_penalty(C, real, fake, fixed_labels)
                score_real, cls_real = C(real, fixed_labels)
                score_fake, _ = C(fake, fixed_labels)

                w_loss = score_fake.mean() - score_real.mean() + LAMBDA_GP * gp
                cls_loss = cls_criterion(cls_real, fixed_labels)
                c_loss = w_loss + LAMBDA_CLS * cls_loss

                opt_C.zero_grad()
                c_loss.backward()
                opt_C.step()

            z = torch.randn(bs, LATENT_DIM, device=device)
            fake = G(z, fixed_labels)
            score_fake, cls_fake = C(fake, fixed_labels)

            corr_loss, moment_loss = per_class_alignment_loss(real, fake, per_cls_bs)
            g_loss = (
                -score_fake.mean()
                + LAMBDA_CLS * cls_criterion(cls_fake, fixed_labels)
                + LAMBDA_CORR * corr_loss
                + LAMBDA_MOMENT * moment_loss
            )

            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

            update_ema(G_ema, G)
            epoch_c_loss += c_loss.item()
            epoch_g_loss += g_loss.item()

        if epoch == 1 or epoch % 2 == 0 or epoch == epochs:
            avg_c = epoch_c_loss / steps_per_epoch
            avg_g = epoch_g_loss / steps_per_epoch
            corr_mae, mean_std_ratio, _ = evaluate_gan_checkpoint(G_ema, X_np, y_train)
            score = corr_mae + 0.15 * abs(1.0 - mean_std_ratio)
            marker = ""
            if score < best_score and 0.6 <= mean_std_ratio <= 1.5:
                best_score = score
                best_state = copy.deepcopy(G_ema.state_dict())
                torch.save(best_state, GAN_PATH)
                marker = " *saved*"

            print(
                f"Epoch {epoch:2d}/{epochs} | C: {avg_c:+.4f} | G: {avg_g:+.4f} | "
                f"CorrMAE: {corr_mae:.4f} | StdRatio: {mean_std_ratio:.3f}{marker}",
                flush=True,
            )

    torch.save(best_state, GAN_PATH)
    print(f"\nSaved best EMA AC-WGAN-GP Generator -> {GAN_PATH}", flush=True)

    G_best = Generator(FEATURE_DIM).to(device)
    G_best.load_state_dict(best_state)
    corr_mae, mean_std_ratio, per_cls_ratios = evaluate_gan_checkpoint(G_best, X_np, y_train, n_samples=1000)
    print(f"Final Generator CorrMAE: {corr_mae:.4f} | Mean StdRatio: {mean_std_ratio:.3f}", flush=True)
    for c, ratio in enumerate(per_cls_ratios):
        print(f"  {CLASS_MAP[c]:<12} std_ratio={ratio:.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AC-WGAN-GP generator.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--samples-per-class", type=int, default=15000)
    parser.add_argument("--per-class-batch", type=int, default=96)
    parser.add_argument("--n-critic", type=int, default=2)
    args = parser.parse_args()

    start = time.time()
    train_gan(
        epochs=args.epochs,
        samples_per_class=args.samples_per_class,
        per_cls_bs=args.per_class_batch,
        n_critic=args.n_critic,
    )
    print(f"Completed in {(time.time() - start) / 60:.1f} min", flush=True)
