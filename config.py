"""
config.py — Single source of truth for the AC-WGAN-GP + XGBoost IDS pipeline.

All model architectures, constants, paths, feature definitions, and shared
data/model utilities live here so every script and the web UI stay consistent.
"""

import io
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.model_selection import train_test_split


def configure_utf8_stdio():
    """Ensure Windows consoles handle UTF-8 output without UnicodeEncodeError."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "buffer") and getattr(stream, "encoding", "").lower() != "utf-8":
            setattr(sys, stream_name, io.TextIOWrapper(stream.buffer, encoding="utf-8", errors="replace"))


configure_utf8_stdio()

# ==========================
# DEVICE
# ==========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================
# CLASSES & FEATURES (SINGLE SOURCE OF TRUTH)
# ==========================
NUM_CLASSES = 6

CLASS_MAP = {
    0: "Benign",
    1: "Bot",
    2: "DoS",
    3: "GoldenEye",
    4: "BruteForce",
    5: "DDoS",
}

CLASS_DESCRIPTIONS = {
    0: "Normal legitimate network traffic",
    1: "Botnet C2 / automated malware beaconing flows",
    2: "Denial-of-Service (Hulk / SlowHTTPTest / Slowloris) floods",
    3: "GoldenEye HTTP flood targeting web servers",
    4: "FTP / SSH / Web credential brute-force attempts",
    5: "Distributed Denial-of-Service (LOIC / HOIC) volumetric floods",
}

FEATURE_COLUMNS = [
    "Flow Duration",
    "Tot Fwd Pkts",
    "Tot Bwd Pkts",
    "TotLen Fwd Pkts",
    "TotLen Bwd Pkts",
    "Fwd Pkt Len Mean",
    "Bwd Pkt Len Mean",
    "Pkt Len Mean",
    "Pkt Len Std",
    "Pkt Len Var",
    "Flow Byts/s",
    "Flow Pkts/s",
    "Fwd Pkts/s",
    "Bwd Pkts/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Bwd IAT Mean",
    "SYN Flag Cnt",
    "ACK Flag Cnt",
    "PSH Flag Cnt",
    "FIN Flag Cnt",
    "RST Flag Cnt",
    "Down/Up Ratio",
    "Pkt Size Avg",
    "Init Fwd Win Byts",
    "Init Bwd Win Byts",
    "Active Mean",
    "Idle Mean",
]

FEATURE_DIM = len(FEATURE_COLUMNS)

# ==========================
# PATHS
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "processed_final")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

DATASETS = [
    (0, os.path.join(DATA_DIR, "Benign.csv")),
    (1, os.path.join(DATA_DIR, "Bot.csv")),
    (2, os.path.join(DATA_DIR, "DoS.csv")),
    (3, os.path.join(DATA_DIR, "GoldenEye.csv")),
    (4, os.path.join(DATA_DIR, "BruteForce.csv")),
    (5, os.path.join(DATA_DIR, "DDoS.csv")),
]

GAN_PATH = os.path.join(MODEL_DIR, "wgan_generator.pth")
XGB_PATH = os.path.join(MODEL_DIR, "xgb_ids.json")
XGB_AUG_PATH = os.path.join(MODEL_DIR, "xgb_ids_augmented.json")
STATS_PATH = os.path.join(MODEL_DIR, "global_stats.npz")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ==========================
# HYPERPARAMETERS
# ==========================
LATENT_DIM = 128
LABEL_DIM = 64
BATCH_SIZE = 288        # Divisible by NUM_CLASSES (48 samples per class)
LR_G = 2e-4
LR_C = 1e-4
N_CRITIC = 3
LAMBDA_GP = 10.0
LAMBDA_CLS = 1.5
LAMBDA_CORR = 10.0
CLIP_SIGMA = 5.0


# ==========================
# GENERATOR (LayerNorm + strong label conditioning)
# ==========================
class Generator(nn.Module):
    def __init__(self, input_dim=FEATURE_DIM):
        super().__init__()
        self.label_emb = nn.Embedding(NUM_CLASSES, LABEL_DIM)
        self.model = nn.Sequential(
            nn.Linear(LATENT_DIM + LABEL_DIM, 512),
            nn.LayerNorm(512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, 1024),
            nn.LayerNorm(1024),
            nn.LeakyReLU(0.2),

            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, input_dim),
        )

    def forward(self, z, labels):
        return self.model(torch.cat([z, self.label_emb(labels)], dim=1))


# ==========================
# CRITIC (AC-WGAN-GP: dual output)
# ==========================
class Critic(nn.Module):
    def __init__(self, input_dim=FEATURE_DIM):
        super().__init__()
        self.label_emb = nn.Embedding(NUM_CLASSES, LABEL_DIM)
        self.shared = nn.Sequential(
            nn.Linear(input_dim + LABEL_DIM, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
        )
        self.score_head = nn.Linear(256, 1)
        self.class_head = nn.Linear(256, NUM_CLASSES)

    def forward(self, x, labels):
        h = self.shared(torch.cat([x, self.label_emb(labels)], dim=1))
        return self.score_head(h), self.class_head(h)

    def score_only(self, x, labels):
        """Used by gradient penalty (only needs Wasserstein score)."""
        h = self.shared(torch.cat([x, self.label_emb(labels)], dim=1))
        return self.score_head(h)


# ==========================
# SHARED UTILITIES
# ==========================
def datasets_available():
    """Return True if all processed dataset CSVs exist locally."""
    return all(os.path.exists(path) for _, path in DATASETS)


def load_global_stats(path=None):
    """Load normalization stats. Returns (mean, std) as float32 numpy arrays."""
    stats = np.load(path or STATS_PATH)
    return stats["mean"].astype(np.float32), stats["std"].astype(np.float32)


def normalize_features(X, mean, std, clip_sigma=CLIP_SIGMA):
    """Clip outliers to +/- clip_sigma standard deviations and Z-score normalize."""
    X_arr = np.asarray(X, dtype=np.float32)
    X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
    if clip_sigma is not None:
        X_arr = np.clip(X_arr, mean - clip_sigma * std, mean + clip_sigma * std)
    return ((X_arr - mean) / std).astype(np.float32)


def denormalize_features(X_norm, mean, std):
    """Map Z-score normalized features back to raw traffic feature scale."""
    return (np.asarray(X_norm, dtype=np.float32) * std + mean).astype(np.float32)


def make_dmatrix(X, label=None, weight=None):
    """Create an XGBoost DMatrix with canonical FEATURE_COLUMNS attached."""
    if isinstance(X, pd.DataFrame):
        X_df = X[FEATURE_COLUMNS].astype(np.float32)
    else:
        X_df = pd.DataFrame(np.asarray(X, dtype=np.float32), columns=FEATURE_COLUMNS)
    return xgb.DMatrix(X_df, label=label, weight=weight, feature_names=FEATURE_COLUMNS)


def load_generator(input_dim=FEATURE_DIM, path=None, map_device="cpu"):
    """Load a trained AC-WGAN-GP generator from disk."""
    target_path = path or GAN_PATH
    G = Generator(input_dim).to(map_device)
    G.load_state_dict(torch.load(target_path, map_location=map_device, weights_only=True))
    G.eval()
    return G


def load_xgb_model(path=None):
    """Load a trained XGBoost Booster from disk."""
    target_path = path or XGB_AUG_PATH
    booster = xgb.Booster()
    booster.load_model(target_path)
    return booster


def load_dataset_splits(samples_per_class=None, test_fraction=0.2, random_state=42):
    """
    Load balanced raw feature splits from processed_final CSVs using explicit
    dataset label IDs (never filename substring matching).

    Returns:
        X_train_raw, y_train, X_test_raw, y_test
    """
    if not datasets_available():
        missing = [p for _, p in DATASETS if not os.path.exists(p)]
        raise FileNotFoundError(f"Dataset CSVs missing: {missing}")

    X_train_parts, y_train_parts = [], []
    X_test_parts, y_test_parts = [], []

    for label_id, path in DATASETS:
        df = pd.read_csv(path, usecols=FEATURE_COLUMNS, low_memory=False, on_bad_lines="skip")
        df = df.dropna()
        if samples_per_class is not None and len(df) > samples_per_class:
            df = df.sample(samples_per_class, random_state=random_state)

        X_cls = df[FEATURE_COLUMNS].values.astype(np.float32)
        y_cls = np.full(len(X_cls), label_id, dtype=np.int64)

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_cls, y_cls, test_size=test_fraction, random_state=random_state
        )
        X_train_parts.append(X_tr)
        y_train_parts.append(y_tr)
        X_test_parts.append(X_te)
        y_test_parts.append(y_te)

    X_train = np.vstack(X_train_parts)
    y_train = np.concatenate(y_train_parts)
    X_test = np.vstack(X_test_parts)
    y_test = np.concatenate(y_test_parts)

    rng = np.random.default_rng(random_state)
    tr_perm = rng.permutation(len(y_train))
    te_perm = rng.permutation(len(y_test))

    return X_train[tr_perm], y_train[tr_perm], X_test[te_perm], y_test[te_perm]


if __name__ == "__main__":
    print(f"Device: {device}")
    print(f"Classes ({NUM_CLASSES}): {list(CLASS_MAP.values())}")
    print(f"Features: {FEATURE_DIM}")
    print(f"Datasets available: {datasets_available()}")
    G = Generator(FEATURE_DIM)
    C = Critic(FEATURE_DIM)
    z = torch.randn(4, LATENT_DIM)
    labels = torch.tensor([0, 1, 2, 3])
    fake = G(z, labels)
    score, cls_logits = C(fake, labels)
    print(f"Generator output: {fake.shape}, Critic score: {score.shape}, Critic class logits: {cls_logits.shape}")
