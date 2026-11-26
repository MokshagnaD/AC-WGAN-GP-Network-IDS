# AC-WGAN-GP + XGBoost Network Intrusion Detection System

An end-to-end generative adversarial network and gradient-boosted intrusion detection pipeline (**AC-WGAN-GP + XGBoost**) for synthesizing realistic 6-class CIC-IDS-2018 network traffic flows and classifying both real and synthetic attacks, complete with an interactive **SOC Web UI/UX Dashboard** and continuous **loop simulation** modes.

## Supported Traffic Classes (29 Flow Features)

| ID | Class | Description |
|---|---|---|
| `0` | `Benign` | Normal legitimate network traffic |
| `1` | `Bot` | Botnet C2 / automated malware beaconing flows |
| `2` | `DoS` | Denial-of-Service floods (Hulk / Slowloris / SlowHTTPTest) |
| `3` | `GoldenEye` | GoldenEye HTTP flood traffic |
| `4` | `BruteForce` | FTP / SSH / Web credential brute-force attempts |
| `5` | `DDoS` | Distributed Denial-of-Service volumetric floods |

## Project Structure

```text
├── app.py                     # Standalone Web UI/UX server & JSON API (ThreadingHTTPServer)
├── config.py                  # Single source of truth: architectures, paths, feature schema, helpers
├── train_ids.py               # Baseline XGBoost training on strictly split real data
├── train_gan.py               # AC-WGAN-GP training with vectorized per-class correlation loss
├── train_ids_augmented.py     # Augmented XGBoost training (Real + AC-WGAN-GP) with closed-loop refinement
├── evaluate.py                # Comprehensive 3-stage evaluation (GAN quality, real test, E2E synthetic)
├── diagnose.py                # Per-class correlation & per-sample accuracy diagnostics
├── predict.py                 # CLI synthetic traffic generator & classifier (supports --loop mode)
├── generate_graphs.py         # Publication-ready PNG & PDF plots saved to results/
├── ui/                        # Modern dark SOC dashboard frontend (index.html, styles.css, app.js)
├── models/                    # Pre-trained weights (wgan_generator.pth, xgb_ids.json, xgb_ids_augmented.json, global_stats.npz)
├── results/                   # Evaluation reports, JSON metrics, confusion matrices, and charts
├── tests/                     # Automated unit & live HTTP API tests
├── requirements.txt
└── WGAN_IDS_Final_Report.md   # Technical architecture & engineering breakdown
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive Web UI/UX Dashboard

Works immediately with the pre-trained models in `models/` (no raw multi-GB CSV dataset required):

```bash
python app.py
```

Open `http://127.0.0.1:8000` to use:
- **Overview & Metrics**: Real vs. synthetic accuracy KPIs, per-class bar charts, and interactive confusion matrices.
- **Live Loop Simulator**: Continuously cycle through all 6 attack classes (or target a single class) in a real-time generation + detection loop with live sparkline trends and denormalized flow telemetry.
- **Flow Inspector**: Load synthetic or real 29-feature flows, edit raw feature values, and inspect XGBoost probabilities and top Z-score anomaly indicators.
- **GAN Quality & Graphs**: Inspect per-class `std_ratio`, `corr_mae`, uniqueness %, and generated PNG figures.

### 3. CLI Prediction & Continuous Loop Mode

```bash
# Run a single pass across all 6 classes
python predict.py

# Target specific classes (e.g., Bot and DDoS) with denormalized traffic preview
python predict.py --classes 1 5 --samples 500 --denorm

# Run 5 continuous simulation loop iterations (use --loop 0 for infinite Ctrl+C loop)
python predict.py --loop 5 --delay 0.5 --samples 250
```

### 4. Evaluation, Diagnostics & Graphs

```bash
python evaluate.py
python diagnose.py
python generate_graphs.py
python -m unittest discover -s tests -v
```

### 5. Retraining Pipeline (Requires Local CSVs in `processed_final/`)

> Note: Raw CIC-IDS-2018 processed CSVs (`processed_final/*.csv`, ~880 MB) exceed GitHub's 100 MB file limit and are excluded via `.gitignore`. Place the 6 class CSVs inside `processed_final/` if you wish to retrain from scratch.

```bash
python train_ids.py
python train_gan.py
python train_ids_augmented.py
```

## Observed Evaluation Summary

| Evaluation Stage | Baseline XGBoost (Real Only) | Proposed WGAN-IDS (Augmented) |
|---|---|---|
| **Held-Out Real Data Accuracy** (96,000 samples) | `97.12%` (Macro F1: `0.9711`) | `94.43%` (Macro F1: `0.9439`) |
| **End-to-End Synthetic Accuracy** (GAN &rarr; XGBoost, per-sample) | `42.58%` (Batch match: `3/6`) | **`99.88%`** (Batch match: **`6/6`**) |
| **GAN Diversity (`std_ratio`)** | `0.942 – 1.033` across all 6 classes | `97.9% – 100.0%` unique samples |
