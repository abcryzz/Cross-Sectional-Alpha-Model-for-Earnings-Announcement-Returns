# Cross-Sectional Alpha Model for Earnings Announcement Returns

A complete machine-learning pipeline for predicting stock returns around earnings announcements, built for the Kaggle **Earnings Return Prediction Challenge (2025 Q4)**. The model ranks ~5,000 stocks cross-sectionally on each earnings date using 172 anonymized features, and is evaluated by Pearson correlation between predicted and realized returns.

Everything lives in a single notebook: [`cross-sectional-alpha-model-for-earnings-ann.ipynb`](cross-sectional-alpha-model-for-earnings-ann.ipynb) — EDA, data cleaning, feature engineering, time-aware cross-validation, a multi-model GBDT ensemble, and final inference.

---

## Problem Setup

| Item | Detail |
| :--- | :--- |
| **Task** | Predict the earnings-day return (`target`) for each stock-date pair |
| **Train data** | 146,804 rows · 5,276 stocks (`si`) · 3,347 dates (`di`) spanning ~14 years |
| **Features** | `f_1` … `f_172` (anonymized), plus `sector`, `industry`, and liquidity flags `top500` / `top1000` / `top2000` |
| **Metric** | Pearson correlation (cross-sectional alpha quality) |
| **Key difficulty** | Fat-tailed target (kurtosis ≈ 10), heavy structured missingness, train→test universe drift, 35% of test stocks never seen in training |

---

## What the EDA Found (and Why It Drove the Design)

The notebook treats EDA as a contract with the modeling stage — every cleaning/modeling decision traces back to a measured property of the data:

| Finding | Design decision |
| :--- | :--- |
| Target std = 7.18%, kurtosis = 10.25, range −73% to +168% | **Huber loss** (and a quantile-median variant) instead of MSE, which tail events would hijack |
| Feature kurtosis up to ~87,000 (e.g. `f_2`) | **Cross-sectional rank features** (`*_csr`) per date — raw z-scores are unusable on tails this heavy |
| 149/172 features have >1% missingness; 18 features >50% missing, almost certainly not-missing-at-random | **`*_isna` missing-indicator columns** kept as features + per-date median imputation |
| No single strong feature: max univariate \|IC\| ≈ 0.03, but 111 features with \|IR\| > 0.05 | **GBDT ensemble** (many weak non-linear signals) rather than linear models or pure NNs |
| Liquidity buckets behave differently — top500 names: lower vol, negative skew; microcaps: higher vol, positive skew | Liquidity flags kept as features / interaction conditioners |
| 1,713 test stocks (35%) unseen in train | **Rank-based features only** — no stock-id embeddings, which would fail on unseen names |
| 14 years of dates, vendor definition change mid-panel, regime shifts | **Time-based CV with embargo** — never random k-fold |

---

## Pipeline

### 1. Data audit & cleaning
- Schema, target, and feature-profile reports (missingness, kurtosis, constant features)
- Per-date Spearman **information coefficient (IC)** for every feature, summarized as IC mean / std / IR / hit-rate
- Redundancy detection via union-find clustering on \|corr\| ≥ 0.97 (only one redundant pair found: `f_58` / `f_75`)
- Drops constant features, adds `*_isna` indicators, per-date median imputation

### 2. Feature engineering
- **`*_csr`** — cross-sectional percentile rank per date, centered to [−0.5, 0.5]
- **`*_csz`** — cross-sectional z-score per date, clipped at ±5σ
- **`*_csr_sec`** — sector-neutral ranks for the top-30 baseline features
- **`target_neut`** — industry-date demeaned target, used to train a neutralized model variant
- Final cleaned train table: **146,804 × 674** columns, saved as `train_clean.parquet` (test preprocessed identically, pinned to train-time decisions)

### 3. Validation
- **Expanding-window time folds** keyed on `di`: 4 folds, 365-day validation windows, **252-day embargo** between train and validation to kill leakage
- Custom Pearson eval callback for early stopping

### 4. Models (final v9.5 ensemble)
Five diverse GBDT learners, each trained with **5-seed averaging** (seeds 42, 137, 2024, 31337, 7):

| Tag | Model | Target / objective |
| :--- | :--- | :--- |
| `tb` | LightGBM (Optuna-tuned) | Huber on raw `target` |
| `tn` | LightGBM (same params) | Huber on industry-neutral `target_neut` |
| `tq` | LightGBM | Quantile (median) objective |
| `cb` | CatBoost | Raw target |
| `xgb` | XGBoost (CUDA, CPU fallback) | Raw target |

### 5. Blending & inference
- Out-of-fold predictions blended with **non-negative least squares (NNLS) on standardized predictions**, normalized to sum to 1
- Full-data retraining with fixed iteration counts = mean CV best-iteration × 1.15
- Blend weights refit on the saved OOF and applied to standardized test predictions
- Sanity asserts on the submission (no NaN/Inf, ≥10% non-zero predictions)

---

## Results & Ablations

Decisions were validated on the public leaderboard, not just CV:

| Variant | Public LB (Pearson) |
| :--- | :--- |
| v8 baseline ensemble | 0.0588 |
| v9 (+ time-decay sample weights) | 0.0584 |
| Ablation A — time-decay alone | 0.0559 ❌ rejected |
| **Ablation B — 5-seed averaging** | **0.0637** ✅ biggest single win |
| Ablation C — adding XGBoost | 0.0590 |

Two practical lessons surfaced repeatedly: **seed averaging was worth more than any clever weighting scheme**, and OOF scores were systematically pessimistic relative to the leaderboard (the train→test gap is 1 day vs. the CV's 252-day embargo), so LB ≈ OOF + 0.005–0.010.

---

## Artifacts Produced

Running the notebook end-to-end writes the following to the output directory:

```
feature_profile.csv        # per-feature missingness / moments / flags
univariate_ic.csv          # per-feature IC mean, std, IR, hit-rate
redundant_clusters.json    # near-duplicate feature groups
feature_lists.json         # raw / rank / zscore / isna feature registries
metadata.json              # schema + target distribution reports
train_clean.parquet        # cleaned, feature-engineered training table
test_clean.parquet         # identically processed test table
final_oof.parquet          # out-of-fold predictions per model
test_predictions.parquet   # per-model test predictions
summary.json               # OOF scores, blend weights, fold metrics, config
submission.csv             # final blended predictions
```

---

## How to Run

The notebook was developed on Kaggle and expects the competition data at:

```
/kaggle/input/competitions/earnings-return-prediction-challenge-2025-q-4/train.csv
```

To run elsewhere, edit the paths in the `Config` class and the `run(...)` calls. The stages are sequential:

1. **Clean** — `run(train_csv, outdir)` in the loading section → writes `train_clean.parquet` + EDA artifacts
2. **Preprocess test** — `preprocess_test(test_csv, train_clean_parquet, output_path)`
3. **Train + infer** — the final main block: CV loop → OOF blend → full-data retrain → `submission.csv`

A GPU is optional: XGBoost auto-detects CUDA and falls back to CPU; CatBoost/XGBoost are skipped gracefully if not installed.

### Requirements

```
python >= 3.9
numpy, pandas, scipy, pyarrow
lightgbm
xgboost        # optional, GPU-accelerated if CUDA available
catboost       # optional
matplotlib, seaborn   # EDA figures only
```

---

## Repo Structure

```
.
├── cross-sectional-alpha-model-for-earnings-ann.ipynb   # full pipeline
└── README.md
```

---

## Notes & Possible Extensions

- Per-segment specialists (top500 vs. microcap) with OOF gating — the skew asymmetry across liquidity buckets suggests one global alpha is suboptimal
- A neural-network ensemble layer on top of the GBDT blend was prototyped late in the competition and is a natural next step (+0.002 to +0.005 expected lift)
- Time-decay sample weighting was tested and **rejected** by ablation — documented here so it isn't re-tried blindly

## License

MIT — see [LICENSE](LICENSE) (add one if publishing).
