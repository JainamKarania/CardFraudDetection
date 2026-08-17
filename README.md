# Credit Card Fraud Detection

**Type:** Imbalanced Binary Classification
**Status:** ✅ Done

## Problem
Detect fraudulent credit card transactions in a highly imbalanced dataset (~0.17% fraud rate).

## Dataset
Kaggle Credit Card Fraud Detection — https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
(`creditcard.csv` — not included in this repo; download separately)

284,807 transactions, 492 fraud cases (0.172%). Features `V1`-`V28` are already PCA-transformed (anonymized). `Time` and `Amount` are raw.

## Models Tried
Random Forest (class-weighted baseline), Random Forest + SMOTE, Isolation Forest (unsupervised anomaly detection)

## Approach
1. Confirmed the extreme class imbalance up front (~1 fraud per 580 transactions) — at this level, accuracy is close to useless as a metric (predicting "not fraud" always would score ~99.8% accuracy).
2. Scaled `Amount` and `Time` (the only two non-PCA-transformed features).
3. Stratified train/test split — critical at this imbalance level, since a non-stratified split risks a test set with very few (or zero) fraud examples.
4. **Baseline:** Random Forest with `class_weight="balanced"`, no resampling.
5. **SMOTE:** applied only to the training set, *after* the split — generates synthetic minority-class (fraud) samples by interpolating between real fraud points and their nearest fraud neighbors.
6. **Isolation Forest:** unsupervised anomaly detection, trained without using fraud labels at all — included as a comparison point for when labeled fraud examples aren't available.
7. Evaluated all models with Precision, Recall, F1, and **PR-AUC** (Precision-Recall AUC) rather than ROC-AUC as the primary metric, since ROC-AUC can look deceptively strong under this level of imbalance (the false-positive-rate denominator is enormous).
8. Found each model's *own* optimal classification threshold (rather than assuming the default 0.5) by maximizing F1 across the full precision-recall curve.

## Key Concepts I Can Explain
Why accuracy fails completely under extreme imbalance, SMOTE (synthetic oversampling via interpolation) vs `class_weight` (loss reweighting), why SMOTE must be applied after the train/test split, PR-AUC vs ROC-AUC and when each is trustworthy, probability calibration and why oversampling distorts it, Isolation Forest and unsupervised anomaly detection, threshold tuning vs the default 0.5 cutoff

## Results

| Model | Precision | Recall | F1 | PR-AUC | Best F1 (own threshold) |
|---|---|---|---|---|---|
| **RF (class_weight only)** | **0.9186** | 0.8061 | **0.8587** | 0.8619 | **0.8649** @ threshold 0.445 |
| RF + SMOTE | 0.8125 | 0.7959 | 0.8041 | **0.8699** | 0.8603 @ threshold 0.755 |
| Isolation Forest (unsupervised) | 0.3048 | 0.3265 | 0.3153 | N/A | — |

**Key finding:** plain `class_weight="balanced"` beats SMOTE at the default 0.5 threshold on every metric, and *still* beats it even when each model is evaluated at its own individually optimal threshold (F1 0.8649 vs 0.8603) — settling that SMOTE's slightly higher PR-AUC (0.8699 vs 0.8619) did not translate into a real practical advantage here. Isolation Forest, trained with no fraud labels at all, trails both supervised approaches by a wide margin (~31% vs ~80-92% precision/recall) — a clean illustration of the labeled-vs-unlabeled tradeoff in anomaly detection.

## Debugging Findings

1. **SMOTE was applied strictly after the train/test split**, never before — applying it before splitting would let synthetic points derived from what becomes test data leak into training, and vice versa. Same underlying leakage principle as fitting a scaler before splitting, just in a new form.
2. **SMOTE's optimal threshold shifted dramatically (0.445 → 0.755) compared to the class-weighted baseline.** Training on an artificially rebalanced 50/50 dataset distorts what the model's predicted probabilities represent — the model learns fraud as "half of what it sees" during training, not the true ~0.17% real-world base rate, so its raw probability outputs are no longer calibrated correctly. This is a known, important caveat of oversampling techniques: any downstream use of predicted probabilities (not just the final classification label) needs re-calibration or deliberate threshold tuning — 0.5 stops being a meaningful default.
3. **Verified rather than assumed** that SMOTE's higher PR-AUC would translate into a real win: explicitly computed each model's own best-possible F1 threshold before concluding the class-weighted baseline was genuinely better, not just better at one arbitrary cutoff.
4. **Isolation Forest's `contamination` parameter was set to the real training fraud rate** (`y_train.mean()`) rather than an arbitrary guess, giving it the fairest possible chance despite having no access to labels during training.