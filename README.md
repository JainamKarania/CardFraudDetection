## Results

| Model | Precision | Recall | F1 | PR-AUC | Best F1 (own threshold) |
|---|---|---|---|---|---|
| RF (class_weight only) | 0.9186 | 0.8061 | 0.8587 | 0.8619 | **0.8649** @ threshold 0.445 |
| RF + SMOTE | 0.8125 | 0.7959 | 0.8041 | **0.8699** | 0.8603 @ threshold 0.755 |
| Isolation Forest (unsupervised) | 0.3048 | 0.3265 | 0.3153 | N/A | — |

**Key finding:** plain `class_weight="balanced"` beats SMOTE even when each model is
evaluated at its own optimal threshold (F1 0.8649 vs 0.8603), settling that SMOTE's
slightly higher PR-AUC did not translate into a real practical advantage here.

**Why SMOTE's optimal threshold shifted to 0.755 (vs. baseline's 0.445):** training on
an artificially rebalanced 50/50 dataset distorts what the model's predicted probabilities
represent — the model learned fraud as "half of what it sees" during training, not the
true ~0.17% base rate, so its raw probability outputs are no longer calibrated to
real-world likelihoods. This is a known, important caveat of oversampling techniques:
any downstream use of predicted probabilities (not just the final label) needs
re-calibration or deliberate threshold tuning — 0.5 stops being a meaningful default.