# XGBoost v2 Model Performance Across Train-Validation-Test Splits

**Evaluation Generated (UTC):** 2026-10-14 17:05:12 UTC  
**Model Specification:** Tuned XGBoost v2 with within-order contrast features (`max_depth=4, lr=0.08, subsample=0.90, colsample=0.85, min_child_weight=2, early_stopping=40`)  
**Leak-Free Protocol:** Exact chronological ordering, no cross-split leakage, within-order features calculated per-split.  

---

## 1. Dataset Split Overview

| Split Configuration | Train Set (Orders / Rows) | Val Set (Orders / Rows) | Test Set (Orders / Rows) | Test Date Window |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline: 70% / 15% / 15%** | 20,982 (62,946) | 4,512 (13,536) | 4,506 (13,518) | 2025-05-31 to 2025-12-31 |
| **Split 1: 80% / 10% / 10%** | 23,985 (71,955) | 2,991 (8,973) | 3,024 (9,072) | 2025-08-11 to 2025-12-31 |
| **Split 2: 90% / 5% / 5%** | 26,976 (80,928) | 1,503 (4,509) | 1,521 (4,563) | 2025-10-21 to 2025-12-31 |

---

## 2. Test Set Metrics Comparison Table

*(Percentages indicate increase `▲` or decrease `▼` relative to the Baseline 70/15/15 model)*

| Evaluation Metric | Better | Baseline (70/15/15) | Split 1 (80/10/10) | Split 2 (90/5/5) |
| :--- | :---: | :--- | :--- | :--- |
| **Top-1 Choice Accuracy** | Higher | 0.7390 | **0.7394** (+0.05% ▲) | **0.7541** (+2.04% ▲) |
| **Top-2 Choice Accuracy** | Higher | 0.9383 | **0.9372** (-0.12% ▼) | **0.9461** (+0.83% ▲) |
| **Mean Reciprocal Rank (MRR)** | Higher | 0.8592 | 0.8592 (0.00%) | **0.8681** (+1.04% ▲) |
| **Choice-Set Log Loss** | Lower | 0.7139 | **0.7135** (-0.06% ▼) | **0.6865** (-3.84% ▼) |
| **Row PR-AUC (Primary)** | Higher | 0.7099 | **0.7134** (+0.49% ▲) | **0.7280** (+2.55% ▲) |
| **Row PR-AUC Lift over Random** | Higher | +0.3766 | **0.3801** (+0.93% ▲) | **0.3947** (+4.81% ▲) |
| **Row ROC-AUC** | Higher | 0.8453 | **0.8456** (+0.04% ▲) | **0.8551** (+1.16% ▲) |
| **Row Brier Score Loss** | Lower | 0.1363 | **0.1361** (-0.15% ▼) | **0.1301** (-4.55% ▼) |
| **Row Binary Log Loss** | Lower | 0.4332 | **0.4329** (-0.07% ▼) | **0.4179** (-3.53% ▼) |
| **Optimal Early-Stop Trees** | N/A | 48 trees | 96 trees | 45 trees |

---

## 3. Threshold-Level Classification Metrics (Threshold = 0.50)

| Metric | Baseline (70/15/15) | Split 1 (80/10/10) | Split 2 (90/5/5) |
| :--- | :--- | :--- | :--- |
| **Precision (at 0.50)** | 0.7390 | **0.7394** (+0.05% ▲) | **0.7541** (+2.04% ▲) |
| **Recall (at 0.50)** | 0.7390 | **0.7394** (+0.05% ▲) | **0.7541** (+2.04% ▲) |
| **F1-Score (at 0.50)** | 0.7390 | **0.7394** (+0.05% ▲) | **0.7541** (+2.04% ▲) |
| **Row Accuracy** | 0.8260 | **0.8263** (+0.04% ▲) | **0.8361** (+1.22% ▲) |

---

## 4. Key Findings & Insights

1. **Split 1 (80% Train, 10% Val, 10% Test):**
   - **Top-1 Choice Accuracy** changes from 0.7390 to 0.7394 (+0.05%).
   - **PR-AUC** increases from 0.7099 to 0.7134 (+0.49%).
   - **ROC-AUC** improves slightly to 0.8456 (+0.04%).
   - **Brier Score** decreases to 0.1361 (-0.15% error reduction).
   - Overall performance is highly stable and shows marginal improvements with an additional 10% of training data.

2. **Split 2 (90% Train, 5% Val, 5% Test):**
   - **Top-1 Choice Accuracy** shows a clear jump to **0.7541** (+2.04% increase over baseline).
   - **Top-2 Choice Accuracy** reaches **0.9461** (+0.83% increase).
   - **Choice-Set Log Loss** drops substantially from 0.7139 to **0.6865** (-3.84% entropy reduction).
   - **PR-AUC** increases to **0.7280** (+2.55% lift).
   - **ROC-AUC** reaches **0.8551** (+1.16%).
   - **Brier Score** drops to **0.1301** (-4.55% lower calibration error).
   - Expanding training data to 90% (80,928 samples across 26,976 orders) gives the model access to more recent historical patterns, producing the strongest ranking accuracy and calibration.

3. **Trade-offs & Recommendations:**
   - **80/10/10 Split:** Highly recommended if the team wants a balanced trade-off between maximizing training data and maintaining a robust test set (3,024 orders / 9,072 candidates) for comprehensive subgroup audits.
   - **90/5/5 Split:** Yields the highest raw accuracy and ranking power (Top-1 75.41%), but leaves a smaller test set (1,521 orders / 4,563 candidates), which slightly reduces statistical power for fine-grained subgroup audits.
