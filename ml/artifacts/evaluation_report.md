# SlotWise Model Evaluation & Audit Report

**Evaluation Timestamp (UTC):** 2026-12-26T18:25:39.280027+00:00  
**Evaluated Split:** Held-out Test Set (`split == 'test'`)  
**Split Time Period:** 2025-09-16 to 2025-12-31  
**Sample Size:** 6,801 candidate slot offers (2,267 unique orders, 3 candidates per order)  
**Selected Slots:** 2,267 (Positive rate = 0.3333)  

---

## 1. Executive Summary: Row-Level vs. Choice-Set Metrics

Because each order presents 3 mutually exclusive delivery slots and exactly one is chosen, evaluating performance solely as independent binary rows can be misleading. We evaluate both standard classification metrics and order-level choice ranking quality.

| Metric Type | Metric | Test Model Value | Baseline Value | Interpretation |
| :--- | :--- | :--- | :--- | :--- |
| **Choice Ranking** | **Top-1 Choice Accuracy** | **0.4239** | 0.3333 (Random) | Best candidate chosen in **42.4%** of orders |
| **Choice Ranking** | **Top-2 Choice Accuracy** | **0.7362** | 0.6667 (Random) | Actual chosen slot is in top-2 in **73.6%** of orders |
| **Choice Ranking** | **Mean Reciprocal Rank (MRR)** | **0.6680** | 0.6111 (Random) | Average of 1 / rank of the chosen slot |
| **Choice Calibration** | **Choice-Set Log Loss** | **1.0727** | 1.0986 (Random) | Lower is better; the best possible is 1.0734 |
| **Row Classification** | **PR-AUC (Primary)** | **0.4162** | 0.3333 (Random) | Lift of +0.0829 over prior |
| **Row Classification** | **ROC-AUC** | **0.5935** | 0.5000 (Random) | Chance a chosen slot scores above an unchosen one |
| **Row Calibration** | **Brier Score** | **0.2166** | 0.2222 (Random) | Lower is better |

---

## 2. Baseline Comparison Table

| Approach / Policy | Top-1 Accuracy | Top-2 Accuracy | MRR | Choice Log Loss | Row PR-AUC | Row Brier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Uniform Random Choice** | 0.3333 | 0.6667 | 0.6111 | 1.0986 | 0.3333 | 0.2222 |
| **Always Lowest Price Rule** | 0.3970 | 0.7195 | 0.6517 | N/A | N/A | N/A |
| **Always Highest Price Rule** | 0.2805 | 0.6030 | 0.5741 | N/A | N/A | N/A |
| **Conditional Logit (selected)** | 0.4239 | 0.7362 | 0.6680 | 1.0727 | 0.4162 | 0.2166 |
| **Logistic Regression** | 0.4204 | 0.7358 | 0.6662 | 1.0725 | 0.4170 | 0.2165 |
| **Tuned XGBoost** | 0.4120 | 0.7353 | 0.6619 | 1.0732 | 0.4161 | 0.2166 |
| **Best possible on this data** | 0.4164 | 0.7353 | 0.6641 | 1.0734 | 0.4140 | 0.2167 |

With 2,267 test orders, the 95% margin on Top-1 is about ±2.0 percentage points, so small gaps between models are not meaningful.

---

## 3. Lead-Time Check

`lead_time_hours` equals 24 + `slot_start_hour` in every row, because simulated orders are placed at midnight for next-day delivery. It is known at checkout, so it is not leakage, but it adds nothing beyond the start hour.

---

## 4. Subgroup and Temporal Stability Audits

To verify that model performance is consistent and does not decay over time or across operational subgroups, we audited test performance across key segments:

### Temporal Period

| Subgroup | Orders | Offers | Positive Rate | PR-AUC | Brier Score | Top-1 Accuracy | MRR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Early Test (2025-09-16 to 2025-11-07) | 1,123 | 3,369 | 0.3333 | 0.4080 | 0.2174 | 0.4141 | 0.6613 |
| Late Test (2025-11-07 to 2025-12-31) | 1,144 | 3,432 | 0.3333 | 0.4253 | 0.2157 | 0.4336 | 0.6745 |

### Customer Region

| Subgroup | Orders | Offers | Positive Rate | PR-AUC | Brier Score | Top-1 Accuracy | MRR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Central | 482 | 1,446 | 0.3333 | 0.4283 | 0.2153 | 0.4357 | 0.6774 |
| East | 447 | 1,341 | 0.3333 | 0.4245 | 0.2160 | 0.4586 | 0.6861 |
| North | 458 | 1,374 | 0.3333 | 0.3993 | 0.2187 | 0.3930 | 0.6488 |
| South | 435 | 1,305 | 0.3333 | 0.4478 | 0.2128 | 0.4322 | 0.6785 |
| West | 445 | 1,335 | 0.3333 | 0.3947 | 0.2199 | 0.4000 | 0.6491 |

### Shipping Mode

| Subgroup | Orders | Offers | Positive Rate | PR-AUC | Brier Score | Top-1 Accuracy | MRR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Express | 669 | 2,007 | 0.3333 | 0.4074 | 0.2174 | 0.4081 | 0.6634 |
| Same Day | 222 | 666 | 0.3333 | 0.5077 | 0.2012 | 0.5225 | 0.7320 |
| Standard | 1,376 | 4,128 | 0.3333 | 0.4024 | 0.2186 | 0.4157 | 0.6599 |

### Peak vs Off-Peak

| Subgroup | Orders | Offers | Positive Rate | PR-AUC | Brier Score | Top-1 Accuracy | MRR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | 2,267 | 4,221 | 0.3395 | 0.4247 | 0.2184 | N/A | N/A |
| 1 | 2,267 | 2,580 | 0.3233 | 0.4034 | 0.2135 | N/A | N/A |

### Slot Price Tercile

| Subgroup | Orders | Offers | Positive Rate | PR-AUC | Brier Score | Top-1 Accuracy | MRR |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Low Price | 1,090 | 2,267 | 0.3529 | 0.4197 | 0.2258 | 0.5350 | 0.7423 |
| Mid Price | 1,296 | 2,267 | 0.3286 | 0.3824 | 0.2178 | 0.6134 | 0.7931 |
| High Price | 1,017 | 2,267 | 0.3185 | 0.4436 | 0.2061 | 0.5388 | 0.7417 |


---

## 5. Probability Calibration Analysis

Within-order choice probabilities $\hat{\pi}_{ij} = \frac{\hat{p}_{ij}}{\sum_k \hat{p}_{ik}}$ were verified to sum to exactly 1.0000 across all 2,267 test orders.

| Mean Predicted Probability | Observed Fraction of Positives |
| :--- | :--- |
| 0.2149 | 0.1938 |
| 0.2660 | 0.2809 |
| 0.2901 | 0.3029 |
| 0.3084 | 0.2868 |
| 0.3240 | 0.3235 |
| 0.3393 | 0.3176 |
| 0.3553 | 0.3765 |
| 0.3735 | 0.3588 |
| 0.3983 | 0.4088 |
| 0.4639 | 0.4838 |

---

## 6. Top Feature Importances (Linear SHAP: |coefficient x (value - average)|)

> *Disclaimer: Feature importances reflect statistical associations within the semi-synthetic dataset, not causal treatment effects.*

| Rank | Feature | Mean Absolute SHAP Value |
| :--- | :--- | :--- |
| 1 | `price_vs_order_mean` | 0.2258 |
| 2 | `is_peak_slot` | 0.1941 |
| 3 | `lead_time_hours` | 0.0146 |
| 4 | `slot_utilization_before_booking` | 0.0041 |

---

## 7. How to Read These Results

1. **Guessing scores 33.3%.** Each order has three slots and exactly one is chosen.
2. **The best possible score is known.** The simulator adds random taste to every choice, so even its own formula reaches only 41.6% Top-1 on these orders. A model can land slightly above or below that by luck.
3. **The simulator is a logit model.** That favours the conditional logit. On real customer data the ranking of models could differ.
4. **These are simulated choices.** They say nothing about real customers or revenue.
