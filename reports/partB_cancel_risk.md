# Part B Stage 2 - Cancellation-risk classifier

Script: `scripts/partB_cancel.py` (run from the project root: `python scripts/partB_cancel.py`).
Feature code: `src/features.py` (same preprocessing design as Stage 1).

Protocol: every choice (approach, threshold) is made with cross-validation or out-of-fold
predictions on the training set only. The test set only reports figures after every choice is made.

## 1. Framing and imbalance diagnostics

Positive class: `cancelled = 1` (the order was cancelled).

Business costs: a cancellation that is not flagged (false negative) costs INR 120 (wasted rider
dispatch); a flag on an order that would have completed (false positive) costs INR 15
(proactive confirmation call).

| Split | Orders | Cancelled (1) | Completed (0) | Positive rate |
| --- | ---: | ---: | ---: | ---: |
| Train | 9,568 | 626 | 8,942 | 0.0654 |
| Test | 2,392 | 157 | 2,235 | 0.0656 |

| Reference classifier (test set) | Value |
| --- | --- |
| "Never cancelled" accuracy | 0.9344 (finds 0 of 157 cancellations) |
| No-skill PR-AUC (= positive rate) | 0.0656 |
| No-skill ROC-AUC | 0.5 |

The positive rate is almost the same in train and test because the Part A split was stratified on `cancelled`.

Accuracy is a poor headline metric here: a classifier that always says "not cancelled" is right for 93.4% of orders but catches no cancellations at all, which is the only thing operations needs from this model. ROC-AUC is also misleading, because it counts how well the model ranks the large group of completed orders, so a model can reach a good ROC-AUC while most of its flags are still wrong.

PR-AUC is preferred because it looks only at the cancellations: precision (of the orders we flag, how many really cancel) and recall (of the real cancellations, how many we catch). Its no-skill value equals the positive rate, 0.0656, so a useful model must clearly beat 0.066, a much stricter bar than 0.5 for ROC-AUC.

## 2. Leakage audit with evidence

Plain logistic regression (`max_iter=1000`) was trained once with two leaky columns added, and once
without them. Both test ROC-AUC values are reporting figures only; nothing is chosen from them.

| Feature set | Test ROC-AUC |
| --- | --- |
| Leakage-free features + `refund_issued` + `delivery_time_min` | 0.9978 |
| Leakage-free features only | 0.8068 |

Average of the two columns by class (training set):

| cancelled | refund_issued | delivery_time_min |
| --- | ---: | ---: |
| 0 | 0.011 | 53.299 |
| 1 | 1.000 | 62.742 |

The near-perfect 0.9978 is fake. Every cancelled order in the training data has a refund, so the model simply reads the answer from `refund_issued`, and `delivery_time_min` is only known after delivery. When the risk score is needed, neither value exists yet, so both columns are removed and every later task uses the leakage-free feature set. The honest starting point is a ROC-AUC of about 0.81.

### Leakage register (Stage 2)

| Column | Used? | Reason |
| --- | --- | --- |
| `cancelled` | No | The target itself |
| `refund_issued` | No | Recorded after a cancellation or a problem; a refund almost always follows a cancellation |
| `delivery_time_min` | No | Only known after delivery; for a cancelled order it describes the outcome |
| `prep_time_min` | No | Decision B, as Stage 1: actual kitchen time is only known after cooking; `avg_prep_min` is used instead |
| `rider_load` | Yes | Decision B, as Stage 1: the score is computed when a rider is assigned, before dispatch, so the load is known and a flagged order can still be confirmed |
| `order_id` | No | Identifier with no meaning |
| `customer_id` | No | Identifier; the model would memorise customers |
| `restaurant_id` | No (raw) | Replaced by `restaurant_freq` |
| `order_ts` | No (raw) | Replaced by `hour_sin`, `hour_cos` and `is_peak` |
