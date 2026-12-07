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
