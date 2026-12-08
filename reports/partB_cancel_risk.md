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

## 3. Logistic regression

Leakage-free features, `drop='first'` one-hot encoding, `LogisticRegression(max_iter=1000)`.
All figures are on the test set at threshold 0.5 (reporting figures; nothing is chosen from them).

Five test orders (default model):

| order_id | P(cancel) | Predicted class | Actual |
| --- | ---: | ---: | ---: |
| 100376 | 0.0212 | 0 | 0 |
| 105045 | 0.2220 | 0 | 0 |
| 105272 | 0.0098 | 0 | 0 |
| 104708 | 0.0080 | 0 | 0 |
| 101619 | 0.5470 | 1 | 1 |

| Model | TN | FP | FN | TP | Precision | Recall | F1 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 2227 | 8 | 144 | 13 | 0.6190 | 0.0828 | 0.1461 | 0.3260 | 0.8068 |
| `class_weight='balanced'` | 1654 | 581 | 42 | 115 | 0.1652 | 0.7325 | 0.2696 | 0.3216 | 0.8091 |

Precision, recall and F1 were also computed by hand from the confusion-matrix cells
(precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R)); `assert` checks in the
script confirm they equal the scikit-learn values for both models.

Balanced class weights: completed orders 0.5350, cancelled orders 7.6422 (n_samples / (2 x class count)),
so a cancellation counts about 7.6 times as much during training.

The default model is too cautious: it flags only 21 orders and catches 13 of 157 cancellations (recall 8%). Its flags are usually right (precision 62%), but the 144 missed cancellations each cost a wasted rider dispatch. With balanced class weights, the model catches 115 of 157 (recall 73%) but flags 696 orders, so most confirmation calls are unnecessary (precision 17%). Because a missed cancellation costs eight times more than a call (INR 120 against INR 15), catching more is usually worth the extra calls; task 14 chooses the threshold by cost.

The PR-AUC is almost the same for both models (0.326 and 0.322): class weights mostly move the probabilities up, they do not make the model better at ranking risky orders. Both are about five times the no-skill value of 0.066, so the model has real signal.

## 4. Five approaches compared with cross-validation

Stratified 5-fold CV on the training set (`shuffle=True`, `random_state=42`); the same fold object is
used for all five approaches, so every approach sees identical folds. Precision, recall and F1 are at
threshold 0.5. XGBoost `scale_pos_weight` = negatives / positives in training = 8942 / 626 = 14.2843.

SMOTE is a step inside an imbalanced-learn pipeline (build_features, columns, SMOTE, logistic regression),
so `cross_validate` refits it on each training fold only; validation folds and the test set are never
oversampled.

| Approach | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC fold SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) Logistic, default | 0.5193 | 0.0559 | 0.1004 | **0.2595** | 0.7789 | 0.0330 |
| (b) Logistic, class weights | 0.1531 | 0.6854 | 0.2502 | 0.2514 | 0.7770 | 0.0320 |
| (c) Logistic + SMOTE | 0.1511 | 0.6806 | 0.2472 | 0.2509 | 0.7742 | 0.0319 |
| (d) Random forest, class weights | 0.2454 | 0.4154 | 0.3077 | 0.2572 | 0.7712 | 0.0337 |
| (e) XGBoost, `scale_pos_weight` | 0.1856 | 0.5416 | 0.2760 | 0.2384 | 0.7610 | 0.0250 |

Chosen approach (highest mean CV PR-AUC): (a) default logistic regression, 0.2595.

Near-tie: the runner-up, (d) random forest with class weights, scores 0.2572, only 0.0024 lower, while the fold-to-fold SD of the best approach is 0.0330. The difference is far smaller than the normal variation between folds, so the top approaches are statistically indistinguishable. The stated criterion is still applied and (a) is chosen; nothing is re-picked after seeing the results.

Class weights and SMOTE raise recall at threshold 0.5 (from 6% to about 68%) but do not improve PR-AUC: they mostly move the predicted probabilities up rather than ranking risky orders better. SMOTE gave the same result as simple class weights (0.2509 against 0.2514), so synthetic orders added nothing here. The operating point is set by the business-cost threshold in task 14 instead.

## 5. Interpretable tree and pruning

Gini decision trees on the leakage-free features with full one-hot encoding. PR-AUC on the training
set and on the test set (reporting figures).

| Tree | Depth | Leaves | Train PR-AUC | Test PR-AUC | Train-test gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unbounded | 21 | 744 | 1.0000 | 0.0817 | 0.9183 |
| Pruned (`max_depth=4`, `min_samples_leaf=25`) | 4 | 15 | 0.2136 | 0.2102 | 0.0034 |

Pruning: the depth is fixed at 4 so the rules stay readable; `min_samples_leaf` was chosen by
stratified 5-fold CV PR-AUC on the training set from {10, 25, 50, 100, 200}
(CV PR-AUC 0.1691, 0.1796, 0.1771, 0.1671, 0.1677), so 25 was chosen.

Root Gini by hand: 1 - (0.934574^2 + 0.065426^2) = 0.1222916096, equal to the library value
`tree_.impurity[0]` = 0.1222916096; an `assert` in the script checks the difference is below 1e-9.

The unbounded tree memorised the training data: a perfect training score of 1.0 but only 0.08 on the test set, barely above the no-skill 0.066. Pruning cut the train-test gap from 0.92 to 0.003, and the pruned tree also scores much better on the test set (0.21), so the simpler tree generalises better. It is still weaker than logistic regression (CV PR-AUC 0.18 against 0.26), but its rules can be read and explained.

Pruned tree rules (numeric thresholds converted back to original units; training orders per leaf):

```text
|--- distance_km <= 8.27
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 1073.44
|   |   |   |--- rider_load <= 2.50
|   |   |   |   |--- orders [3617 completed, 61 cancelled] -> 2% cancelled, class: 0
|   |   |   |--- rider_load > 2.50
|   |   |   |   |--- orders [1564 completed, 82 cancelled] -> 5% cancelled, class: 0
|   |   |--- order_value_inr > 1073.44
|   |   |   |--- rider_load <= 3.50
|   |   |   |   |--- orders [1423 completed, 92 cancelled] -> 6% cancelled, class: 0
|   |   |   |--- rider_load > 3.50
|   |   |   |   |--- orders [220 completed, 44 cancelled] -> 17% cancelled, class: 0
|   |--- payment_mode_cod > 0.50
|   |   |--- rider_load <= 4.50
|   |   |   |--- order_value_inr <= 1150.09
|   |   |   |   |--- orders [1181 completed, 102 cancelled] -> 8% cancelled, class: 0
|   |   |   |--- order_value_inr > 1150.09
|   |   |   |   |--- orders [232 completed, 64 cancelled] -> 22% cancelled, class: 0
|   |   |--- rider_load > 4.50
|   |   |   |--- order_value_inr <= 829.42
|   |   |   |   |--- orders [38 completed, 15 cancelled] -> 28% cancelled, class: 0
|   |   |   |--- order_value_inr > 829.42
|   |   |   |   |--- orders [17 completed, 22 cancelled] -> 56% cancelled, class: 1
|--- distance_km > 8.27
|   |--- rider_load <= 2.50
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= 1013.59
|   |   |   |   |--- orders [285 completed, 22 cancelled] -> 7% cancelled, class: 0
|   |   |   |--- order_value_inr > 1013.59
|   |   |   |   |--- orders [104 completed, 23 cancelled] -> 18% cancelled, class: 0
|   |   |--- payment_mode_cod > 0.50
|   |   |   |--- order_value_inr <= 585.94
|   |   |   |   |--- orders [41 completed, 6 cancelled] -> 13% cancelled, class: 0
|   |   |   |--- order_value_inr > 585.94
|   |   |   |   |--- orders [34 completed, 18 cancelled] -> 35% cancelled, class: 0
|   |--- rider_load > 2.50
|   |   |--- order_value_inr <= 290.46
|   |   |   |--- orders [34 completed, 2 cancelled] -> 6% cancelled, class: 0
|   |   |--- order_value_inr > 290.46
|   |   |   |--- cuisine_Pizza <= 0.50
|   |   |   |   |--- orders [133 completed, 54 cancelled] -> 29% cancelled, class: 0
|   |   |   |--- cuisine_Pizza > 0.50
|   |   |   |   |--- orders [19 completed, 19 cancelled] -> 50% cancelled, class: 0
```

Read as rules, cancellation risk rises with cash on delivery, a busy rider (high `rider_load`), a high order value and a long distance. The riskiest group is cash-on-delivery orders worth more than INR 830 with a rider load above 4.5: 56% of them were cancelled, against 6.5% overall. Most leaves are labelled class 0 because a leaf takes the majority class, and even a 35% risk group is mostly completed orders; this is why task 14 uses predicted probabilities with a business-cost threshold instead of these labels.

## 6. Threshold chosen by business cost

Model: (a) default logistic regression, the task 12 choice. Out-of-fold (OOF) probabilities for every
training order come from the task 12 folds (stratified 5-fold, `random_state=42`), so each order is
scored by a model that did not see it. Thresholds 0.05 to 0.95 in 0.01 steps (91 values).

Expected cost per 1,000 orders = (120 x false negatives + 15 x false positives) / orders x 1,000.

Training OOF sweep (every 0.05; FN and FP are counts over 9,568 training orders):

| Threshold | Cost per 1,000 (INR) | FN | FP |
| ---: | ---: | ---: | ---: |
| 0.05 | 6843.12 | 144 | 3213 |
| 0.10 | **5675.17** | 278 | 1396 |
| 0.15 | 5850.75 | 375 | 732 |
| 0.20 | 6197.22 | 441 | 425 |
| 0.25 | 6440.22 | 484 | 236 |
| 0.30 | 6706.73 | 517 | 142 |
| 0.40 | 7191.16 | 565 | 67 |
| 0.50 | 7468.65 | 591 | 36 |
| 0.60 | 7732.02 | 615 | 12 |
| 0.70 | 7807.27 | 622 | 4 |
| 0.80 | 7815.11 | 623 | 1 |
| 0.90 | 7851.17 | 626 | 0 |

Around the minimum: 0.08 costs 5929.14, 0.09 costs 5772.37, 0.10 costs 5675.17, 0.11 costs 5730.04
and 0.12 costs 5745.71. Chosen threshold: **0.10** (lowest training OOF cost), saved in
`models/cancel_threshold.json` with the model name, the costs and the `data_version` of `train.csv`.

Test set (the threshold is fixed before the test set is used):

| Threshold | TN | FP | FN | TP | Precision | Recall | Cost per 1,000 (INR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 (chosen) | 1899 | 336 | 67 | 90 | 0.2113 | 0.5732 | 5468.23 |
| 0.50 (default) | 2227 | 8 | 144 | 13 | 0.6190 | 0.0828 | 7274.25 |
| No model (never flag) | 2235 | 0 | 157 | 0 | - | 0.0000 | 7876.25 |

The best threshold is 0.10, far below 0.5. A missed cancellation costs eight times more than a confirmation call (INR 120 against INR 15), so it pays to flag an order once its risk is above roughly 15 / (120 + 15), about 11%, and the sweep found the exact minimum close to that. On the test set the chosen threshold costs INR 5,468 per 1,000 orders against INR 7,274 at 0.5, a saving of INR 1,806 per 1,000 orders; with no model at all the cost would be INR 7,876.

In practice, operations would call 426 of 2,392 orders (about 18%) and catch 90 of the 157 cancellations. About one call in five reaches an order that would really have been cancelled, which is still worth it at these costs.

## 7. Explanation with SHAP

Model explained: (d) random forest with class weights, the best tree-based candidate in task 12
(CV PR-AUC 0.2572 against 0.2384 for XGBoost). The overall winner, logistic regression, is not a tree
model, so SHAP's tree explainer is applied to the best tree model instead. For a random forest the raw
output is the predicted probability of class 1 (for XGBoost it would be the log-odds margin).

Base value (average raw output): 0.4997. It is close to 0.5 because the forest was trained with balanced
class weights, so its outputs are risk scores centred on 0.5 rather than true cancellation rates.

Global top five features by mean absolute SHAP value (500 random test orders, `random_state=42`):

| Rank | Feature | Mean \|SHAP\| |
| ---: | --- | ---: |
| 1 | `rider_load` | 0.0677 |
| 2 | `payment_mode_cod` | 0.0656 |
| 3 | `order_value_inr` | 0.0584 |
| 4 | `distance_km` | 0.0568 |
| 5 | `items` | 0.0289 |

Three test orders (an `assert` in the script confirms base value + sum of SHAP values = model output
within 1e-4 for each):

| Order | Actual | Model output | Base + SHAP sum | Top three contributions |
| --- | ---: | ---: | --- | --- |
| 106784 (highest risk) | cancelled | 0.9098 | 0.4997 + 0.4100 | `payment_mode_cod` = 1: +0.0959; `distance_km` = 10.77: +0.0906; `rider_load` = 4: +0.0699 |
| 102007 (median risk) | completed | 0.2104 | 0.4997 - 0.2894 | `payment_mode_cod` = 1: +0.0921; `order_value_inr` = 560: -0.0895; `items` = 3: -0.0512 |
| 104546 (lowest risk) | completed | 0.0174 | 0.4997 - 0.4823 | `rider_load` = 1: -0.0859; `distance_km` = 2.47: -0.0667; `order_value_inr` = 661: -0.0602 |

For an operations manager:

- Order 106784: this order is high risk because it is cash on delivery, the trip is long (10.8 km) and the assigned rider is already busy, so a confirmation call before dispatch is worth it.
- Order 102007: cash on delivery raises the risk, but the small order value (INR 560) and only three items bring it back down, so this order is only medium risk.
- Order 104546: the rider is free, the trip is short (2.5 km) and the order value is modest, so this order is very unlikely to be cancelled and needs no call.

The same four drivers (rider load, cash on delivery, order value and distance) also appear in the pruned decision tree in section 5, so two different methods agree on what makes an order risky.

## 8. Saved pipeline and summary

| Item | Value |
| --- | --- |
| File | `models/cancel_pipeline.joblib` (saved with `joblib.dump(..., compress=3)`) |
| Contents | (a) default logistic regression refitted on the full training set, with `build_features`, imputation, scaling and one-hot encoding; `build_features` is the first step (asserted in the script) |
| Size | 0.0034 MB (limit 25 MB) |
| SHA-256 | `9669d0f8461ce374cfa19dbf85d1c0303fcc62219031799ecb6d4e780fa54b19` |
| Threshold file | `models/cancel_threshold.json`, threshold 0.10 chosen on training out-of-fold probabilities |
| Check | Both files reloaded from disk; probabilities for the first 5 rows of `data/test.csv` identical to the in-memory model |

First five test orders scored by the reloaded files:

| order_id | P(cancel) | Decision at 0.10 | Actual |
| --- | ---: | --- | ---: |
| 100376 | 0.0212 | no call | 0 |
| 105045 | 0.2220 | call | 0 |
| 105272 | 0.0098 | no call | 0 |
| 104708 | 0.0080 | no call | 0 |
| 101619 | 0.5470 | call | 1 |

The SHA-256 refers to the committed file; saving the same model on another operating system can give a different hash because the compression library differs, while the predictions stay the same.

Security: a joblib file can run code when it is loaded. Model files must never be loaded from an untrusted source.

Summary: cancellations are rare (6.5%), so accuracy is not used as a headline metric; the model is judged by PR-AUC against a no-skill value of 0.066. After removing two leaky columns, default logistic regression gave the best cross-validated PR-AUC (0.2595, a near-tie with random forest). With a threshold of 0.10 chosen by business cost on training data only, it catches 90 of 157 test cancellations and reduces the expected cost from INR 7,274 (threshold 0.5) to INR 5,468 per 1,000 orders.
