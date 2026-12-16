# Model card - cancellation risk

| Item | Value |
| --- | --- |
| Model | Logistic regression (default settings) inside a scikit-learn pipeline that starts with `build_features` |
| File | `models/cancel_pipeline.joblib`, served as version `LogisticRegression-9669d0f8461c` |
| Threshold | 0.10, chosen by business cost on out-of-fold training predictions (`models/cancel_threshold.json`) |
| Output | Probability that the order is cancelled and a flag (1 if the probability is at least 0.10), from `POST /predict/cancel-risk` |
| Owner | Capstone author; built in Part B, served in Part E |
| Date | Saved 8 Dec 2026, served from 15 Dec 2026 |

## Intended use

Decide which open orders get a confirmation call from support before a rider is dispatched, so that fewer riders are
sent to orders that will be cancelled. The flag is a prompt for a person to act, not a decision about the customer:
see the oversight bands in the Part E report.

Not intended for: refusing or delaying orders, changing prices or payment options for a customer, rating customers,
or any decision made without a person in the loop.

## Training data

- `data/train.csv`: 9,568 cleaned orders, 626 cancelled (6.54%), from the Part A split stratified on `cancelled`.
  The data is synthetic, made by `data/generate_data.py`.
- Same inputs and preprocessing as the ETA model: 13 numeric and 5 categorical inputs, 29 columns after encoding.
- Not used (leakage register, Part B): `refund_issued` and `delivery_time_min` (both recorded after the outcome),
  `prep_time_min`, identifiers.
- Five ways of handling the class imbalance were compared with stratified 5-fold cross-validation; plain logistic
  regression had the best mean PR-AUC (0.2595), a near tie with a random forest, and was kept as the simpler model.

## Metrics

Test set, 2,392 orders, 157 cancelled; the threshold was fixed before the test set was used:

| Metric | Value |
| --- | --- |
| PR-AUC | 0.326 (no-skill value 0.066, the positive rate) |
| Recall at 0.10 | 0.573 (90 of 157 cancellations caught) |
| Precision at 0.10 | 0.211 (about one flagged order in five is really cancelled) |
| Orders flagged | 426 of 2,392 (17.8%) |
| Expected cost per 1,000 orders | INR 5,468, against INR 7,274 at the default 0.5 and INR 7,876 with no model |

By city at the 0.10 threshold:

| City | Orders | Cancelled | Selection rate | TPR (recall) | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.183 | 0.545 | 0.159 | 0.189 |
| Delhi | 450 | 25 | 0.147 | 0.480 | 0.127 | 0.182 |
| Hyderabad | 426 | 29 | 0.171 | 0.655 | 0.136 | 0.260 |
| Mumbai | 525 | 29 | 0.227 | 0.655 | 0.202 | 0.160 |
| Pune | 473 | 41 | 0.154 | 0.537 | 0.118 | 0.301 |

## Limitations

- It ranks orders better than chance but is far from certain: four in five flags are false alarms, which the INR 15
  call cost makes acceptable, and 67 of 157 cancellations are still missed.
- Each city has only 25 to 41 cancelled test orders, so per-city rates move by several points if a few orders change.
- The cost figures (INR 120 for a missed cancellation, INR 15 for a call) are assumptions from the brief; if they
  change, the threshold must be chosen again.
- The main risk drivers are rider load, cash on delivery, order value and distance. Cash on delivery and city act as
  stand-ins for who the customer is, which is the source of the fairness concern below.
- The data is synthetic; real cancellation reasons (address problems, payment failures) are not in it.

## Ethical considerations

- Mumbai orders are flagged at 22.7% and Delhi orders at 14.7%, a selection ratio of 0.65, below the 0.80 rule. The
  flag only triggers a call, so the harm is a mild inconvenience, not a refusal of service, but customers in some
  cities are contacted more often. The Part E report discusses this and a possible mitigation.
- Cash on delivery raises the risk score. Customers without cards or digital wallets are more likely to pay cash, so
  the model must never be used to remove cash on delivery or to deprioritise these orders.
- The service logs no identifiers, only the flag, the probability of the predicted class, the model version and
  timings (Part E task 4).
- Every flag goes to a person; no order is cancelled, refused or charged differently because of the score.
