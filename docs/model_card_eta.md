# Model card - delivery-time estimate (ETA)

| Item | Value |
| --- | --- |
| Model | Lasso regression (alpha 0.01) inside a scikit-learn pipeline that starts with `build_features` |
| File | `models/eta_pipeline.joblib`, served as version `Lasso-1b2d361d1250` |
| Output | Estimated delivery time in minutes, from `POST /predict/eta` |
| Owner | Capstone author; built in Part B, served in Part E |
| Date | Saved 6 Dec 2026, served from 15 Dec 2026 |

## Intended use

Show a customer the expected delivery time once a rider has been assigned, and refresh it while the order is open.
It is meant for synthetic Zomato-style orders in five Indian cities (Bengaluru, Delhi, Hyderabad, Mumbai, Pune).

Not intended for: promising a guaranteed delivery time, paying or penalising riders, judging restaurants, or orders
from cities, cuisines or payment modes the model has not seen.

## Training data

- `data/train.csv`: 9,568 cleaned orders from the Part A split (80/20, seed 42, stratified on `cancelled`);
  SHA-256 `00e17bb4...919d`. The data is synthetic, made by `data/generate_data.py`.
- Inputs: order value, items, distance, rider load, promo flag, weather, payment mode, city, the hour of the order
  (as sine and cosine, plus a peak flag), the restaurant's rating, usual prep time and order count, a distance band,
  and an interaction of distance and rain. 13 numeric and 5 categorical inputs, 29 columns after encoding.
- Not used (leakage register, Part B): `prep_time_min` (only known after cooking), `cancelled`, `refund_issued`,
  identifiers. `rider_load` is used because it is known when the estimate is shown.
- Missing values are imputed with training medians (numbers) and the most frequent value (categories).

## Metrics

Test set, 2,392 orders, evaluated once after every choice was made on the training set:

| Metric | Value |
| --- | --- |
| RMSE | 5.58 minutes (baseline that always predicts the mean: 14.75, so 62% lower; target was 30%) |
| MAE | 4.15 minutes |
| Median absolute error | 3.3 minutes |
| Mean residual | +0.01 minutes (no lean towards early or late) |

By segment (RMSE in minutes):

| Segment | Orders | RMSE |
| --- | --- | --- |
| Bengaluru | 518 | 5.28 |
| Mumbai | 525 | 5.42 |
| Hyderabad | 426 | 5.43 |
| Delhi | 450 | 5.48 |
| Pune | 473 | 6.26 |
| Distance under 2 km | 535 | 4.19 |
| Distance 2 to under 5 km | 1,076 | 4.77 |
| Distance 5 km or more | 690 | 5.68 |
| Distance missing | 91 | 14.17 |

## Limitations

- Orders with no distance are estimated almost as badly as the baseline (RMSE 14.17), because distance is the most
  important input and the median used in its place says nothing about the trip.
- Error grows with distance, and Pune is the least accurate city, partly because it has the most missing distances.
- A linear model extrapolates in a straight line: for trips much longer than those seen in training, or a new weather
  pattern, it can be confidently wrong. The drift check in Part E flags these cases.
- The data is synthetic; real traffic, festivals and restaurant delays will add error the model has never seen.

## Ethical considerations

- The estimate is shown to customers, so a systematically late or early estimate in one city would treat those
  customers unequally. Residual means by city are all within 0.3 minutes of zero, so there is no sign of that here.
- It must not be used to judge or pay riders: a late delivery against the estimate may come from traffic, weather or
  the kitchen, not the rider.
- The service logs no identifiers, only the prediction, the model version and timings (Part E task 4).
- For orders without a distance the app should show a wider time window instead of a single number.
