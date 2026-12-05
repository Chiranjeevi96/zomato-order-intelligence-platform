# Part B Stage 1 - Delivery-time (ETA) model

Script: `scripts/partB_eta.py` (run from the project root: `python scripts/partB_eta.py`).
Feature code: `src/features.py`.

Protocol: every choice (features, k, penalty strength, tuning) is made with cross-validation
or the validation split on the training set only. The test set is used once, at the end,
to report figures for the single chosen model.

## 1. Problem framing and baseline

| Item | Value |
| --- | --- |
| Target | `delivery_time_min` (minutes) |
| Problem type | Supervised regression |
| Metric | RMSE in minutes (lower is better) |
| Rows | 9,568 train / 2,392 test (Part A split) |
| Baseline | Predict the training mean, 53.9166 minutes, for every order |
| Baseline test RMSE | 14.7496 minutes (reporting figure only, not used for any choice) |
| Success criterion | Final test RMSE <= 10.3247 minutes (at least 30% below baseline) |

If we told every customer 54 minutes without looking at distance, weather or anything else, the estimate would typically be off by about 15 minutes. This is the baseline: the score of a model that knows nothing about the order. Any real model must beat it, otherwise it is useless. Our target is at least 30% better, which means a final test RMSE of 10.32 minutes or less.

## 2. Features, pipeline and leakage register

`build_features(df, freq_counts)` is the first step of the pipeline
(`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`), so training and
serving build features with the same code.

| Feature | How it is built |
| --- | --- |
| Restaurant attributes | Left join of `restaurants.csv` (`cuisine`, `rating`, `avg_prep_min`, `price_tier`) |
| `is_peak` | 1 if the order hour is 19, 20 or 21, else 0 |
| `hour_sin`, `hour_cos` | Hour placed on a circle: sin and cos of sin and cos of `2 * pi * hour / 24` |
| `restaurant_freq` | Order count per restaurant from the training set; unseen restaurant gets 0 |
| `distance_x_rain` | Interaction: `distance_km` x (1 if weather is rain or heavy_rain) |
| `distance_band` | Binned: short (< 2 km), medium (2 to < 5 km), long (>= 5 km) |

After this step a `ColumnTransformer` imputes numbers with the training median and scales them,
imputes categories with the most frequent training value, and one-hot encodes them with
`handle_unknown="ignore"`. Linear models use `drop="first"`; tree models keep every dummy.
All statistics are learned from the training set only.

Rank check (linear design matrix): 9,568 rows x 29 columns; rank with intercept = 30 = 29 + 1,
so the matrix has full column rank and no dummy trap.

Time goes round like a clock, but as a plain number 23 and 0 look 23 hours apart when they are really only one hour apart. Sine and cosine place each hour on a circle, so 23:00 and 00:00 sit next to each other. We need both values: in the sample, 13:00 and 23:00 have the same sine (-0.259) but different cosines (-0.966 and +0.966), so sine alone would mix them up.

### Leakage register

| Column | Used? | Reason |
| --- | --- | --- |
| `delivery_time_min` | No | The target itself |
| `order_id` | No | Identifier with no meaning; the model would memorise rows |
| `cancelled` | No | Outcome recorded after the order |
| `refund_issued` | No | Outcome recorded after the order |
| `prep_time_min` | No | Actual kitchen time is only known after cooking; `avg_prep_min` is used instead |
| `rider_load` | Yes | Known once a rider is assigned, when the estimate is shown and refreshed |
| `customer_id` | No | Identifier; the model would memorise customers |
| `restaurant_id` | No (raw) | Replaced by `restaurant_freq` |
| `order_ts` | No (raw) | Replaced by `hour_sin`, `hour_cos` and `is_peak` |

I dropped prep_time_min because it is the actual cooking time, which is only known after the kitchen finishes, after the customer has already seen the estimate. Using it would mean using the future, so I use the restaurant's usual prep time (avg_prep_min) instead. I kept rider_load because the estimate is shown and updated once a rider is assigned, and at that moment the rider's current load is known.

## 3. Linear regression and k-nearest neighbours

5-fold cross-validation on the training set (`shuffle=True`, `random_state=42`).

| Model | Mean CV RMSE (minutes) | SD |
| --- | --- | --- |
| Linear regression | 5.4176 | 0.1695 |
| kNN, best k = 17 | 7.2917 | 0.2227 |

Mean CV RMSE per k (kNN, features scaled):

| k | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 19 | 21 | 23 | 25 | 27 | 29 | 31 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CV RMSE | 8.0164 | 7.5907 | 7.3998 | 7.3282 | 7.3230 | 7.3029 | 7.2938 | **7.2917** | 7.3030 | 7.3256 | 7.3440 | 7.3677 | 7.3807 | 7.3912 | 7.4026 |

With very few neighbours (k = 3) the prediction copies the noise of just three orders, so the error is high (8.02). The error is lowest at k = 17 (7.29), where there are enough neighbours to average out the noise but they are still similar orders. After that the error rises slowly because the extra neighbours are less alike. Linear regression (5.42) beats kNN because delivery time here mostly adds up from separate effects: minutes per km, extra minutes for rain and for rider load. That is exactly what a linear model assumes, while kNN struggles to find truly similar orders across many columns.

Three largest linear coefficients (absolute value), intercept 51.5391 minutes:

| Feature | Coefficient | Meaning in minutes |
| --- | --- | --- |
| `weather_heavy_rain` | +14.0300 | Versus `clear` weather (the dropped baseline category) |
| `distance_km` | +11.2852 per 1 SD (1 SD = 2.711 km) | About +4.16 minutes per extra km |
| `weather_rain` | +5.9627 | Versus `clear` weather (the dropped baseline category) |

This number is a comparison, not a total. Because we used drop='first', one weather category was dropped and became the baseline, which is clear weather. So +14.03 means a heavy-rain order is predicted to take about 14 minutes longer than the same order in clear weather, with distance, rider load and everything else kept the same. In the same way, rain adds about 6 minutes compared with clear. The raw averages agree: heavy rain 65.67 minutes against clear 51.45, a gap of about 14.

## 4. Regularisation (Ridge, Lasso, ElasticNet)

Penalty strength (alpha) chosen by 5-fold CV on the training set over a log grid of 15 values
from 0.0001 to 1000. ElasticNet uses `l1_ratio=0.5`.

| alpha | Ridge | Lasso | ElasticNet |
| --- | --- | --- | --- |
| 0.0001 | 5.4176 | 5.4175 | 5.4175 |
| 0.000316 | 5.4176 | 5.4174 | 5.4175 |
| 0.001 | 5.4176 | 5.4169 | **5.4174** |
| 0.003162 | 5.4176 | 5.4159 | 5.4185 |
| 0.01 | 5.4176 | **5.4145** | 5.4312 |
| 0.031623 | 5.4176 | 5.4178 | 5.5088 |
| 0.1 | 5.4176 | 5.4606 | 5.7434 |
| 0.316228 | **5.4176** | 5.7786 | 6.2182 |
| 1 | 5.4176 | 6.4877 | 7.6210 |
| 3.162278 | 5.4176 | 8.6740 | 10.6956 |
| 10 | 5.4186 | 13.5031 | 13.6479 |
| 31.622777 | 5.4274 | 14.5551 | 14.5551 |
| 100 | 5.4815 | 14.5551 | 14.5551 |
| 316.227766 | 5.6609 | 14.5551 | 14.5551 |
| 1000 | 6.0125 | 14.5551 | 14.5551 |

| Model | Chosen alpha | Mean CV RMSE (minutes) | Coefficients set to zero |
| --- | --- | --- | --- |
| Ridge | 0.316228 | 5.4176 | 0 of 29 |
| Lasso | 0.01 | 5.4145 | 10 of 29 |
| ElasticNet | 0.001 | 5.4174 | 0 of 29 |

Features Lasso set exactly to zero: `items`, `rating`, `hour_sin`, `restaurant_freq`,
`city_Delhi`, `city_Mumbai`, `city_Pune`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Pizza`.

Lasso gave the lowest CV error and did it with 10 fewer features, so city, payment mode, number of items and restaurant rating add almost nothing once distance, weather and rider load are known. Ridge's curve is almost flat up to alpha 3, because with 9,568 rows a small penalty hardly changes the coefficients; its best alpha wins by a tiny margin, but I still follow the rule of lowest CV RMSE. With a very large alpha, Lasso and ElasticNet set every coefficient to zero and only predict the average, which is why their error climbs to 14.56, close to the baseline.

Lasso can set coefficients exactly to zero because its penalty is the absolute value of each coefficient: the cost of keeping a weak feature stays the same all the way down to zero, so it is cheaper to drop it completely. Ridge uses the square of each coefficient, and a square becomes tiny near zero (0.01 squared is 0.0001), so Ridge shrinks weak features towards zero but almost never all the way.

## 5. Tree ensembles (random forest and XGBoost)

One ETA validation split is defined once in `make_validation_split()`: `train_test_split` on the
training set with `test_size=0.2` and `random_state=42` (7,654 fit rows, 1,914 validation rows).
It is reused for every validation figure, the random-forest comparison and XGBoost early stopping.
Tree models use full one-hot encoding (no dropped category).

| Model | Setting | Result |
| --- | --- | --- |
| Random forest | 300 trees, `min_samples_leaf=5`, OOB scoring | OOB R2 0.8373, validation R2 0.8358, validation RMSE 5.7977 |
| XGBoost | up to 2000 trees, learning rate 0.05, max depth 4, early stopping 50 rounds | best iteration 148, validation R2 0.8500, validation RMSE 5.5422 |

Early stopping is used only on this fixed validation split, never inside cross-validation or a
search, because CV folds do not provide a separate validation set for it.

Top 5 random-forest features:

| Rank | Impurity importance | Value | Permutation importance (validation) | RMSE increase (min) |
| --- | --- | --- | --- | --- |
| 1 | distance_km | 0.6698 | distance_km | 9.8702 |
| 2 | avg_prep_min | 0.1291 | avg_prep_min | 2.8878 |
| 3 | distance_x_rain | 0.0573 | distance_x_rain | 1.4250 |
| 4 | rider_load | 0.0304 | rider_load | 0.7295 |
| 5 | is_peak | 0.0240 | is_peak | 0.7178 |

The OOB R2 (0.8373) and the validation R2 (0.8358) are almost the same, so the out-of-bag estimate is honest and the forest is not overfitting. XGBoost stopped at tree 148 because more trees no longer improved the validation error. Neither tree model beats Lasso (CV RMSE about 5.41): delivery time in this data mostly adds up from separate effects such as minutes per km and extra minutes for rain, which a linear model captures directly, while trees have to copy a straight line with many small steps.

Both importance methods agree on the top 5 here, with distance far ahead. They can disagree in general because impurity importance is measured on the training data and favours numeric features with many possible split points, while permutation importance is measured on validation data and shows what really helps on unseen orders. When two features carry the same information, permutation importance can also rate both low, because shuffling one leaves the other to do the job.

## 6. Tuning and experiment log

Protocol: every candidate is scored with the same 5-fold CV on the training set (`shuffle=True`,
`random_state=42`) and the same ETA validation split. The model with the lowest mean CV RMSE is
chosen, refitted on the full training set and evaluated on the test set once.

- Exhaustive grid search: ElasticNet, `alpha` in {0.0003, 0.001, 0.003, 0.01, 0.03} x
  `l1_ratio` in {0.1, 0.5, 0.9, 1.0} = 20 configurations.
- Randomised search: XGBoost, 25 sampled configurations (`n_estimators` 100-800, `max_depth` 2-6,
  `learning_rate` 0.01-0.2 log scale, `min_child_weight` 1-10, `reg_lambda` 0.1-10 log scale).
  Tree counts are fixed; there is no early stopping inside CV or the searches.

Experiment log: `experiments/experiment_log.csv`, 14 rows, `data_version` =
`00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d` (SHA-256 of `data/train.csv`).

| run_id | Model | Parameters | CV RMSE mean | CV RMSE SD | val RMSE |
| --- | --- | --- | --- | --- | --- |
| R01 | LinearRegression | - | 5.4176 | 0.1695 | 5.4151 |
| R02 | KNeighborsRegressor | k = 17 | 7.2917 | 0.2227 | 7.1565 |
| R03 | Ridge | alpha 0.316228 | 5.4176 | 0.1695 | 5.4149 |
| R04 | Lasso | alpha 0.01 | 5.4145 | 0.1690 | 5.4090 |
| R05 | ElasticNet | alpha 0.001, l1_ratio 0.5 | 5.4174 | 0.1695 | 5.4124 |
| R06 | RandomForestRegressor | 300 trees, min_samples_leaf 5 | 5.8464 | 0.1681 | 5.7977 |
| R07 | XGBRegressor | 149 trees, lr 0.05, depth 4 | 5.5571 | 0.1695 | 5.5422 |
| R08 | ElasticNet (grid 1st) | alpha 0.01, l1_ratio 1.0 | 5.4145 | 0.1690 | 5.4090 |
| R09 | ElasticNet (grid 2nd) | alpha 0.003, l1_ratio 1.0 | 5.4159 | 0.1692 | 5.4124 |
| R10 | ElasticNet (grid 3rd) | alpha 0.01, l1_ratio 0.9 | 5.4161 | 0.1693 | 5.4066 |
| R11 | XGBRegressor (random 1st) | 653 trees, lr 0.043898, depth 2, mcw 10, lambda 0.756263 | 5.5134 | 0.1817 | 5.5058 |
| R12 | XGBRegressor (random 2nd) | 620 trees, lr 0.050823, depth 2, mcw 1, lambda 3.503398 | 5.5194 | 0.1803 | 5.5101 |
| R13 | XGBRegressor (random 3rd) | 439 trees, lr 0.031728, depth 3, mcw 5, lambda 0.303425 | 5.5411 | 0.1754 | 5.5481 |

FINAL row (chosen model):

| Model | CV RMSE mean | val RMSE (before refit) | Test RMSE | Test MAE | Test R2 |
| --- | --- | --- | --- | --- | --- |
| Lasso, alpha 0.01 | 5.4145 | 5.4090 | 5.5793 | 4.1482 | 0.8569 |

Result: the final test RMSE is 5.5793 minutes against a baseline of 14.7496 minutes, a 62.2% reduction, so the 30% success criterion (RMSE <= 10.3247) is met.

Lasso was chosen because it had the lowest mean CV RMSE. R08 is the same model as R04, because ElasticNet with `l1_ratio=1.0` is exactly Lasso, so the grid search confirmed the task 4 result independently. Tuned XGBoost (best 5.5134) still did not beat Lasso, and its best settings all used shallow trees of depth 2 to 3, the closest a tree model gets to adding up separate effects. The test RMSE (5.58) is a little higher than the CV RMSE (5.41), which is normal for new data; the gap is small, so the model generalises well. In business terms, the estimate is typically off by about 4 minutes (MAE 4.15).

Reproducibility note: XGBoost row subsampling (`subsample`) was left out of the search because its random draws come from the C++ library and differ between Windows and Linux. Without it, the experiment log is identical on both systems (checked with SHA-256).
