# Part A - Data foundation and statistical audit

_Environment: Python 3.12.10, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1. Every number below is printed by `scripts/partA_clean_and_audit.py` (seed 42)._

## 1. Cleaning-step log (tasks 2 to 4)

| Cleaning stage | Row count | Missing values | Matches the brief's reference run |
| --- | --- | --- | --- |
| Raw dataset | 12400 | 1245 | yes |
| After cleaning step 1 | 12000 | 1200 | yes |
| After cleaning step 2 | 12000 | 1440 | yes |
| After cleaning step 3 | 12000 | 1440 | yes |
| After cleaning step 4 | 11960 | 1437 | yes |
| Task 4 - flag value outliers, rows kept (train + test) | 11960 | 1437 | n/a (task 4 step, no reference value) |
| Task 4 - impute with train-only median and mode (train + test) | 11960 | 0 | n/a (task 4 step, no reference value) |

Duplicates removed: 400. Missing cells rise by 240 when the text NA becomes a real missing value. Impossible rows removed: 40. Cleaned row count after the four steps: 11960.

## 2. Training-only rule, split and outlier flags (task 4)

The cleaned orders were split 80/20 with seed 42, stratified on `cancelled`, **before** any statistic was computed: train = 9568 rows, test = 2392 rows. Every median, mode, IQR fence, skewness value, correlation and test statistic in this report is computed from the **training rows only**; the test set is only ever transformed with values learned on train.

IQR fences learned on train: low = -589.0, high = 2059.0 (INR). Outliers are flagged in `is_value_outlier` and never removed or capped (Part C needs them).

| set | rows | is_value_outlier = 1 | share_pct |
| --- | --- | --- | --- |
| train | 9568 | 124 | 1.2960 |
| test | 2392 | 30 | 1.2542 |

Imputation values learned on train: distance_km = 3.56, prep_time_min = 18.2, rider_load = 2.0; weather mode = clear. Missing cells after imputation: 0 in both imputed files.

> **Why the training-only rule matters:** The test set is like future orders that the model has not seen yet, so we keep it separate until the final check. If we calculate the medians, the mode or the outlier fences using the test data as well, the test data leaks into training. This is called data leakage, and it makes the results look better that they really are. So all these values are calculated only from the training data (9,568 rows) and then applied to the test data.

## 3. Merge checks and pandas tables (task 5)

Left joins on `restaurant_id` (indicator `_merge_restaurant`) then `customer_id` (indicator `_merge_customer`); customer `city` was dropped before merging to avoid a column clash. No row is `left_only` in either indicator.

### (a) Mean delivery time, order count and cancellation rate by city and weather

| city | weather | mean_delivery_time_min | order_count | cancellation_rate_pct |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.6830 | 1332 | 5.9309 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 16.4286 |
| Bengaluru | rain | 57.9879 | 420 | 5.2381 |
| Delhi | clear | 51.3877 | 1304 | 5.2147 |
| Delhi | heavy_rain | 64.7141 | 149 | 13.4228 |
| Delhi | rain | 57.2132 | 409 | 4.6455 |
| Hyderabad | clear | 51.4180 | 1249 | 5.6845 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 11.7647 |
| Hyderabad | rain | 56.6504 | 365 | 6.3014 |
| Mumbai | clear | 51.4955 | 1502 | 7.3236 |
| Mumbai | heavy_rain | 64.6113 | 186 | 13.4409 |
| Mumbai | rain | 58.1499 | 431 | 7.4246 |
| Pune | clear | 51.6214 | 1372 | 5.1020 |
| Pune | heavy_rain | 67.6938 | 162 | 16.0494 |
| Pune | rain | 57.2152 | 428 | 5.6075 |

### (b) Percentage of orders with delivery_time_min above 60, by city

| city | pct_orders_over_60_min |
| --- | --- |
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## 4. NumPy re-computation (task 6)

Maximum absolute difference NumPy vs pandas: per-city percentage = 0.00e+00; 5x3 matrix = 1.07e-13 (both below 1e-06).

### (a) Percentage of orders over 60 minutes, by city (NumPy)

| city | pct_orders_over_60_min |
| --- | --- |
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

### (b) 5x3 mean delivery time, rows = city and columns = weather (NumPy)

| city | clear | heavy_rain | rain |
| --- | --- | --- | --- |
| Bengaluru | 51.6830 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.4180 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

## 5. Exploratory analysis on the training set (task 7)

**Skewness before and after a log transform** (pandas `.skew()`; log1p(X) = ln(1 + X))

| Feature | Skewness before | Skewness after log |
| --- | --- | --- |
| delivery_time_min | 0.7173 | -0.0730 |
| order_value_inr | 10.5778 | 0.6741 |

> **Interpretation: skewness:** order_value_inr is much more skewed (10.58) than delivery_time_min (0.72). Most orders are around Rs 712, but a few very large orders (up to about Rs 39,900) create a long tail on the right. The log transform shrinks these large values, so the skewness drops to 0.67. delivery_time_min is only slightly skewed, so the log changes little (0.72 to -0.07) and is not really needed.

### Top three features correlated with delivery_time_min (Pearson r)

Candidate features: every numeric column except the IDs, the target, the outcome columns (`cancelled`, `refund_issued`) and the derived `is_value_outlier` flag.

**Answer - top three on the imputed training set (order-level columns):**

| Feature | Correlation with delivery_time_min |
| --- | --- |
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

_Supplementary only - the same ranking after joining restaurant and customer columns (the task 5 table); a restaurant-level column can enter the list here:_

| Feature | Correlation with delivery_time_min |
| --- | --- |
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

> **Interpretation: correlations:** -The top three features make sense for a delivery. distance_km has the strongest link (0.78), because a longer distance means a longer ride. prep_time_min (0.37) matters because the rider waits until the food is ready, and rider_load (0.19) matters because a rider carrying more orders reaches each customer later. In the supplementary table avg_prep_min appears third because it is the restaurant's usual prep time, which is close to prep_time_min. These are correlations, not proof of cause.

**Data-quality table** (defect counts come from the raw file after exact duplicates were dropped, because cleaning runs before the split)

| Dimension | Defect found | Affected rows | Cleaning step |
| --- | --- | --- | --- |
| Accuracy | Orders with zero items or negative distance | 40 | Step 4: Remove impossible records |
| Completeness | Missing values: 1440 cells across 1382 rows; 240 literal weather NA values | 1382 | Step 2: Convert text NA to missing and preserve blanks; Task 4: Training-only imputation |
| Consistency | City labels requiring standardisation: 1438 rows; timestamps: 2400 rows in the second (day-first) format; order values stored as text: 1200 rows | City: 1438; timestamps: 2400; order values: 1200 | Step 2: String standardisation; Step 3: Type correction |
| Timeliness | Outside required date window: 0; future timestamps: 0 | 0 | None required if no defects found; Step 3 parses timestamps and Task 3 assertions validate the date window |

Consistency counts are separate checks and may overlap.

## 6. Hypothesis tests (task 8; imputed training set only)

Significance level for every test: 0.05.

### (i) Clear vs rain delivery time

- Shapiro-Wilk H0: the sample comes from a normal distribution. H1: it does not.
- Shapiro-Wilk, 500 random clear times: W = 0.965823, p = 2.175e-09
- Shapiro-Wilk, 500 random rain times: W = 0.982344, p = 9.232e-06
- Both samples normal? False
- Comparison test: Mann-Whitney U test, run on all 6759 clear and 2053 rain training orders
- H0: The clear-weather and rain-weather delivery-time distributions are equal.
- H1: The clear-weather and rain-weather delivery-time distributions differ.
- U-statistic = 5216525, p-value = 3.27e-65, alpha = 0.05
- Statistical decision: Reject H0: the training data provide statistically significant evidence of a delivery-time difference between clear and rain weather.
- Group means: clear 51.5229 min, rain 57.4687 min

> **Test choice, business decision and error types:** The Shapiro-Wilk test showed that neither sample is normal (p = 2.2e-09 for clear and 9.2e-06 for rain), so I used the Mann-Whitney U test instead of the t-test, on all 6,759 clear and 2,053 rain orders. The result is significant (p = 3.3e-65): rain orders take about 6 minutes longer on average (57.5 vs 51.5 minutes). Business decision: the app should show a longer delivery time when it rains and plan more rider capacity on rainy days, so customers are not given times we cannot meet. A Type I error would be concluding that rain slows delivery when it does not, so we would add extra time for no reason. A Type II error would be missing a real rain delay, so customers would get delivery times that are too short.

### (ii) Delivery time across the five cities

| city | n | mean_delivery_time_min |
| --- | --- | --- |
| Bengaluru | 1892 | 54.1136 |
| Delhi | 1862 | 53.7337 |
| Hyderabad | 1733 | 53.5103 |
| Mumbai | 2119 | 54.0002 |
| Pune | 1962 | 54.1688 |

- Test: Kruskal-Wallis test (Kruskal-Wallis was selected because the Exercise 1 normality check failed for at least one group, which argues against ANOVA; Shapiro-Wilk on 500 random orders per city also rejected normality in 5 of 5 cities.)
- H0: The delivery-time distributions are the same across all five cities.
- H1: At least one city's delivery-time distribution differs.
- H-statistic = 2.9935916, p-value = 0.5589, alpha = 0.05
- Supporting normality check (Shapiro-Wilk, 500 random orders per city), p-values: Bengaluru 4.11e-09, Delhi 4.15e-08, Hyderabad 1.17e-05, Mumbai 2.11e-07, Pune 2.12e-10
- Robustness check: one-way ANOVA on the same data gives p = 0.6182, the same decision.
- Statistical decision: Fail to reject H0: there is insufficient evidence of a city-level difference in delivery-time outcomes in this training sample.

> **Business decision:** I used the Kruskal-Wallis test because the normality check failed (it also failed in all five cities). If the result had been significant, some cities would be slower and would need local action, such as more riders. The result is not significant (p = 0.559), and the city averages differ by only 0.66 minutes, so the data does not show a real city difference. This does not prove the cities are the same. The business should keep tracking all five cities with the same measures instead of spending money on city-specific changes.

### (iii) payment_mode vs cancelled (chi-square test of independence)

Observed counts:

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected counts under independence:

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.2690 | 126.7310 |
| cod | 1701.8585 | 119.1415 |
| upi | 4577.5414 | 320.4586 |
| wallet | 852.3311 | 59.6689 |

- H0: Payment mode and cancellation status are independent.
- H1: Payment mode and cancellation status are associated.
- Chi-square = 182.22491, dof = 3, p-value = 2.917e-39, alpha = 0.05
- Smallest expected count = 59.67 (5 or more, so the test is valid)

> **Business decision and causation:** Payment mode and cancellation are strongly linked (p = 2.9e-39). Cash on delivery orders are cancelled 13.6% of the time, compared with about 5% for UPI, card and wallet, and COD is 19% of orders but 39.5% of cancellations. Business decision: look into adding a confirmation step for COD orders, and use payment mode in the cancellation model. This link does not prove that paying cash causes cancellation, because COD orders may also differ in other ways, such as basket size, distance or city. Only an experiment, for example trying the confirmation step on a random half of COD orders, can prove the cause.

### (iv) 95% confidence interval for mean delivery time

- n = 9568, x-bar = 53.916607 min, s = 14.557477 min, standard error = 0.148825
- Formula: x-bar +/- 1.96 * s / sqrt(n)
- 95% confidence interval: (53.624911, 54.208304) minutes
- A confidence interval is an estimate, so it has no H0, H1 or p-value.

> **Interpretation:** The 95% confidence interval for the mean delivery time is 53.6 to 54.2 minutes. This means that if we took many samples and built the interval the same way each time, about 95% of those intervals would contain the true average delivery time; it does not mean there is a 95% chance for this one interval. The business can use about 54 minutes as an overall planning number, but not as the ETA for a single order, because single orders vary a lot (standard deviation about 14.6 minutes).
