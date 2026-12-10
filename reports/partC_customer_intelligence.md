# Part C - Customer segmentation, anomaly detection and restaurant recommendation

_Environment: Python 3.12.10, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1. Every number below is printed by `scripts/partC_customer_intelligence.py` (seed 42)._

Part C has no target to predict. Tasks 1 and 2 describe the 1,800 customers in `data/customers.csv`, so no train/test split is involved.

## 1. Customer segmentation with K-Means (task 1)

The four behaviour columns `monthly_orders`, `avg_order_value_inr`, `promo_share` and `late_night_share` were standardised (mean 0, standard deviation 1) before clustering. Order value is measured in hundreds of rupees while the two shares run from 0 to 1, so without scaling order value alone would decide every Euclidean distance.

K-Means was run for K = 2 to 7 with 10 initialisations and `random_state=42`. WCSS is the model's `inertia_`. The Dunn index is computed from its definition over the full 1,800 x 1,800 matrix of pairwise Euclidean distances (`scipy.spatial.distance.pdist` and `squareform`): the smallest distance between two customers in different clusters divided by the largest distance between two customers in the same cluster. Higher is better: clusters far apart and tight inside.

| K | WCSS | Dunn index | Smallest segment | WCSS drop from K-1 |
| --- | --- | --- | --- | --- |
| 2 | 3587.04 | 0.1740 | 842 | - |
| 3 | 900.64 | 0.3342 | 338 | 2686.40 |
| 4 | 811.79 | 0.0108 | 338 | 88.85 |
| 5 | 741.75 | 0.0138 | 296 | 70.04 |
| 6 | 702.15 | 0.0282 | 235 | 39.60 |
| 7 | 667.21 | 0.0282 | 171 | 34.94 |

**Chosen K = 3.** Both metrics point to the same answer:

- **Elbow:** WCSS falls by 2,686.40 (75% of the K = 2 value) when moving to K = 3, then by only 88.85 (under 10%) to K = 4 and by 70 or less per step after that. Extra clusters beyond three no longer explain much.
- **Dunn index:** K = 3 has the highest value, 0.3342, about twice K = 2 and about 30 times K = 4 (0.0108). The fourth centroid splits one of the three natural groups, which leaves customers from two different clusters almost touching, so the smallest between-cluster distance collapses.

The smallest segment at K = 3 holds 338 customers (19% of the base), large enough to act on.

## 2. Segment profiles and PCA (task 2)

Profiles use the original, unscaled values. The names are assigned by a rule applied to the profile, not by cluster number: the segment with the highest late-night share, the one with the highest monthly orders, and the remaining one. K-Means numbers its clusters in no meaningful order, so the names stay correct even if the numbering changes.

| Segment | Business name | Customers | Monthly orders | Avg order value (INR) | Promo share | Late-night share | Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Late-night premium spenders | 338 | 5.076 | 647.268 | 0.150 | 0.402 | Keep enough riders on duty after 22:00 and promote premium late-night menus. |
| 1 | Occasional low spenders | 842 | 3.063 | 280.618 | 0.101 | 0.054 | Send a reminder and a one-time offer to raise ordering frequency. |
| 2 | Frequent promo-driven regulars | 620 | 9.008 | 421.314 | 0.451 | 0.097 | Move them to a loyalty or subscription plan to reduce dependence on promo codes. |

The late-night segment spends the most per order (INR 647) and places 40% of its orders late at night. The largest segment (842 customers) orders about three times a month at INR 281 and rarely uses promos. The regulars order nine times a month, and 45% of those orders use a promo code, which makes them the most exposed to promo cost.

PCA was fitted on the same four standardised features.

| Component | Explained-variance ratio | Cumulative |
| --- | --- | --- |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

The ratios sum to 1.000000 (the script asserts this within 1e-6). **Three components are needed to keep 95% of the variance**; two components keep 93.87%, just short.

| Segment | Business name | PC1 | PC2 |
| --- | --- | --- | --- |
| 0 | Late-night premium spenders | +1.4340 | +2.2305 |
| 1 | Occasional low spenders | -1.5106 | +0.0398 |
| 2 | Frequent promo-driven regulars | +1.2697 | -1.2700 |

| Component | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
| --- | --- | --- | --- | --- |
| PC1 | 0.551 | 0.551 | 0.482 | 0.402 |
| PC2 | -0.417 | 0.427 | -0.520 | 0.611 |
| PC3 | 0.722 | -0.133 | -0.679 | 0.008 |
| PC4 | -0.041 | 0.705 | -0.190 | -0.682 |

PC1 gives all four features a positive weight, so it reads as overall engagement: the occasional low spenders sit on the negative side (-1.51) and the other two segments on the positive side. PC2 sets late-night share and order value against order frequency and promo use, which is exactly the axis that separates the late-night spenders (+2.23) from the promo-driven regulars (-1.27).

**Limitation of PCA for these data.** PCA only finds straight-line combinations of the standardised features and ignores the segment labels, so each component mixes all four behaviours, has no single business meaning, and need not be the direction that best separates the segments. Two components keep 93.9% of the variance, below the 95% target, so any two-dimensional picture hides the remaining 6.1%, most of it the frequency-versus-promo contrast in PC3.

## 3. Anomaly detection, three methods (task 3)

The detectors run on the cleaned orders from Part A, train and test together (11,960 orders). Missing numeric values were already filled with the training median in `data/train_imputed.csv` and `data/test_imputed.csv`, and the script asserts that none remain. `data/anomaly_truth.csv` lists the 120 injected abnormal orders. It is used only to score the detectors, never to build them.

- **z-score rule:** flag an order when its value is more than three standard deviations from the mean, |z| > 3 (population SD). Cut-off: mean 1019.23 + 3 x SD 2721.37 = INR 9,183.34.
- **IQR rule:** flag values outside Q1 - 1.5 x IQR and Q3 + 1.5 x IQR. With Q1 = 405 and Q3 = 1064, the fences are INR -583.50 and INR 2,052.50, so only the upper fence can flag anything. The fences differ slightly from Part A's (-589 and 2,059) because here they are computed on train and test together, as the brief asks.
- **Isolation Forest:** contamination 0.01, `random_state=42`, on `items`, `order_value_inr`, `distance_km`, `prep_time_min` and `rider_load`. The forest isolates each order with random splits, and abnormal orders need fewer splits. Splits compare one feature at a time, so the features are not scaled.

| Method | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| z-score, abs(z) > 3, on order value | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (1.5 x IQR) on order value | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (contamination 0.01), 5 features | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

The forest's three misses are injected orders at the low end of the anomaly range (INR 14,651 to 15,471 with 26 to 31 items, ordinary distance and prep time). Its three false alarms are not large baskets at all: they are 15.5 to 18 km trips with 31.7 to 32 minutes of prep time. Neither value-only rule can see that kind of unusual order. The IQR rule's 36 false alarms are genuine orders between INR 2,052.50 and INR 2,738, the largest normal order.

## 4. Contamination sensitivity and deployment choice (task 4)

| Contamination | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Contamination fixes how many orders the forest flags (0.5%, 1% or 2% of 11,960). The forest only does well when that matches the true anomaly rate, 120 / 11,960 = 1.0%: half the setting halves recall, and double the setting halves precision.

Evidence for the z-score failure conditions on `order_value_inr`:

| Measure | With the 120 anomalies | Without them |
| --- | --- | --- |
| Skewness | 10.46 | 0.59 |
| Mean (INR) | 1019.23 | 758.64 |
| Standard deviation (INR) | 2721.37 | 432.48 |
| z = 3 cut-off (INR) | 9183.34 | 2056.08 |
| IQR upper fence (INR) | 2052.50 | 2027.00 |

The smallest injected anomaly is INR 14,264 and the largest normal order is INR 2,738.

**Deployment.** I would deploy the IQR rule. It caught all 120 anomalies (recall 1.0000) with 36 false alarms, 0.3% of orders. Its fence barely moves when anomalies are present (INR 2,027 to 2,052), and it needs no setting tied to the unknown anomaly rate, whereas the forest's F1 falls from 0.9750 to 0.6667 at contamination 0.005 or 0.02. The z-score rule scored perfectly only because every injected basket (INR 14,264 and above) dwarfs any normal order. Its failure conditions are present: the anomalies raise skewness from 0.59 to 10.46 and inflate the standard deviation 6.3 times, lifting the cut-off from INR 2,056 to INR 9,183, so a suspicious INR 5,000 basket would be masked.

## 5. Item-based collaborative filtering (task 5)

`data/interactions.csv` holds 19,694 ratings (1 to 5) from 2,996 users on 80 restaurants. The user-restaurant matrix has 2,996 x 80 = 239,680 cells, so **sparsity = 1 - 19,694 / 239,680 = 0.9178**: 91.78% of the cells are empty, and a typical user has rated about 6 of the 80 restaurants. That is why the model borrows evidence from similar restaurants instead of relying on a user's own few ratings.

The recommender is written from scratch with NumPy and pandas, following the brief's rules:

1. Hold out 20% of the ratings at random (`train_test_split`, seed 42): 15,755 training and 3,939 test ratings.
2. Build the user-restaurant matrix from the training ratings and mean-centre each user's ratings by that user's mean over their training ratings. A centred rating says "above or below this user's usual", so generous and strict raters become comparable.
3. Compute the cosine similarity between every pair of mean-centred restaurant columns, with unrated entries counted as zero.
4. Predict a user's rating for a restaurant from the restaurants that user rated in training with positive similarity to it, keeping at most the 10 most similar (ties by smaller `restaurant_id`): prediction = user mean + sum(similarity x centred rating) / sum(abs(similarity)).
5. If no rated restaurant has positive similarity, predict the user's mean; if the user has no training ratings, predict the global training mean (2.9384).

| Predictor | Test RMSE |
| --- | --- |
| Global training mean (2.9384 for every pair) | 1.1751 |
| Item-based collaborative filtering | 1.0055 |

Item-based filtering is 14.4% below the global-mean predictor, and the script asserts that it is lower. Of the 3,939 test predictions, 3,356 used neighbours, 573 fell back to the user's mean and 10 to the global mean.

After the hold-out measurement, the model is refitted on all 19,694 ratings so the recommendations use every rating; the hold-out has already done its job of measuring. Candidates exclude every restaurant the user rated anywhere in `interactions.csv`. Predictions are rounded to six decimals, sorted from highest to lowest, with ties broken by the smaller `restaurant_id`.

| User | Ratings | User mean | Top-5 restaurants (predicted rating) |
| --- | --- | --- | --- |
| 1 | 7 | 2.1429 | 71 (2.469076), 58 (2.343936), 56 (2.288605), 46 (2.282392), 6 (2.278685) |
| 2 | 6 | 3.0000 | 42 (4.781524), 68 (4.723649), 10 (4.698831), 8 (4.680101), 59 (4.644614) |
| 3 | 3 | 2.6667 | 1 (4.000000), 11 (4.000000), 12 (4.000000), 13 (4.000000), 14 (4.000000) |

Users 1 and 2 match the brief's reference run exactly (the script asserts both lists). User 3 shows the ties the brief warns about. For these restaurants the only positively similar restaurant user 3 has rated is restaurant 28, rated 4. With a single neighbour the formula returns that neighbour's rating, mean + s x (4 - mean) / s = 4, so many restaurants tie at 4.000000 and the smaller IDs come first. The brief describes user 3 as having 8 ratings; in the generated data the user has 3, and the tie behaviour is the same.
