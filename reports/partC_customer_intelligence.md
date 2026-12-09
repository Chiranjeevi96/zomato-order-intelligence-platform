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
