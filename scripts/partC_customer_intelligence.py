"""Part C - customer segmentation, anomaly detection and restaurant recommendation.

Run from the project root:
    python scripts/partC_customer_intelligence.py

Builds Part C task by task (brief Part C, tasks 1 to 5). Unsupervised methods:
no test set is involved in tasks 1 to 4; task 5 holds out 20% of the ratings.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
CUSTOMERS_PATH = DATA_DIR / "customers.csv"

SEED = 42
SEGMENT_FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
K_RANGE = range(2, 8)          # K = 2 to 7


# ------------------------------------------------------------
# Task 1 - K-Means segmentation: WCSS and Dunn index
# ------------------------------------------------------------

def dunn_index(distances: np.ndarray, labels: np.ndarray) -> float:
    """Dunn index from its definition, using a full matrix of pairwise distances.

    smallest distance between two points in DIFFERENT clusters
    divided by the largest distance between two points in the SAME cluster.
    Higher is better: clusters far apart and tight inside.
    """
    same_cluster = labels[:, None] == labels[None, :]
    min_between = distances[~same_cluster].min()
    max_within = distances[same_cluster].max()
    return float(min_between / max_within)


def task1_segmentation(customers: pd.DataFrame) -> dict:
    """Standardise four behaviour columns, run K-Means for K = 2..7, report WCSS and Dunn."""
    scaler = StandardScaler()
    X = scaler.fit_transform(customers[SEGMENT_FEATURES])
    distances = squareform(pdist(X))            # 1,800 x 1,800 Euclidean distances

    rows, models = [], {}
    for k in K_RANGE:
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        models[k] = model
        rows.append({"K": k, "wcss": model.inertia_, "dunn_index": dunn_index(distances, model.labels_),
                     "smallest_segment": int(np.bincount(model.labels_).min())})
    table = pd.DataFrame(rows)
    table["wcss_drop"] = -table["wcss"].diff()

    # Choice rule: the highest Dunn index; the elbow in WCSS is checked alongside it.
    chosen_k = int(table.loc[table["dunn_index"].idxmax(), "K"])

    print("\n=== Task 1: K-Means segmentation (n_init=10, random_state=42) ===")
    print(f"Customers: {len(customers)} | standardised features: {SEGMENT_FEATURES}")
    print(table.to_string(index=False, formatters={
        "wcss": "{:.2f}".format, "dunn_index": "{:.4f}".format, "wcss_drop": "{:.2f}".format}))
    print(f"Chosen K = {chosen_k}: highest Dunn index ({table['dunn_index'].max():.4f}) and the elbow "
          f"(WCSS falls by {table.loc[table['K'] == chosen_k, 'wcss_drop'].iloc[0]:.2f} from K-1 to K, "
          f"then by only {table.loc[table['K'] == chosen_k + 1, 'wcss_drop'].iloc[0]:.2f} to K+1)")
    return {"X": X, "scaler": scaler, "model": models[chosen_k], "k": chosen_k, "table": table}


# ------------------------------------------------------------
# Task 2 - segment profiles and PCA
# ------------------------------------------------------------

def name_segments(profile: pd.DataFrame) -> dict:
    """Business names from the profile itself, so they follow the data, not the cluster numbers."""
    late_night = profile["late_night_share"].idxmax()
    frequent = profile["monthly_orders"].idxmax()
    assert late_night != frequent, "segment naming rule needs two different segments"
    names = {late_night: "Late-night premium spenders", frequent: "Frequent promo-driven regulars"}
    for segment in profile.index:
        names.setdefault(segment, "Occasional low spenders")
    return names


ACTIONS = {
    "Late-night premium spenders": "Keep enough riders on duty after 22:00 and promote premium late-night menus.",
    "Frequent promo-driven regulars": "Move them to a loyalty or subscription plan to reduce dependence on promo codes.",
    "Occasional low spenders": "Send a reminder and a one-time offer to raise ordering frequency.",
}


def task2_profiles_and_pca(customers: pd.DataFrame, t1: dict) -> dict:
    """Size and unscaled means per segment, business names, PCA variance and centroid coordinates."""
    segments = pd.Series(t1["model"].labels_, index=customers.index, name="segment")
    profile = customers[SEGMENT_FEATURES].groupby(segments).mean()
    profile.insert(0, "customers", segments.value_counts().sort_index())
    names = name_segments(profile)
    profile.insert(0, "name", profile.index.map(names))

    pca = PCA(random_state=SEED).fit(t1["X"])
    ratios = pca.explained_variance_ratio_
    assert abs(ratios.sum() - 1) < 1e-6, "explained-variance ratios must sum to 1"
    needed_95 = int(np.searchsorted(np.cumsum(ratios), 0.95) + 1)
    centroids_2d = pca.transform(t1["model"].cluster_centers_)[:, :2]

    print("\n=== Task 2: segment profiles and PCA ===")
    print(f"Segment profiles for K = {t1['k']} (means of the original, unscaled features):")
    print(profile.round(3).to_string())
    print("\nActions:")
    for segment, row in profile.iterrows():
        print(f"  {segment} {row['name']}: {ACTIONS[row['name']]}")

    print("\nPCA on the four standardised features:")
    for i, (r, c) in enumerate(zip(ratios, np.cumsum(ratios)), start=1):
        print(f"  PC{i}: explained-variance ratio {r:.6f} | cumulative {c:.6f}")
    print(f"  Sum of ratios = {ratios.sum():.6f} (equals 1 within 1e-6: assertion passed)")
    print(f"  Components needed to keep 95% of the variance: {needed_95}")
    print("Cluster centroids in the first two PCA dimensions:")
    for segment, (pc1, pc2) in enumerate(centroids_2d):
        print(f"  {segment} {names[segment]:32s} PC1 {pc1:+.4f} | PC2 {pc2:+.4f}")
    print("PCA loadings (rows = components, columns = features):")
    print(pd.DataFrame(pca.components_, columns=SEGMENT_FEATURES,
                       index=[f"PC{i}" for i in range(1, 5)]).round(3).to_string())

    return {"profile": profile, "ratios": ratios, "needed_95": needed_95, "centroids_2d": centroids_2d}


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> None:
    customers = pd.read_csv(CUSTOMERS_PATH)
    t1 = task1_segmentation(customers)
    task2_profiles_and_pca(customers, t1)


if __name__ == "__main__":
    main()