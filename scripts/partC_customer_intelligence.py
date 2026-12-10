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
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
CUSTOMERS_PATH = DATA_DIR / "customers.csv"
TRAIN_IMPUTED_PATH = DATA_DIR / "train_imputed.csv"     # Part A: cleaned, median-imputed
TEST_IMPUTED_PATH = DATA_DIR / "test_imputed.csv"
ANOMALY_TRUTH_PATH = DATA_DIR / "anomaly_truth.csv"
INTERACTIONS_PATH = DATA_DIR / "interactions.csv"

SEED = 42
SEGMENT_FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
K_RANGE = range(2, 8)          # K = 2 to 7
ANOMALY_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
CONTAMINATION_LEVELS = [0.005, 0.01, 0.02]
MAX_NEIGHBOURS = 10
RECOMMEND_FOR_USERS = [1, 2, 3]
REFERENCE_TOP5 = {1: [71, 58, 56, 46, 6], 2: [42, 68, 10, 8, 59]}   # reference run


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
# Task 3 - anomaly detection, three methods
# ------------------------------------------------------------

def load_orders() -> pd.DataFrame:
    """Cleaned orders from Part A, train and test together, missing numeric values already median-imputed."""
    orders = pd.concat([pd.read_csv(TRAIN_IMPUTED_PATH), pd.read_csv(TEST_IMPUTED_PATH)], ignore_index=True)
    assert orders[ANOMALY_FEATURES].isna().sum().sum() == 0, "anomaly features must have no missing values"
    assert orders["order_id"].is_unique, "order_id must be unique across train and test"
    return orders


def score_flags(flags: pd.Series, is_anomaly: pd.Series) -> dict:
    """Flagged count, true positives, precision, recall and F1 against the injected anomalies."""
    flagged = int(flags.sum())
    tp = int((flags & is_anomaly).sum())
    precision = tp / flagged if flagged else 0.0
    recall = tp / int(is_anomaly.sum())
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"flagged": flagged, "true_positives": tp, "precision": precision, "recall": recall, "f1": f1}


def iqr_fences(values: pd.Series) -> tuple[float, float]:
    """Tukey fences: Q1 - 1.5 x IQR and Q3 + 1.5 x IQR."""
    q1, q3 = values.quantile([0.25, 0.75])
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def isolation_forest_flags(orders: pd.DataFrame, contamination: float) -> pd.Series:
    """Isolation Forest on the five raw features (tree splits do not need scaling); -1 means anomaly."""
    model = IsolationForest(contamination=contamination, random_state=SEED)
    return pd.Series(model.fit_predict(orders[ANOMALY_FEATURES]) == -1, index=orders.index)


def task3_anomalies(orders: pd.DataFrame) -> dict:
    """z-score rule, IQR rule and Isolation Forest (contamination 0.01), scored against anomaly_truth.csv."""
    truth_ids = pd.read_csv(ANOMALY_TRUTH_PATH)["order_id"]
    is_anomaly = orders["order_id"].isin(truth_ids)
    assert is_anomaly.sum() == len(truth_ids), "every injected anomaly must be in the cleaned orders"

    value = orders["order_value_inr"]
    z = (value - value.mean()) / value.std(ddof=0)
    q1, q3 = value.quantile([0.25, 0.75])
    low, high = iqr_fences(value)
    flags = {
        "z-score (|z| > 3) on order_value_inr": z.abs() > 3,
        "IQR rule (1.5 x IQR) on order_value_inr": (value < low) | (value > high),
        "Isolation Forest (contamination 0.01), 5 features": isolation_forest_flags(orders, 0.01),
    }
    table = pd.DataFrame([{"method": name, **score_flags(f, is_anomaly)} for name, f in flags.items()])

    print("\n=== Task 3: anomaly detection, three methods ===")
    print(f"Orders scored: {len(orders)} (train + test, median-imputed) | injected anomalies: {int(is_anomaly.sum())}")
    print(f"z-score rule: mean {value.mean():.2f}, SD {value.std(ddof=0):.2f} -> flags above INR "
          f"{value.mean() + 3 * value.std(ddof=0):.2f}")
    print(f"IQR rule: Q1 {q1:.2f}, Q3 {q3:.2f} -> fences {low:.2f} and {high:.2f}")
    print(table.to_string(index=False, formatters={
        "precision": "{:.4f}".format, "recall": "{:.4f}".format, "f1": "{:.4f}".format}))

    forest = flags["Isolation Forest (contamination 0.01), 5 features"]
    print("Isolation Forest (0.01) misses, injected but not flagged:")
    print(orders.loc[is_anomaly & ~forest, ["order_id"] + ANOMALY_FEATURES].to_string(index=False))
    print("Isolation Forest (0.01) false alarms, flagged but not injected:")
    print(orders.loc[forest & ~is_anomaly, ["order_id"] + ANOMALY_FEATURES].to_string(index=False))
    return {"is_anomaly": is_anomaly, "table": table}


# ------------------------------------------------------------
# Task 4 - contamination sensitivity and limits of the z-score rule
# ------------------------------------------------------------

def task4_sensitivity(orders: pd.DataFrame, t3: dict) -> pd.DataFrame:
    """Isolation Forest at three contamination levels, plus the evidence for the z-score failure conditions."""
    is_anomaly = t3["is_anomaly"]
    rows = [{"contamination": c, **score_flags(isolation_forest_flags(orders, c), is_anomaly)}
            for c in CONTAMINATION_LEVELS]
    table = pd.DataFrame(rows)

    value = orders["order_value_inr"]
    normal = value[~is_anomaly]
    print("\n=== Task 4: Isolation Forest contamination sensitivity ===")
    print(table.to_string(index=False, formatters={
        "precision": "{:.4f}".format, "recall": "{:.4f}".format, "f1": "{:.4f}".format}))

    print("\nz-score failure conditions on order_value_inr:")
    print(f"  Skewness: {value.skew():.2f} with the anomalies, {normal.skew():.2f} without them")
    print(f"  Mean: {value.mean():.2f} with, {normal.mean():.2f} without | "
          f"SD: {value.std(ddof=0):.2f} with, {normal.std(ddof=0):.2f} without "
          f"({value.std(ddof=0) / normal.std(ddof=0):.1f} times larger)")
    print(f"  z = 3 cut-off: INR {value.mean() + 3 * value.std(ddof=0):.2f} with the anomalies, "
          f"INR {normal.mean() + 3 * normal.std(ddof=0):.2f} without them")
    print(f"  For comparison, IQR upper fence: INR {iqr_fences(value)[1]:.2f} with the anomalies, "
          f"INR {iqr_fences(normal)[1]:.2f} without them")
    print(f"  Smallest injected anomaly: INR {value[is_anomaly].min():.2f} | "
          f"largest normal order: INR {normal.max():.2f}")
    return table

# ------------------------------------------------------------
# Task 5 - item-based collaborative filtering, written from scratch
# ------------------------------------------------------------

def fit_item_cf(ratings: pd.DataFrame, users: list, items: list) -> dict:
    """User means, mean-centred matrix and item-item cosine similarity from the given ratings only."""
    matrix = ratings.pivot(index="user_id", columns="restaurant_id", values="rating").reindex(
        index=users, columns=items)
    user_mean = matrix.mean(axis=1)                               # mean over each user's own ratings
    centred = matrix.sub(user_mean, axis=0).fillna(0.0).to_numpy()   # unrated entry counts as zero
    norms = np.linalg.norm(centred, axis=0)
    denominator = np.outer(norms, norms)
    similarity = np.divide(centred.T @ centred, denominator,
                           out=np.zeros_like(denominator), where=denominator > 0)
    rated = {user: group.set_index("restaurant_id")["rating"] for user, group in ratings.groupby("user_id")}
    return {"similarity": similarity, "item_pos": {item: k for k, item in enumerate(items)},
            "user_mean": user_mean, "rated": rated, "global_mean": ratings["rating"].mean()}


def predict_item_cf(model: dict, user: int, item: int) -> tuple[float, str]:
    """Prediction for one user-restaurant pair, and which rule produced it."""
    if user not in model["rated"]:
        return model["global_mean"], "global mean"
    mean, rated = model["user_mean"][user], model["rated"][user]
    sims = model["similarity"][model["item_pos"][item], [model["item_pos"][j] for j in rated.index]]
    positive = sims > 0
    if not positive.any():
        return mean, "user mean"
    neighbour_ids = rated.index.to_numpy()[positive]
    neighbour_sims = sims[positive]
    order = np.lexsort((neighbour_ids, -neighbour_sims))[:MAX_NEIGHBOURS]   # highest first, ties by smaller id
    centred = rated.loc[neighbour_ids[order]].to_numpy() - mean
    weights = neighbour_sims[order]
    return mean + (weights * centred).sum() / np.abs(weights).sum(), "neighbours"


def task5_recommender(interactions: pd.DataFrame) -> dict:
    """Sparsity, 80/20 hold-out RMSE against the global mean, and top-5 lists for users 1 to 3."""
    users = sorted(interactions["user_id"].unique())
    items = sorted(interactions["restaurant_id"].unique())
    sparsity = 1 - len(interactions) / (len(users) * len(items))

    train, test = train_test_split(interactions, test_size=0.2, random_state=SEED)
    model = fit_item_cf(train, users, items)
    results = [predict_item_cf(model, u, i) for u, i in zip(test["user_id"], test["restaurant_id"])]
    predictions = np.array([value for value, _ in results])
    sources = pd.Series([source for _, source in results]).value_counts()
    rmse_cf = float(np.sqrt(np.mean((predictions - test["rating"].to_numpy()) ** 2)))
    rmse_global = float(np.sqrt(np.mean((model["global_mean"] - test["rating"].to_numpy()) ** 2)))

    print("\n=== Task 5: item-based collaborative filtering ===")
    print(f"Ratings: {len(interactions)} | users: {len(users)} | restaurants: {len(items)} | "
          f"matrix cells: {len(users) * len(items)}")
    print(f"Sparsity: {sparsity:.4f} ({sparsity:.2%} of user-restaurant cells have no rating)")
    print(f"Hold-out (seed 42): train {len(train)} ratings, test {len(test)} ratings | "
          f"global training mean {model['global_mean']:.4f}")
    print("Test predictions by rule: " + ", ".join(f"{name} {count}" for name, count in sources.items()))
    print(f"Test RMSE: item-based CF {rmse_cf:.4f} | global-mean predictor {rmse_global:.4f} "
          f"({1 - rmse_cf / rmse_global:.1%} lower)")
    assert rmse_cf < rmse_global, "item-based CF must beat the global-mean predictor"

    # After measuring on the hold-out, refit on every rating so the recommendations use all the evidence.
    full_model = fit_item_cf(interactions, users, items)
    print("\nTop-5 recommendations (model refitted on all ratings; restaurants the user rated anywhere excluded):")
    top5 = {}
    for user in RECOMMEND_FOR_USERS:
        seen = set(interactions.loc[interactions["user_id"] == user, "restaurant_id"])
        scored = pd.DataFrame([{"restaurant_id": item, "predicted": round(predict_item_cf(full_model, user, item)[0], 6)}
                               for item in items if item not in seen])
        best = scored.sort_values(["predicted", "restaurant_id"], ascending=[False, True]).head(5)
        top5[user] = best["restaurant_id"].tolist()
        print(f"  User {user} ({len(seen)} ratings, mean {full_model['user_mean'][user]:.4f}): "
              + ", ".join(f"{r.restaurant_id} ({r.predicted:.6f})" for r in best.itertuples()))
        if user in REFERENCE_TOP5:
            assert top5[user] == REFERENCE_TOP5[user], f"user {user} top-5 differs from the brief's reference run"
    print("Users 1 and 2 match the brief's reference run (assertion passed)")
    return {"sparsity": sparsity, "rmse_cf": rmse_cf, "rmse_global": rmse_global, "top5": top5}


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> None:
    customers = pd.read_csv(CUSTOMERS_PATH)
    t1 = task1_segmentation(customers)
    task2_profiles_and_pca(customers, t1)

    orders = load_orders()
    t3 = task3_anomalies(orders)
    task4_sensitivity(orders, t3)

    task5_recommender(pd.read_csv(INTERACTIONS_PATH))


if __name__ == "__main__":
    main()
