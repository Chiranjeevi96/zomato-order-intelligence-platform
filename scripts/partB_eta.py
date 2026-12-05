"""Part B, Stage 1 - delivery-time (ETA) regression model.

Run from the project root:
    python scripts/partB_eta_model.py

Builds the ETA model task by task (brief Part B, tasks 1 to 8).
Protocol: the test set is never used to choose anything; it only reports
final figures after every choice has been made.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, ElasticNet, Lasso, Ridge
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# ------------------------------------------------------------
# Project configuration
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (CATEGORICAL_FEATURES, LEAKAGE_REGISTER, NUMERIC_FEATURES,  # noqa: E402
                          build_features, make_preprocessor)

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

SEED = 42
TARGET = "delivery_time_min"
IMPROVEMENT_TARGET = 0.30  # final model must cut test RMSE by at least 30 percent


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the Part A train and test files (missing values still present)."""
    train = pd.read_csv(TRAIN_PATH, parse_dates=["order_ts"])
    test = pd.read_csv(TEST_PATH, parse_dates=["order_ts"])
    return train, test


# ------------------------------------------------------------
# Task 1 - problem framing and baseline
# ------------------------------------------------------------

def task1_framing_and_baseline(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Mean-prediction baseline and the 30 percent success target."""
    # The baseline value is learned from the training set only.
    baseline_value = train[TARGET].mean()

    # Test RMSE of the baseline: a reporting figure, never used for any choice.
    baseline_predictions = np.full(len(test), baseline_value)
    baseline_rmse = root_mean_squared_error(test[TARGET], baseline_predictions)
    target_rmse = baseline_rmse * (1 - IMPROVEMENT_TARGET)

    print("\n=== Task 1: problem framing and baseline ===")
    print(f"Target column      : {TARGET} (minutes)")
    print("Problem type       : supervised regression")
    print("Success metric     : RMSE in minutes (lower is better)")
    print(f"Training rows      : {len(train)} | test rows: {len(test)}")
    print(f"Baseline prediction: training mean = {baseline_value:.4f} minutes for every order")
    print(f"Baseline test RMSE : {baseline_rmse:.4f} minutes")
    print(f"Success criterion  : final test RMSE <= {target_rmse:.4f} minutes "
          f"(at least {IMPROVEMENT_TARGET:.0%} below the baseline)")

    return {
        "baseline_value": baseline_value,
        "baseline_rmse": baseline_rmse,
        "target_rmse": target_rmse,
    }

# ------------------------------------------------------------
# Task 2 - features, preprocessing pipeline and leakage register
# ------------------------------------------------------------

def task2_features_and_leakage(train: pd.DataFrame) -> dict:
    """Training-set frequency counts, rank check and the leakage register."""
    # Counts per restaurant from the whole training set. No target is involved,
    # so computing them once on the training set is acceptable (brief, task 2).
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    # Linear-family preprocessing fitted on the training set only.
    preprocessor = make_preprocessor(freq_counts, linear=True)
    X = preprocessor.fit_transform(train)
    feature_names = preprocessor.named_steps["columns"].get_feature_names_out()

    # Rank check: intercept column + design matrix must have full column rank.
    with_intercept = np.column_stack([np.ones(len(X)), X])
    rank = int(np.linalg.matrix_rank(with_intercept))
    n_columns = X.shape[1] + 1

    print("\n=== Task 2: features, pipeline and leakage register ===")
    print(f"Restaurants with a training count: {len(freq_counts)}")
    print(f"Numeric features ({len(NUMERIC_FEATURES)}): {NUMERIC_FEATURES}")
    print(f"Categorical features ({len(CATEGORICAL_FEATURES)}): {CATEGORICAL_FEATURES}")
    print(f"Design matrix after one-hot (drop='first'): {X.shape[0]} rows x {X.shape[1]} columns")
    print(f"Rank with intercept: {rank} | columns + 1: {n_columns} -> "
          + ("full column rank" if rank == n_columns else "RANK-DEFICIENT"))
    assert rank == n_columns, "Linear design matrix is rank-deficient."

    sample = build_features(train.head(3), freq_counts)
    sample_columns = ["hour", "is_peak", "hour_sin", "hour_cos", "restaurant_freq", "distance_km",
                      "weather", "distance_x_rain", "distance_band", "avg_prep_min"]
    print("\nSample of built features (first 3 training orders):")
    print(sample[sample_columns].round(3).to_string(index=False))

    print("\nLeakage register (orders.csv columns not used as features):")
    for column, reason in LEAKAGE_REGISTER.items():
        print(f"  {column:18s} {reason}")

    return {
        "freq_counts": freq_counts,
        "feature_names": list(feature_names),
        "rank": rank,
        "n_columns": n_columns,
    }
# ------------------------------------------------------------
# Task 3 - linear regression and k-nearest neighbours
# ------------------------------------------------------------

def cv_rmse(model, X: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
    """Mean and SD of RMSE over 5 shuffled folds of the TRAINING set only."""
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = -cross_val_score(model, X, y, cv=folds, scoring="neg_root_mean_squared_error")
    return float(scores.mean()), float(scores.std())


def task3_linear_and_knn(train: pd.DataFrame, freq_counts: dict) -> dict:
    """Linear regression, kNN with k chosen by CV, and the largest linear coefficients."""
    X, y = train, train[TARGET]

    # Linear regression: drop='first' one-hot, numeric features standardised.
    linear = Pipeline([
        ("prep", make_preprocessor(freq_counts, linear=True)),
        ("model", LinearRegression()),
    ])
    lin_mean, lin_std = cv_rmse(linear, X, y)

    # kNN: distances only make sense when features are on the same scale,
    # which the StandardScaler inside the preprocessor guarantees.
    k_rows = []
    for k in range(3, 32, 2):
        knn = Pipeline([
            ("prep", make_preprocessor(freq_counts, linear=False)),
            ("model", KNeighborsRegressor(n_neighbors=k)),
        ])
        mean, std = cv_rmse(knn, X, y)
        k_rows.append({"k": k, "cv_rmse_mean": mean, "cv_rmse_std": std})
    k_table = pd.DataFrame(k_rows)
    best = k_table.loc[k_table["cv_rmse_mean"].idxmin()]

    print("\n=== Task 3: linear regression and k-nearest neighbours ===")
    print("5-fold CV on the training set (shuffle=True, random_state=42)")
    print(f"Linear regression CV RMSE: {lin_mean:.4f} (+/- {lin_std:.4f}) minutes")
    print("\nkNN mean CV RMSE per k:")
    print(k_table.round(4).to_string(index=False))
    print(f"Chosen k = {int(best['k'])} (lowest mean CV RMSE {best['cv_rmse_mean']:.4f} minutes)")

    # Coefficients of the linear model fitted on the full training set.
    linear.fit(X, y)
    prep = linear.named_steps["prep"].named_steps["columns"]
    names = prep.get_feature_names_out()
    coefs = pd.Series(linear.named_steps["model"].coef_, index=names)
    top3 = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)

    # Numeric features were standardised, so their coefficient is minutes per
    # one standard deviation; dividing by the SD gives minutes per raw unit.
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    sd = pd.Series(scaler.scale_, index=[f"num__{c}" for c in NUMERIC_FEATURES])

    print(f"\nLinear intercept: {linear.named_steps['model'].intercept_:.4f} minutes")
    print("Three largest linear coefficients by absolute value:")
    for name, value in top3.items():
        if name in sd.index:
            print(f"  {name:28s} {value:+8.4f} min per 1 SD "
                  f"(1 SD = {sd[name]:.3f}; {value / sd[name]:+.4f} min per unit)")
        else:
            print(f"  {name:28s} {value:+8.4f} min vs the baseline (dropped) category")

    return {"linear_cv_rmse": lin_mean, "k_table": k_table, "best_k": int(best["k"]),
            "knn_cv_rmse": float(best["cv_rmse_mean"]), "top3": top3}

# ------------------------------------------------------------
# Task 4 - regularisation: Ridge, Lasso and ElasticNet
# ------------------------------------------------------------

ALPHA_GRID = np.logspace(-4, 3, 15)  # 15 values from 0.0001 to 1000, evenly spaced on a log scale


def task4_regularisation(train: pd.DataFrame, freq_counts: dict) -> dict:
    """Choose each model's penalty strength (alpha) by 5-fold CV on the training set."""
    X, y = train, train[TARGET]
    families = {
        "Ridge": lambda a: Ridge(alpha=a),
        "Lasso": lambda a: Lasso(alpha=a, max_iter=20000),
        "ElasticNet": lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20000),
    }

    rows = []
    for family, make_model in families.items():
        for alpha in ALPHA_GRID:
            pipe = Pipeline([
                ("prep", make_preprocessor(freq_counts, linear=True)),
                ("model", make_model(alpha)),
            ])
            mean, _ = cv_rmse(pipe, X, y)
            rows.append({"model": family, "alpha": alpha, "cv_rmse_mean": mean})
    grid = pd.DataFrame(rows)
    table = grid.pivot(index="alpha", columns="model", values="cv_rmse_mean")[list(families)]
    best = grid.loc[grid.groupby("model")["cv_rmse_mean"].idxmin()].set_index("model").loc[list(families)]

    print("\n=== Task 4: regularisation (Ridge, Lasso, ElasticNet) ===")
    print("Mean 5-fold CV RMSE (minutes) per alpha; ElasticNet uses l1_ratio=0.5")
    print(table.round(4).to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nChosen penalty strength (lowest mean CV RMSE):")
    for family, row in best.iterrows():
        print(f"  {family:10s} alpha = {row['alpha']:g}  CV RMSE = {row['cv_rmse_mean']:.4f}")

    # Refit each chosen model on the full training set and count zero coefficients.
    print("\nCoefficients set exactly to zero (refit on the full training set):")
    zeroed = {}
    for family, row in best.iterrows():
        pipe = Pipeline([
            ("prep", make_preprocessor(freq_counts, linear=True)),
            ("model", families[family](row["alpha"])),
        ])
        pipe.fit(X, y)
        names = pipe.named_steps["prep"].named_steps["columns"].get_feature_names_out()
        coefs = pd.Series(pipe.named_steps["model"].coef_, index=names)
        zeroed[family] = list(coefs[coefs == 0].index)
        print(f"  {family:10s} {len(zeroed[family])} of {len(coefs)}: {zeroed[family]}")

    return {"grid": grid, "best": best, "zeroed": zeroed}

# ------------------------------------------------------------
# Task 5 - tree ensembles: random forest and XGBoost
# ------------------------------------------------------------

def make_validation_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ONE ETA validation split (80/20, seed 42), reused for every val_rmse,
    the random-forest comparison and XGBoost early stopping."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


def task5_tree_ensembles(train: pd.DataFrame, freq_counts: dict) -> dict:
    """Random forest (OOB vs validation R2) and XGBoost with early stopping."""
    fit_part, val_part = make_validation_split(train)
    y_fit, y_val = fit_part[TARGET], val_part[TARGET]

    # Tree models keep every dummy (linear=False); the preprocessor is fitted
    # on the 80% fit portion only, then applied unchanged to the 20% validation part.
    prep = make_preprocessor(freq_counts, linear=False)
    X_fit = prep.fit_transform(fit_part)
    X_val = prep.transform(val_part)
    names = [n.split("__", 1)[1] for n in prep.named_steps["columns"].get_feature_names_out()]

    # Random forest with out-of-bag scoring: each tree is scored on the rows
    # left out of its bootstrap sample, a free "inner" validation estimate.
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, oob_score=True,
                               n_jobs=-1, random_state=SEED)
    rf.fit(X_fit, y_fit)
    rf_val_pred = rf.predict(X_val)

    # XGBoost: up to 2000 trees, stops when validation RMSE has not improved for 50 rounds.
    xgb = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4,
                       early_stopping_rounds=50, eval_metric="rmse", random_state=SEED)
    xgb.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    xgb_val_pred = xgb.predict(X_val)

    print("\n=== Task 5: tree ensembles (random forest and XGBoost) ===")
    print(f"ETA validation split: {len(fit_part)} fit rows / {len(val_part)} validation rows "
          f"(test_size=0.2, random_state={SEED})")
    print(f"Random forest  OOB R2        : {rf.oob_score_:.4f}")
    print(f"Random forest  validation R2 : {r2_score(y_val, rf_val_pred):.4f}")
    print(f"Random forest  validation RMSE: {root_mean_squared_error(y_val, rf_val_pred):.4f} minutes")
    print(f"XGBoost best iteration       : {xgb.best_iteration} (of up to 2000; early stopping 50 rounds)")
    print(f"XGBoost validation R2        : {r2_score(y_val, xgb_val_pred):.4f}")
    print(f"XGBoost validation RMSE      : {root_mean_squared_error(y_val, xgb_val_pred):.4f} minutes")

    # Two importance rankings for the random forest.
    impurity = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
    perm = permutation_importance(rf, X_val, y_val, n_repeats=5, random_state=SEED,
                                  scoring="neg_root_mean_squared_error", n_jobs=-1)
    permutation = pd.Series(perm.importances_mean, index=names).sort_values(ascending=False)

    top5 = pd.DataFrame({
        "rank": range(1, 6),
        "impurity_feature": impurity.index[:5],
        "impurity": impurity.values[:5].round(4),
        "permutation_feature": permutation.index[:5],
        "rmse_increase_min": permutation.values[:5].round(4),
    })
    print("\nTop 5 random-forest features (impurity on the fit data; permutation on validation):")
    print(top5.to_string(index=False))

    return {"fit_part": fit_part, "val_part": val_part,
            "rf_oob_r2": rf.oob_score_, "xgb_best_iteration": xgb.best_iteration,
            "impurity": impurity, "permutation": permutation}

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> None:
    train, test = load_split()
    task1_framing_and_baseline(train, test)
    features = task2_features_and_leakage(train)
    task3_linear_and_knn(train, features["freq_counts"])
    task4_regularisation(train, features["freq_counts"])
    task5_tree_ensembles(train, features["freq_counts"])

if __name__ == "__main__":
    main()