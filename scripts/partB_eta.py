"""Part B, Stage 1 - delivery-time (ETA) regression model.

Run from the project root:
    python scripts/partB_eta_model.py

Builds the ETA model task by task (brief Part B, tasks 1 to 8).
Protocol: the test set is never used to choose anything; it only reports
final figures after every choice has been made.
"""

from pathlib import Path
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import (GridSearchCV, KFold, RandomizedSearchCV, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# ------------------------------------------------------------
# Project configuration
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (CATEGORICAL_FEATURES, DISTANCE_BAND_EDGES, DISTANCE_BAND_LABELS,  # noqa: E402
                          LEAKAGE_REGISTER, NUMERIC_FEATURES, build_features, make_preprocessor)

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
# Task 6 - tuning and experiment log
# ------------------------------------------------------------

EXPERIMENT_LOG = PROJECT_ROOT / "experiments" / "experiment_log.csv"
LOG_COLUMNS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
               "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]


def file_sha256(path: Path) -> str:
    """SHA-256 fingerprint of a file (used as data_version)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_pipeline(freq_counts: dict, model, linear: bool) -> Pipeline:
    """build_features -> impute/scale/one-hot -> model, as one object."""
    return Pipeline([("prep", make_preprocessor(freq_counts, linear=linear)), ("model", model)])


def val_rmse(pipe: Pipeline, fit_part: pd.DataFrame, val_part: pd.DataFrame) -> float:
    """Fit on the 80% fit portion of the ETA validation split, score on the 20%."""
    fitted = clone(pipe).fit(fit_part, fit_part[TARGET])
    return float(root_mean_squared_error(val_part[TARGET], fitted.predict(val_part)))


def task6_tuning_and_log(train: pd.DataFrame, test: pd.DataFrame, freq_counts: dict,
                         t1: dict, t3: dict, t4: dict, t5: dict) -> dict:
    """Grid search, random search, experiment log and ONE final test evaluation."""
    X, y = train, train[TARGET]
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    fit_part, val_part = t5["fit_part"], t5["val_part"]
    data_version = file_sha256(TRAIN_PATH)
    alphas = {name: round(float(a), 6) for name, a in t4["best"]["alpha"].items()}

    # Candidates from tasks 3-5, each scored with the same CV folds and validation split.
    candidates = [
        ("LinearRegression", LinearRegression(), True, {}),
        ("KNeighborsRegressor", KNeighborsRegressor(n_neighbors=t3["best_k"]), False,
         {"n_neighbors": t3["best_k"]}),
        ("Ridge", Ridge(alpha=alphas["Ridge"]), True, {"alpha": alphas["Ridge"]}),
        ("Lasso", Lasso(alpha=alphas["Lasso"], max_iter=20000), True, {"alpha": alphas["Lasso"]}),
        ("ElasticNet", ElasticNet(alpha=alphas["ElasticNet"], l1_ratio=0.5, max_iter=20000), True,
         {"alpha": alphas["ElasticNet"], "l1_ratio": 0.5}),
        ("RandomForestRegressor",
         RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
         False, {"n_estimators": 300, "min_samples_leaf": 5}),
        # Early stopping is NOT used inside CV: the tree count found on the
        # validation split in task 5 is fixed instead.
        ("XGBRegressor",
         XGBRegressor(n_estimators=t5["xgb_best_iteration"] + 1, learning_rate=0.05, max_depth=4,
                      random_state=SEED),
         False, {"n_estimators": t5["xgb_best_iteration"] + 1, "learning_rate": 0.05, "max_depth": 4}),
    ]

    runs = []
    for name, model, linear, params in candidates:
        pipe = make_pipeline(freq_counts, model, linear)
        mean, std = cv_rmse(pipe, X, y)
        runs.append({"model": name, "params": params, "cv_rmse_mean": mean, "cv_rmse_std": std,
                     "val_rmse": val_rmse(pipe, fit_part, val_part), "pipe": pipe,
                     "notes": "task 3-5 configuration"})

    # Exhaustive grid search: ElasticNet, alpha x l1_ratio (5 x 4 = 20 configurations).
    grid = GridSearchCV(
        make_pipeline(freq_counts, ElasticNet(max_iter=20000), linear=True),
        {"model__alpha": [0.0003, 0.001, 0.003, 0.01, 0.03],
         "model__l1_ratio": [0.1, 0.5, 0.9, 1.0]},
        cv=folds, scoring="neg_root_mean_squared_error")
    grid.fit(X, y)

    # Randomised search: XGBoost, 25 sampled configurations, fixed tree counts.
    # No row subsampling: XGBoost's subsample draws come from the C++ library's random
    # generator, which differs between Windows and Linux, so results would not reproduce.
    rand = RandomizedSearchCV(
        make_pipeline(freq_counts, XGBRegressor(random_state=SEED), linear=False),
        {"model__n_estimators": randint(100, 801),
         "model__max_depth": randint(2, 7),
         "model__learning_rate": loguniform(0.01, 0.2),
         "model__reg_lambda": loguniform(0.1, 10.0),
         "model__min_child_weight": randint(1, 11)},
        n_iter=25, cv=folds, scoring="neg_root_mean_squared_error", random_state=SEED)
    rand.fit(X, y)

    # Log the three best configurations of each search.
    for search, label in [(grid, "grid search"), (rand, "random search")]:
        res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(3)
        for _, row in res.iterrows():
            params = {k.replace("model__", ""): (round(float(v), 6) if isinstance(v, float) else int(v))
                      for k, v in row["params"].items()}
            pipe = clone(search.estimator).set_params(**row["params"])
            runs.append({"model": type(search.estimator.named_steps["model"]).__name__,
                         "params": params, "cv_rmse_mean": -row["mean_test_score"],
                         "cv_rmse_std": row["std_test_score"],
                         "val_rmse": val_rmse(pipe, fit_part, val_part), "pipe": pipe,
                         "notes": f"{label} rank {int(row['rank_test_score'])} of {len(search.cv_results_['params'])}"})

    # Choose by mean CV RMSE (training data only), then evaluate on test ONCE.
    best = min(runs, key=lambda r: r["cv_rmse_mean"])
    final_pipe = clone(best["pipe"]).fit(X, y)
    pred = final_pipe.predict(test)
    test_rmse = float(root_mean_squared_error(test[TARGET], pred))
    test_mae = float(mean_absolute_error(test[TARGET], pred))
    test_r2 = float(r2_score(test[TARGET], pred))

    rows = []
    for i, run in enumerate(runs, start=1):
        rows.append({"run_id": f"R{i:02d}", "model": run["model"], "data_version": data_version,
                     "params_json": json.dumps(run["params"], sort_keys=True),
                     "cv_rmse_mean": round(run["cv_rmse_mean"], 4),
                     "cv_rmse_std": round(run["cv_rmse_std"], 4),
                     "val_rmse": round(run["val_rmse"], 4),
                     "test_rmse": "", "test_mae": "", "test_r2": "", "notes": run["notes"]})
    rows.append({"run_id": "FINAL", "model": best["model"], "data_version": data_version,
                 "params_json": json.dumps(best["params"], sort_keys=True),
                 "cv_rmse_mean": round(best["cv_rmse_mean"], 4),
                 "cv_rmse_std": round(best["cv_rmse_std"], 4),
                 "val_rmse": round(best["val_rmse"], 4),
                 "test_rmse": round(test_rmse, 4), "test_mae": round(test_mae, 4),
                 "test_r2": round(test_r2, 4),
                 "notes": "lowest mean CV RMSE; val_rmse before refit; refit on full training set; test used once"})
    log = pd.DataFrame(rows, columns=LOG_COLUMNS)
    EXPERIMENT_LOG.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(EXPERIMENT_LOG, index=False, lineterminator="\n")

    print("\n=== Task 6: tuning and experiment log ===")
    print(f"data_version (SHA-256 of data/train.csv): {data_version}")
    print(f"Grid search   : ElasticNet, {len(grid.cv_results_['params'])} configurations "
          f"(alpha x l1_ratio), best {grid.best_params_}")
    print(f"Random search : XGBoost, {len(rand.cv_results_['params'])} sampled configurations, "
          f"best CV RMSE {-rand.best_score_:.4f}")
    print(f"\nExperiment log written: experiments/experiment_log.csv ({len(log)} rows)")
    print(log[["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse",
               "test_rmse", "test_mae", "test_r2"]].to_string(index=False))
    print(f"\nChosen model (lowest mean CV RMSE): {best['model']} {json.dumps(best['params'])}")
    print(f"FINAL test RMSE {test_rmse:.4f} | MAE {test_mae:.4f} | R2 {test_r2:.4f}")
    reduction = 1 - test_rmse / t1["baseline_rmse"]
    print(f"Baseline test RMSE {t1['baseline_rmse']:.4f} -> reduction {reduction:.1%} "
          f"(target 30%): {'MET' if reduction >= IMPROVEMENT_TARGET else 'NOT MET'}")

    return {"final_pipe": final_pipe, "best": best, "test_rmse": test_rmse,
            "test_pred": pred, "log": log}

# ------------------------------------------------------------
# Task 7 - residual and segment analysis (test set, final model only)
# ------------------------------------------------------------

def segment_table(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    """Orders, RMSE, residual mean and residual SD for each value of one column."""
    rows = []
    for value, part in frame.groupby(by, observed=True):
        rows.append({by: value, "orders": len(part),
                     "rmse": float(np.sqrt((part["residual"] ** 2).mean())),
                     "residual_mean": float(part["residual"].mean()),
                     "residual_sd": float(part["residual"].std())})
    return pd.DataFrame(rows)


def task7_error_analysis(test: pd.DataFrame, t6: dict) -> dict:
    """Where is the final model reliable, and where is it not?"""
    frame = test[["city", "distance_km", TARGET]].copy()
    frame["predicted"] = t6["test_pred"]
    frame["residual"] = frame[TARGET] - frame["predicted"]   # actual - predicted
    # Same band edges as the distance_band feature; missing distance gets no band.
    frame["band"] = pd.cut(frame["distance_km"], bins=DISTANCE_BAND_EDGES,
                           labels=DISTANCE_BAND_LABELS, right=False)

    by_city = segment_table(frame, "city").sort_values("rmse", ascending=False)
    by_city["missing_distance"] = by_city["city"].map(
        frame.groupby("city")["distance_km"].apply(lambda d: int(d.isna().sum())))
    by_band = segment_table(frame.dropna(subset=["band"]), "band")
    missing = frame[frame["distance_km"].isna()]
    missing_row = {"orders": len(missing),
                   "rmse": float(np.sqrt((missing["residual"] ** 2).mean())),
                   "residual_sd": float(missing["residual"].std())}

    print("\n=== Task 7: residual and segment analysis (test set) ===")
    print(f"Residual (actual - predicted): mean {frame['residual'].mean():+.4f} | "
          f"SD {frame['residual'].std():.4f} minutes over {len(frame)} orders")
    print(f"Typically off by about {t6['test_rmse']:.1f} minutes (RMSE); "
          f"half of orders within {frame['residual'].abs().median():.1f} minutes")
    print("\nBy city:")
    print(by_city.round(4).to_string(index=False))
    print("\nBy distance band (short < 2 km, medium 2 to < 5 km, long >= 5 km):")
    print(by_band.round(4).to_string(index=False))
    print(f"\nMissing distance (no band): {missing_row['orders']} orders | "
          f"RMSE {missing_row['rmse']:.4f} | residual SD {missing_row['residual_sd']:.4f}")

    widens = by_band["residual_sd"].is_monotonic_increasing
    print("Error spread " + ("widens" if widens else "does not widen steadily")
          + " with distance (residual SD short -> medium -> long: "
          + ", ".join(f"{v:.2f}" for v in by_band["residual_sd"]) + ")")

    segments = ([(f"city {r['city']}", r["rmse"]) for _, r in by_city.iterrows()]
                + [(f"{r['band']} distance", r["rmse"]) for _, r in by_band.iterrows()]
                + [("missing distance", missing_row["rmse"])])
    worst = max(segments, key=lambda item: item[1])
    print(f"Least reliable segment: {worst[0]} (RMSE {worst[1]:.2f} minutes)")

    return {"by_city": by_city, "by_band": by_band, "missing": missing_row, "worst": worst}


# ------------------------------------------------------------
# Task 8 - save the final pipeline
# ------------------------------------------------------------

MODEL_PATH = PROJECT_ROOT / "models" / "eta_pipeline.joblib"
MAX_MODEL_MB = 25


def task8_save_pipeline(t6: dict) -> dict:
    """Save, fingerprint, reload and smoke-test the final pipeline."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(t6["final_pipe"], MODEL_PATH, compress=3)
    size_mb = MODEL_PATH.stat().st_size / 1024 ** 2
    sha = file_sha256(MODEL_PATH)

    # Reload from disk and predict five raw rows read fresh from data/test.csv.
    loaded = joblib.load(MODEL_PATH)
    five = pd.read_csv(TEST_PATH).head(5)
    reloaded_pred = loaded.predict(five)
    same = np.allclose(reloaded_pred, t6["final_pipe"].predict(five))

    print("\n=== Task 8: saved pipeline ===")
    print("File   : models/eta_pipeline.joblib")
    print(f"Size   : {size_mb:.4f} MB (limit {MAX_MODEL_MB} MB) -> "
          + ("OK" if size_mb < MAX_MODEL_MB else "TOO LARGE"))
    print(f"SHA-256: {sha}")
    print("Reloaded pipeline, predictions for the first 5 rows of data/test.csv:")
    for order_id, actual, pred in zip(five["order_id"], five[TARGET], reloaded_pred):
        print(f"  {order_id}: predicted {pred:6.2f} min | actual {actual:5.1f} min")
    print(f"Reloaded predictions identical to the in-memory model: {same}")
    print("Security: a joblib file can run code when loaded. Never load a model file "
          "from an untrusted source.")
    assert size_mb < MAX_MODEL_MB and same

    return {"size_mb": size_mb, "sha256": sha}

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> None:
    train, test = load_split()
    t1 = task1_framing_and_baseline(train, test)
    features = task2_features_and_leakage(train)
    freq_counts = features["freq_counts"]
    t3 = task3_linear_and_knn(train, features["freq_counts"])
    t4 = task4_regularisation(train, features["freq_counts"])
    t5 = task5_tree_ensembles(train, features["freq_counts"])
    t6 = task6_tuning_and_log(train, test, freq_counts, t1,t3, t4, t5)
    task7_error_analysis(test, t6)
    task8_save_pipeline(t6)

if __name__ == "__main__":
    main()