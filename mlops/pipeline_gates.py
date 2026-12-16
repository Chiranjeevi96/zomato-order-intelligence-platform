"""Part E task 3 - three release gates. Exit status 0 only if every check passes.

Run from the project root:
    python mlops/pipeline_gates.py                          # the real training data
    python mlops/pipeline_gates.py --constant-column items  # a copy with one column set to one value
(a) data-quality gate on data/train.csv (or the altered copy), (b) model gate on data/test.csv,
(c) output gate on the predictions for data/test.csv.
"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, root_mean_squared_error  # noqa: E402

from app.serving import load_models  # noqa: E402
from src.features import NUMERIC_FEATURES  # noqa: E402

TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"

# Expected width after the pipeline: 13 numeric columns plus one-hot columns with the first level
# dropped: city 5-1, weather 3-1, payment_mode 4-1, cuisine 6-1, distance_band 3-1.
CATEGORY_LEVELS = {"city": 5, "weather": 3, "payment_mode": 4, "cuisine": 6, "distance_band": 3}
EXPECTED_FEATURES = len(NUMERIC_FEATURES) + sum(n - 1 for n in CATEGORY_LEVELS.values())
MIN_MINORITY_SHARE = 0.05       # cancellations are a naturally rare event; see the report
ETA_IMPROVEMENT = 0.30          # test RMSE at least 30% below the mean baseline
PR_AUC_FACTOR = 2.0             # PR-AUC at least twice the positive rate


def check(results: list, gate: str, name: str, passed: bool, detail: str) -> None:
    results.append({"gate": gate, "check": name, "passed": bool(passed), "detail": detail})


def data_quality_gate(models: dict, train: pd.DataFrame, results: list) -> None:
    gate = "(a) data quality"
    matrix = models["eta"][:-1].transform(train)          # build_features, impute, scale, one-hot
    names = models["eta"].named_steps["prep"].named_steps["columns"].get_feature_names_out()
    missing = int(np.isnan(matrix).sum())
    check(results, gate, "no missing values after the pipeline", missing == 0, f"{missing} missing cells")
    check(results, gate, "exact feature count", matrix.shape[1] == EXPECTED_FEATURES,
          f"{matrix.shape[1]} columns, expected {EXPECTED_FEATURES}")
    values = sorted(int(v) for v in pd.unique(train["cancelled"].dropna()))
    check(results, gate, "binary cancelled target", values == [0, 1], f"values {values}")
    constant_cols = [i for i in range(matrix.shape[1]) if np.ptp(matrix[:, i]) == 0]
    detail = "none" if not constant_cols else "constant: " + ", ".join(names[i] for i in constant_cols)
    check(results, gate, "no constant feature", not constant_cols, detail)
    share = float(train["cancelled"].mean())
    check(results, gate, f"minority-class share >= {MIN_MINORITY_SHARE:.0%}", share >= MIN_MINORITY_SHARE,
          f"cancelled share {share:.4f}")


def model_gate(models: dict, train: pd.DataFrame, test: pd.DataFrame, results: list) -> tuple:
    gate = "(b) model"
    eta_pred = models["eta"].predict(test)
    rmse = root_mean_squared_error(test["delivery_time_min"], eta_pred)
    baseline = root_mean_squared_error(test["delivery_time_min"],
                                       np.full(len(test), train["delivery_time_min"].mean()))
    check(results, gate, "ETA test RMSE at least 30% below baseline", rmse <= (1 - ETA_IMPROVEMENT) * baseline,
          f"RMSE {rmse:.4f} vs baseline {baseline:.4f} ({1 - rmse / baseline:.1%} lower)")
    proba = models["cancel"].predict_proba(test)[:, 1]
    rate = float(test["cancelled"].mean())
    pr_auc = average_precision_score(test["cancelled"], proba)
    check(results, gate, "cancellation PR-AUC at least twice the positive rate", pr_auc >= PR_AUC_FACTOR * rate,
          f"PR-AUC {pr_auc:.4f} vs 2 x {rate:.4f} = {PR_AUC_FACTOR * rate:.4f}")
    nan = int(np.isnan(proba).sum())
    check(results, gate, "no NaN in predicted probabilities", nan == 0, f"{nan} NaN of {len(proba)}")
    return eta_pred, proba


def output_gate(models: dict, eta_pred: np.ndarray, proba: np.ndarray, results: list) -> None:
    gate = "(c) output"
    labels = (proba >= models["threshold"]).astype(int)
    values = sorted(set(labels.tolist()))
    check(results, gate, "cancellation labels only 0 or 1", set(values) <= {0, 1}, f"values {values}")
    check(results, gate, "ETA predictions all positive", bool((eta_pred > 0).all()),
          f"minimum {eta_pred.min():.4f} minutes over {len(eta_pred)} orders")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--constant-column", help="feed a copy of train.csv with this column set to one value")
    args = parser.parse_args()

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    source = "data/train.csv"
    candidate = train
    if args.constant_column:
        candidate = train.copy()
        value = candidate[args.constant_column].iloc[0]
        candidate[args.constant_column] = value
        value = value.item() if hasattr(value, "item") else value
        source = f"copy of data/train.csv with {args.constant_column} set to {value}"

    models = load_models()
    results = []
    print(f"=== Task 3: release gates | data-quality input: {source} ===\n")
    data_quality_gate(models, candidate, results)
    eta_pred, proba = model_gate(models, train, test, results)
    output_gate(models, eta_pred, proba, results)

    print("| Gate | Check | Result | Detail |")
    print("| --- | --- | --- | --- |")
    for r in results:
        print(f"| {r['gate']} | {r['check']} | {'PASS' if r['passed'] else 'FAIL'} | {r['detail']} |")
    failed = [r for r in results if not r["passed"]]
    for gate in ["(a) data quality", "(b) model", "(c) output"]:
        status = "FAIL" if any(r["gate"] == gate for r in failed) else "PASS"
        print(f"{gate} gate: {status}")
    if failed:
        print("\nRELEASE BLOCKED. Reasons: " + "; ".join(f"{r['check']} ({r['detail']})" for r in failed))
        return 1
    print("\nALL GATES PASSED: release allowed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
