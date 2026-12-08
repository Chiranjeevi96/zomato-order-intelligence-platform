"""Part B, Stage 2 - cancellation-risk classifier for a rare event.

Run from the project root:
    python scripts/partB_cancel.py

Builds the cancellation model task by task (brief Part B, tasks 9 to 16).
Protocol: the test set is never used to choose anything; it only reports
final figures after every choice has been made.
"""

from pathlib import Path
import hashlib
import json
import sys
import re

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, roc_auc_score, 
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
MODELS_DIR = PROJECT_ROOT / "models"

from src.features import NUMERIC_FEATURES, build_features, make_preprocessor # noqa: E402

SEED = 42
TARGET = "cancelled"    # positive class: 1 = the order was cancelled
COST_FN = 120           # INR: cancellation not flagged (wasted rider dispatch)
COST_FP = 15            # INR: flag on an order that would have completed (confirmation call)


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the Part A train and test files (missing values still present)."""
    train = pd.read_csv(TRAIN_PATH, parse_dates=["order_ts"])
    test = pd.read_csv(TEST_PATH, parse_dates=["order_ts"])
    return train, test


# ------------------------------------------------------------
# Task 9 - framing and imbalance diagnostics
# ------------------------------------------------------------

def task9_framing(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Class counts, the 'never cancelled' accuracy and the no-skill PR-AUC."""
    counts = pd.DataFrame({
        "split": ["train", "test"],
        "orders": [len(train), len(test)],
        "cancelled (1)": [int(train[TARGET].sum()), int(test[TARGET].sum())],
        "completed (0)": [int((train[TARGET] == 0).sum()), int((test[TARGET] == 0).sum())],
        "positive_rate": [train[TARGET].mean(), test[TARGET].mean()],
    })

    # A classifier that always says "not cancelled".
    never = np.zeros(len(test), dtype=int)
    dummy_accuracy = accuracy_score(test[TARGET], never)

    # No-skill classifier: the same score for every order. Its PR-AUC (average
    # precision) equals the positive rate; computed here to confirm.
    positive_rate = test[TARGET].mean()
    no_skill_pr_auc = average_precision_score(test[TARGET], np.full(len(test), positive_rate))

    print("\n=== Task 9: framing and imbalance diagnostics ===")
    print("Positive class: cancelled = 1 (order was cancelled)")
    print(f"Business costs: missed cancellation (FN) INR {COST_FN}; "
          f"unnecessary confirmation call (FP) INR {COST_FP}")
    print(counts.round(4).to_string(index=False))
    print(f"\n'Never cancelled' classifier, test accuracy : {dummy_accuracy:.4f}  "
          f"(finds 0 of {int(test[TARGET].sum())} cancellations)")
    print(f"No-skill PR-AUC on test (= positive rate)   : {no_skill_pr_auc:.4f}  "
          f"(positive rate {positive_rate:.4f})")
    print("No-skill ROC-AUC is 0.5 for any class balance")

    return {"dummy_accuracy": dummy_accuracy, "no_skill_pr_auc": no_skill_pr_auc,
            "positive_rate": positive_rate}

# ------------------------------------------------------------
# Task 10 - leakage audit with evidence
# ------------------------------------------------------------

LEAKY_COLUMNS = ("refund_issued", "delivery_time_min")

# Stage 2 leakage register: orders.csv columns not used to predict cancellation, and why.
LEAKAGE_REGISTER_CANCEL = {
    "cancelled": "The target itself.",
    "refund_issued": "Recorded after a cancellation or a problem; a refund almost always follows a cancellation.",
    "delivery_time_min": "Only known after delivery; a cancelled order has no real delivery, so the value describes the outcome.",
    "prep_time_min": ("Excluded (decision B, as Stage 1): actual kitchen time is only known after cooking; "
                      "the restaurant's avg_prep_min is used instead."),
    "rider_load": ("KEPT (decision B, as Stage 1): the risk score is computed when a rider is assigned, "
                   "before dispatch, so the rider's load is known and a flagged order can still be confirmed."),
    "order_id": "Identifier with no meaning.",
    "customer_id": "Identifier; the model would memorise customers.",
    "restaurant_id": "Raw id not used; replaced by restaurant_freq.",
    "order_ts": "Raw timestamp not used; replaced by hour_sin, hour_cos and is_peak.",
}


def task10_leakage_audit(train: pd.DataFrame, test: pd.DataFrame, freq_counts: dict) -> dict:
    """Train plain logistic regression WITH two leaky columns once, to show the fake success."""
    y_train, y_test = train[TARGET], test[TARGET]

    leaky = Pipeline([
        ("prep", make_preprocessor(freq_counts, linear=True, extra_numeric=LEAKY_COLUMNS)),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    leaky.fit(train, y_train)
    leaky_auc = roc_auc_score(y_test, leaky.predict_proba(test)[:, 1])

    # The same model on the leakage-free feature set, for contrast (reporting figure only).
    clean = Pipeline([
        ("prep", make_preprocessor(freq_counts, linear=True)),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    clean.fit(train, y_train)
    clean_auc = roc_auc_score(y_test, clean.predict_proba(test)[:, 1])

    print("\n=== Task 10: leakage audit with evidence ===")
    print(f"Logistic regression WITH {list(LEAKY_COLUMNS)}: test ROC-AUC {leaky_auc:.4f}  (reporting figure)")
    print(f"Logistic regression, leakage-free features      : test ROC-AUC {clean_auc:.4f}  (reporting figure)")
    print("Why the leaky score is fake, by class (training set):")
    print(train.groupby(TARGET)[list(LEAKY_COLUMNS)].mean().round(3).to_string())
    print("\nThe two columns are removed; every later task uses the leakage-free feature set.")
    print("\nLeakage register (Stage 2):")
    for column, reason in LEAKAGE_REGISTER_CANCEL.items():
        print(f"  {column:18s} {reason}")

    return {"leaky_auc": leaky_auc, "clean_auc": clean_auc}

# ------------------------------------------------------------
# Task 11 - logistic regression, by-hand metric check, class weights
# ------------------------------------------------------------

def make_logistic(freq_counts: dict, class_weight=None) -> Pipeline:
    """Leakage-free preprocessing (drop='first') + logistic regression."""
    return Pipeline([
        ("prep", make_preprocessor(freq_counts, linear=True)),
        ("model", LogisticRegression(max_iter=1000, class_weight=class_weight)),
    ])


def report_at_threshold(name: str, y_true: pd.Series, proba: np.ndarray, threshold: float = 0.5) -> dict:
    """Confusion matrix and metrics at one threshold, with a by-hand check against sklearn."""
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # By hand, straight from the four confusion-matrix cells.
    precision_hand = tp / (tp + fp) if (tp + fp) else 0.0
    recall_hand = tp / (tp + fn) if (tp + fn) else 0.0
    f1_hand = (2 * precision_hand * recall_hand / (precision_hand + recall_hand)
               if (precision_hand + recall_hand) else 0.0)

    precision_lib = precision_score(y_true, y_pred, zero_division=0)
    recall_lib = recall_score(y_true, y_pred, zero_division=0)
    f1_lib = f1_score(y_true, y_pred, zero_division=0)
    assert abs(precision_hand - precision_lib) < 1e-12, "precision mismatch"
    assert abs(recall_hand - recall_lib) < 1e-12, "recall mismatch"
    assert abs(f1_hand - f1_lib) < 1e-12, "F1 mismatch"

    print(f"\n{name} (test set, threshold {threshold})")
    print("  Confusion matrix      predicted 0  predicted 1")
    print(f"    actual 0 (completed) {tn:11d}  {fp:11d}")
    print(f"    actual 1 (cancelled) {fn:11d}  {tp:11d}")
    print(f"  Precision = TP/(TP+FP) = {tp}/{tp + fp} = {precision_hand:.4f} | sklearn {precision_lib:.4f}")
    print(f"  Recall    = TP/(TP+FN) = {tp}/{tp + fn} = {recall_hand:.4f} | sklearn {recall_lib:.4f}")
    print(f"  F1        = 2PR/(P+R)            = {f1_hand:.4f} | sklearn {f1_lib:.4f}")
    print("  By-hand precision, recall and F1 equal the library values: assertions passed")
    print(f"  PR-AUC {average_precision_score(y_true, proba):.4f} | ROC-AUC {roc_auc_score(y_true, proba):.4f}")

    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": precision_hand, "recall": recall_hand, "f1": f1_hand}


def task11_logistic(train: pd.DataFrame, test: pd.DataFrame, freq_counts: dict) -> dict:
    """Default logistic regression, then class weights inversely proportional to class frequency."""
    y_train, y_test = train[TARGET], test[TARGET]

    default = make_logistic(freq_counts).fit(train, y_train)
    default_proba = default.predict_proba(test)[:, 1]

    print("\n=== Task 11: logistic regression ===")
    print("Five test orders (default model, threshold 0.5):")
    five = test.head(5)
    for order_id, actual, proba in zip(five["order_id"], five[TARGET], default_proba[:5]):
        print(f"  {order_id}: P(cancel) = {proba:.4f} -> predicted class {int(proba >= 0.5)} | actual {actual}")

    default_metrics = report_at_threshold("Default logistic regression", y_test, default_proba)

    # class_weight='balanced' gives each class the weight n_samples / (2 * class_count),
    # so a cancellation counts about 7.6 times as much as a completed order.
    weights = len(y_train) / (2 * np.bincount(y_train))
    weighted = make_logistic(freq_counts, class_weight="balanced").fit(train, y_train)
    weighted_proba = weighted.predict_proba(test)[:, 1]
    print(f"\nClass weights (balanced): completed {weights[0]:.4f}, cancelled {weights[1]:.4f}")
    weighted_metrics = report_at_threshold("Logistic regression, class_weight='balanced'",
                                           y_test, weighted_proba)

    return {"default": default_metrics, "weighted": weighted_metrics}

# ------------------------------------------------------------
# Task 12 - five approaches, stratified 5-fold CV, resampling inside the folds
# ------------------------------------------------------------

CV_SCORING = {"precision": "precision", "recall": "recall", "f1": "f1",
              "pr_auc": "average_precision", "roc_auc": "roc_auc"}


def make_candidates(freq_counts: dict, y_train: pd.Series) -> dict:
    """The five approaches the brief compares, each a full pipeline from raw orders."""
    neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    return {
        "(a) logistic, default": make_logistic(freq_counts),
        "(b) logistic, class weights": make_logistic(freq_counts, class_weight="balanced"),
        # SMOTE sits INSIDE the pipeline, so cross_validate applies it to each
        # training fold only; validation folds (and later the test set) are never oversampled.
        # imblearn does not accept a nested Pipeline, so the preprocessor's two steps
        # (build_features, columns) are unpacked into it.
        "(c) logistic + SMOTE": ImbPipeline(
            make_preprocessor(freq_counts, linear=True).steps
            + [("smote", SMOTE(random_state=SEED)),
               ("model", LogisticRegression(max_iter=1000))]),
        "(d) random forest, class weights": Pipeline([
            ("prep", make_preprocessor(freq_counts, linear=False)),
            ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                             class_weight="balanced", n_jobs=-1, random_state=SEED)),
        ]),
        "(e) XGBoost, scale_pos_weight": Pipeline([
            ("prep", make_preprocessor(freq_counts, linear=False)),
            ("model", XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                    scale_pos_weight=neg_pos_ratio, eval_metric="logloss",
                                    random_state=SEED)),
        ]),
    }


def task12_compare_approaches(train: pd.DataFrame, freq_counts: dict) -> dict:
    """Stratified 5-fold CV with identical folds; choose by mean CV PR-AUC."""
    y_train = train[TARGET]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = make_candidates(freq_counts, y_train)

    rows = []
    for name, pipe in candidates.items():
        scores = cross_validate(pipe, train, y_train, cv=folds, scoring=CV_SCORING)
        rows.append({"approach": name,
                     **{metric: scores[f"test_{metric}"].mean() for metric in CV_SCORING},
                     "pr_auc_sd": scores["test_pr_auc"].std()})
    table = pd.DataFrame(rows)

    ranked = table.sort_values("pr_auc", ascending=False).reset_index(drop=True)
    best, second = ranked.iloc[0], ranked.iloc[1]
    gap = best["pr_auc"] - second["pr_auc"]

    print("\n=== Task 12: five approaches, stratified 5-fold CV (shuffle=True, random_state=42) ===")
    print(f"scale_pos_weight for XGBoost = negatives / positives in training = "
          f"{(y_train == 0).sum()} / {(y_train == 1).sum()} = {(y_train == 0).sum() / (y_train == 1).sum():.4f}")
    print("Mean CV metrics (precision, recall and F1 at threshold 0.5):")
    print(table.round(4).to_string(index=False))
    print(f"\nBest by mean CV PR-AUC: {best['approach']} ({best['pr_auc']:.4f})")
    print(f"Runner-up: {second['approach']} ({second['pr_auc']:.4f}); gap {gap:.4f} "
          f"vs best fold SD {best['pr_auc_sd']:.4f} -> "
          + ("NEAR-TIE (criterion still applied)" if gap < best["pr_auc_sd"] else "clear winner"))

    return {"table": table, "best_name": best["approach"], "candidates": candidates, "folds": folds}

# ------------------------------------------------------------
# Task 13 - interpretable tree, pruning and root Gini by hand
# ------------------------------------------------------------
def make_tree(freq_counts: dict, **tree_params) -> Pipeline:
    """Full one-hot preprocessing (tree model) + Gini decision tree."""
    return Pipeline([
        ("prep", make_preprocessor(freq_counts, linear=False)),
        ("model", DecisionTreeClassifier(criterion="gini", random_state=SEED, **tree_params)),
    ])


def readable_rules(pipe: Pipeline) -> str:
    """Tree rules as text, with numeric thresholds converted back to original units.

    The preprocessor standardises numeric features, so the tree's raw thresholds are
    in standard deviations; threshold x SD + mean gives the value a person can read.
    Dummy columns keep their 0.50 split (0 = no, 1 = yes).
    """
    columns = pipe.named_steps["prep"].named_steps["columns"]
    names = [n.split("__", 1)[1] for n in columns.get_feature_names_out()]
    scaler = columns.named_transformers_["num"].named_steps["scale"]
    numeric = dict(zip(NUMERIC_FEATURES, zip(scaler.mean_, scaler.scale_)))
    text = export_text(pipe.named_steps["model"], feature_names=names, max_depth=4,
                       decimals=4, show_weights=True)

    def unscale(match: re.Match) -> str:
        name, sign, value = match.group(1), match.group(2), float(match.group(3))
        if name in numeric:
            mean, sd = numeric[name]
            return f"{name} {sign} {value * sd + mean:.2f}"
        return f"{name} {sign} {value:.2f}"

    def leaf(match: re.Match) -> str:
        completed, cancelled = int(float(match.group(1))), int(float(match.group(2)))
        rate = cancelled / (completed + cancelled)
        return f"orders [{completed} completed, {cancelled} cancelled] -> {rate:.0%} cancelled, class"

    text = re.sub(r"weights: \[([\d.]+), ([\d.]+)\] class", leaf, text)
    return re.sub(r"(\w+) (<=|>) +(-?\d+\.\d+)", unscale, text)


def task13_decision_tree(train: pd.DataFrame, test: pd.DataFrame, freq_counts: dict, folds) -> dict:
    """Unbounded tree vs pruned tree; root Gini checked by hand; pruned rules as text."""
    y_train, y_test = train[TARGET], test[TARGET]

    def pr_auc_pair(pipe: Pipeline) -> tuple[float, float]:
        train_score = average_precision_score(y_train, pipe.predict_proba(train)[:, 1])
        test_score = average_precision_score(y_test, pipe.predict_proba(test)[:, 1])
        return train_score, test_score

    unbounded = make_tree(freq_counts).fit(train, y_train)
    unb_train, unb_test = pr_auc_pair(unbounded)
    unb_tree = unbounded.named_steps["model"]

    # Pruning: depth fixed at 4 so the rules stay readable; min_samples_leaf chosen
    # by stratified 5-fold CV PR-AUC on the training set (never on test).
    search = GridSearchCV(make_tree(freq_counts, max_depth=4),
                          {"model__min_samples_leaf": [10, 25, 50, 100, 200]},
                          cv=folds, scoring="average_precision")
    search.fit(train, y_train)
    pruned = search.best_estimator_
    leaf = search.best_params_["model__min_samples_leaf"]
    pr_train, pr_test = pr_auc_pair(pruned)
    pr_tree = pruned.named_steps["model"]

    # Root Gini by hand: 1 - sum of squared class proportions in the training labels.
    proportions = y_train.value_counts(normalize=True).sort_index().to_numpy()
    gini_hand = 1 - float(np.sum(proportions ** 2))
    gini_library = float(pr_tree.tree_.impurity[0])
    assert abs(gini_hand - gini_library) < 1e-9, "root Gini mismatch"

    print("\n=== Task 13: decision tree, pruning and root Gini ===")
    print(f"Unbounded tree : depth {unb_tree.get_depth()}, {unb_tree.get_n_leaves()} leaves | "
          f"PR-AUC train {unb_train:.4f}, test {unb_test:.4f}, gap {unb_train - unb_test:.4f}")
    print(f"Pruned tree    : max_depth 4, min_samples_leaf {leaf} (CV PR-AUC {search.best_score_:.4f}), "
          f"{pr_tree.get_n_leaves()} leaves | PR-AUC train {pr_train:.4f}, test {pr_test:.4f}, "
          f"gap {pr_train - pr_test:.4f}")
    print(f"Train-test gap change: {unb_train - unb_test:.4f} -> {pr_train - pr_test:.4f}")
    print("CV PR-AUC per min_samples_leaf: " + ", ".join(
        f"{p['model__min_samples_leaf']}: {s:.4f}"
        for p, s in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])))
    print(f"\nRoot Gini by hand: 1 - ({proportions[0]:.6f}^2 + {proportions[1]:.6f}^2) = {gini_hand:.10f}")
    print(f"Root Gini library: tree_.impurity[0]               = {gini_library:.10f}")
    print("Difference below 1e-9: assertion passed")

    rules = readable_rules(pruned)
    print("\nPruned tree rules (original units; training orders per leaf):")
    print(rules)

    return {"unbounded": (unb_train, unb_test), "pruned": (pr_train, pr_test),
            "leaf": leaf, "rules": rules, "gini": gini_hand}

# ------------------------------------------------------------
# Task 14 - threshold chosen by business cost (training out-of-fold only)
# ------------------------------------------------------------

THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)   # 0.05, 0.06, ..., 0.95 (91 values)


def cost_per_1000(y_true, proba, threshold: float) -> tuple[float, int, int]:
    """Expected cost in INR per 1,000 orders, plus the FN and FP counts behind it."""
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    y_true = np.asarray(y_true)
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y_true) * 1000, fn, fp


def task14_cost_threshold(train: pd.DataFrame, test: pd.DataFrame, t12: dict) -> dict:
    """Sweep thresholds on training OOF probabilities, fix the cheapest, apply it to test once."""
    y_train, y_test = train[TARGET], test[TARGET]
    name = t12["best_name"]
    pipe = t12["candidates"][name]

    # Out-of-fold: each training order is scored by a model that did not see it.
    oof = cross_val_predict(pipe, train, y_train, cv=t12["folds"], method="predict_proba")[:, 1]

    sweep = pd.DataFrame([(t, *cost_per_1000(y_train, oof, t)) for t in THRESHOLDS],
                         columns=["threshold", "cost_per_1000", "fn", "fp"])
    best = sweep.loc[sweep["cost_per_1000"].idxmin()]
    chosen = float(best["threshold"])

    # Fit on the full training set; the test set is used once, at the fixed threshold and at 0.5.
    final = pipe.fit(train, y_train)
    test_proba = final.predict_proba(test)[:, 1]

    print("\n=== Task 14: threshold by business cost ===")
    print(f"Model: {name}; out-of-fold probabilities from the task 12 folds")
    print(f"Cost = (INR {COST_FN} x FN + INR {COST_FP} x FP) / orders x 1,000; "
          f"thresholds {THRESHOLDS[0]:.2f} to {THRESHOLDS[-1]:.2f} in 0.01 steps ({len(THRESHOLDS)} values)")
    print("Training OOF sweep (every 0.05):")
    shown = sweep[np.isclose((sweep["threshold"] * 100) % 5, 0)]
    print(shown.round(2).to_string(index=False))
    print(f"\nChosen threshold (lowest training OOF cost): {chosen:.2f} -> "
          f"INR {best['cost_per_1000']:.2f} per 1,000 orders (FN {int(best['fn'])}, FP {int(best['fp'])})")
    near = sweep[(sweep["threshold"] >= chosen - 0.03) & (sweep["threshold"] <= chosen + 0.03)]
    print("Around the chosen threshold:")
    print(near.round(2).to_string(index=False))

    results = {}
    for label, threshold in [("chosen", chosen), ("default 0.5", 0.5)]:
        metrics = report_at_threshold(f"{label.capitalize()} threshold", y_test, test_proba, threshold)
        cost, _, _ = cost_per_1000(y_test, test_proba, threshold)
        print(f"  Cost: INR {cost:.2f} per 1,000 orders")
        results[label] = {**metrics, "cost_per_1000": cost}

    saving = results["default 0.5"]["cost_per_1000"] - results["chosen"]["cost_per_1000"]
    no_model = COST_FN * int(y_test.sum()) / len(y_test) * 1000
    print(f"\nTest cost per 1,000 orders: chosen {results['chosen']['cost_per_1000']:.2f} | "
          f"0.5 {results['default 0.5']['cost_per_1000']:.2f} | no model, never flag {no_model:.2f}")
    print(f"Saving of the chosen threshold vs 0.5: INR {saving:.2f} per 1,000 orders")

    record = {
        "model": name,
        "threshold": chosen,
        "selected_on": "training out-of-fold probabilities (stratified 5-fold, random_state=42)",
        "cost_false_negative_inr": COST_FN,
        "cost_false_positive_inr": COST_FP,
        "training_oof_cost_per_1000": round(float(best["cost_per_1000"]), 2),
        "data_version": hashlib.sha256(TRAIN_PATH.read_bytes()).hexdigest(),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    THRESHOLD_PATH.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline='\n')
    print(f"Saved models/cancel_threshold.json: threshold {chosen:.2f}")

    return {"threshold": chosen, "sweep": sweep, "oof": oof, "final": final, "no_model": no_model,
            "test_proba": test_proba, "results": results}

# ------------------------------------------------------------
# Task 15 - SHAP explanations for the best tree-based candidate
# ------------------------------------------------------------
SHAP_SAMPLE = 500   # test orders used for the global ranking (keeps the run time short)

def task15_shap(train: pd.DataFrame, test: pd.DataFrame, freq_counts: dict, t12: dict) -> dict:
    """TreeExplainer on the best tree model: global top 5, three orders, additivity check."""
    table = t12["table"]
    trees = table[table["approach"].str.contains("random forest|XGBoost")]
    name = trees.sort_values("pr_auc", ascending=False).iloc[0]["approach"]
    pipe = t12["candidates"][name].fit(train, train[TARGET])
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = [n.split("__", 1)[1] for n in prep.named_steps["columns"].get_feature_names_out()]

    explainer = shap.TreeExplainer(model)
    # Random forest: the raw output is the predicted probability of class 1.
    # (For XGBoost it would be the log-odds margin: predict(X, output_margin=True).)
    base = float(np.ravel(explainer.expected_value)[1])

    # Global ranking: mean |SHAP| over a fixed random sample of test orders.
    sample = test.sample(n=SHAP_SAMPLE, random_state=SEED)
    sample_shap = explainer.shap_values(prep.transform(sample))[:, :, 1]
    global_top = (pd.Series(np.abs(sample_shap).mean(axis=0), index=names)
                  .sort_values(ascending=False).head(5))

    # Three orders: highest predicted risk, nearest the median, lowest.
    proba = pipe.predict_proba(test)[:, 1]
    order_pos = {"highest risk": int(np.argmax(proba)),
                 "median risk": int(np.argmin(np.abs(proba - np.median(proba)))),
                 "lowest risk": int(np.argmin(proba))}

    print("\n=== Task 15: SHAP explanations ===")
    print(f"Model explained: {name} (best tree-based candidate by task 12 CV PR-AUC; "
          f"the overall winner, logistic regression, is not a tree model)")
    print(f"Base value (expected raw output, class 1 probability): {base:.4f}")
    print(f"\nGlobal top 5 by mean |SHAP| over {SHAP_SAMPLE} random test orders:")
    for rank, (feature, value) in enumerate(global_top.items(), start=1):
        print(f"  {rank}. {feature:22s} {value:.4f}")

    explained = {}
    for label, pos in order_pos.items():
        row = test.iloc[[pos]]
        row_shap = explainer.shap_values(prep.transform(row))[0, :, 1]
        raw_output = float(model.predict_proba(prep.transform(row))[0, 1])
        total = base + float(row_shap.sum())
        assert abs(total - raw_output) < 1e-4, f"SHAP additivity failed for {label}"

        built = build_features(row, freq_counts).iloc[0]
        dummies = prep.transform(row)[0]
        contributions = pd.Series(row_shap, index=names)
        top3 = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(3)

        print(f"\n{label.capitalize()}: order {row['order_id'].iloc[0]} | actual cancelled = "
              f"{int(row[TARGET].iloc[0])} | model output {raw_output:.4f}")
        print(f"  base {base:.4f} + sum of SHAP {row_shap.sum():+.4f} = {total:.4f} "
              f"(matches model output within 1e-4: assertion passed)")
        for feature, value in top3.items():
            # Show the order's real value: original units for numbers, 0/1 for dummies.
            if feature in NUMERIC_FEATURES:
                shown = built[feature]
            else:
                shown = int(dummies[names.index(feature)])
            print(f"  {feature:22s} = {shown!s:>8} -> {value:+.4f}")
        explained[label] = {"order_id": int(row["order_id"].iloc[0]), "output": raw_output, "top3": top3}

    return {"model": name, "base": base, "global_top": global_top, "orders": explained}

# ------------------------------------------------------------
# Task 16 - save the cancellation pipeline
# ------------------------------------------------------------

PIPELINE_PATH = MODELS_DIR / "cancel_pipeline.joblib"
MAX_MODEL_MB = 25


def task16_save_pipeline(test: pd.DataFrame, t14: dict) -> dict:
    """Save the chosen pipeline, check its first step, size and reload, and apply the saved threshold."""
    pipe = t14["final"]   # the task 12 choice, refitted on the full training set in task 14
    first_step = pipe.steps[0][1].steps[0][0]
    assert first_step == "build_features", "build_features must be the first step"

    joblib.dump(pipe, PIPELINE_PATH, compress=3)
    size_mb = PIPELINE_PATH.stat().st_size / 1024 ** 2
    sha = hashlib.sha256(PIPELINE_PATH.read_bytes()).hexdigest()

    # Reload both saved files and score five raw test rows exactly as the API will.
    loaded = joblib.load(PIPELINE_PATH)
    threshold = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"]
    five = pd.read_csv(TEST_PATH).head(5)
    proba = loaded.predict_proba(five)[:, 1]
    same = np.allclose(proba, pipe.predict_proba(five)[:, 1])

    print("\n=== Task 16: saved cancellation pipeline ===")
    print("File   : models/cancel_pipeline.joblib")
    print(f"Steps  : {[name for name, _ in pipe.steps]}; first step inside 'prep': {first_step}")
    print(f"Size   : {size_mb:.4f} MB (limit {MAX_MODEL_MB} MB) -> "
          + ("OK" if size_mb < MAX_MODEL_MB else "TOO LARGE"))
    print(f"SHA-256: {sha}")
    print(f"Reloaded pipeline + models/cancel_threshold.json (threshold {threshold:.2f}), first 5 test rows:")
    for order_id, actual, p in zip(five["order_id"], five[TARGET], proba):
        print(f"  {order_id}: P(cancel) = {p:.4f} -> {'FLAG for call' if p >= threshold else 'no call':13s} "
              f"| actual cancelled = {actual}")
    print(f"Reloaded probabilities identical to the in-memory model: {same}")
    print("Security: a joblib file can run code when loaded. Never load a model file "
          "from an untrusted source.")
    assert size_mb < MAX_MODEL_MB and same

    return {"size_mb": size_mb, "sha256": sha}

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> None:
    train, test = load_split()
    task9_framing(train, test)
    # Restaurant order counts from the training set, exactly as in Stage 1.
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    task10_leakage_audit(train, test, freq_counts)
    task11_logistic(train, test, freq_counts)
    t12 = task12_compare_approaches(train, freq_counts)
    task13_decision_tree(train, test, freq_counts, t12["folds"])
    t14 = task14_cost_threshold(train, test, t12)
    task15_shap(train, test, freq_counts, t12)
    task16_save_pipeline(test, t14)

if __name__ == "__main__":
    main()