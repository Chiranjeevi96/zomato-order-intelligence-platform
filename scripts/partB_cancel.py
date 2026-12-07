"""Part B, Stage 2 - cancellation-risk classifier for a rare event.

Run from the project root:
    python scripts/partB_cancel.py

Builds the cancellation model task by task (brief Part B, tasks 9 to 16).
Protocol: the test set is never used to choose anything; it only reports
final figures after every choice has been made.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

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
# Main
# ------------------------------------------------------------

def main() -> None:
    train, test = load_split()
    task9_framing(train, test)


if __name__ == "__main__":
    main()