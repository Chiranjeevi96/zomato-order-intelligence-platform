"""Part E task 6 - fairness by city, data inventory for the privacy table, and oversight bands.

Run from the project root:
    python scripts/partE_responsible_ai.py
Uses the saved cancellation pipeline and its business-cost threshold on data/test.csv.
"""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.serving import load_models  # noqa: E402

DATA = PROJECT_ROOT / "data"
SELECTION_RATIO_LIMIT = 0.80
COST_FN, COST_FP = 120, 15          # INR, from models/cancel_threshold.json (Part B)
HIGH_BAND = 0.30                    # Part B sweep: above 0.30 fewer than 2% of completed orders are flagged

# Every column of every generated file, classified for privacy (direct / quasi / non-identifying).
PRIVACY = {
    "restaurants.csv": {"restaurant_id": "quasi", "cuisine": "non", "rating": "non", "avg_prep_min": "non",
                        "price_tier": "non"},
    "customers.csv": {"customer_id": "direct", "city": "quasi", "monthly_orders": "quasi",
                      "avg_order_value_inr": "quasi", "promo_share": "quasi", "late_night_share": "quasi"},
    "orders.csv": {"order_id": "direct", "customer_id": "direct", "restaurant_id": "quasi", "order_ts": "quasi",
                   "city": "quasi", "items": "non", "order_value_inr": "quasi", "distance_km": "quasi",
                   "prep_time_min": "non", "rider_load": "non", "weather": "non", "payment_mode": "quasi",
                   "promo_used": "non", "delivery_time_min": "non", "cancelled": "non", "refund_issued": "non"},
    "anomaly_truth.csv": {"order_id": "direct"},
    "interactions.csv": {"user_id": "direct", "restaurant_id": "quasi", "rating": "non"},
    "tickets.csv": {"ticket_id": "direct", "text": "quasi", "category": "non"},
    "help_center.json": {"doc_id": "non", "text": "non"},
    "golden_set.json": {"question": "non", "expected_doc_id": "non"},
}


def file_columns(name: str) -> list[str]:
    path = DATA / name
    if name.endswith(".csv"):
        return list(pd.read_csv(path, nrows=1).columns)
    records = json.loads(path.read_text(encoding="utf-8"))
    return sorted({key for record in records for key in record})


def fairness(test: pd.DataFrame, flags: np.ndarray) -> None:
    rows = []
    for city, part in test.assign(flag=flags).groupby("city"):
        y, f = part["cancelled"].to_numpy(), part["flag"].to_numpy()
        tp, fp = int(((f == 1) & (y == 1)).sum()), int(((f == 1) & (y == 0)).sum())
        positives, negatives = int(y.sum()), int((y == 0).sum())
        rows.append({"city": city, "orders": len(part), "cancelled": positives, "flagged": int(f.sum()),
                     "selection_rate": f.mean(), "tpr": tp / positives, "fpr": fp / negatives,
                     "precision": tp / f.sum() if f.sum() else np.nan})
    table = pd.DataFrame(rows)
    print("| City | Orders | Cancelled | Flagged | Selection rate | TPR | FPR | Precision |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in table.itertuples(index=False):
        print(f"| {r.city} | {r.orders} | {r.cancelled} | {r.flagged} | {r.selection_rate:.4f} | {r.tpr:.4f} "
              f"| {r.fpr:.4f} | {r.precision:.4f} |")
    low, high = table["selection_rate"].min(), table["selection_rate"].max()
    ratio = low / high
    print(f"\nDemographic parity difference (highest - lowest selection rate): {high - low:.4f}")
    print(f"Selection ratio (lowest / highest): {ratio:.4f} -> "
          f"{'FLAGGED (below 0.80)' if ratio < SELECTION_RATIO_LIMIT else 'not flagged (0.80 or above)'}")
    print(f"TPR range {table['tpr'].min():.4f} to {table['tpr'].max():.4f}; "
          f"cancelled orders per city {table['cancelled'].min()} to {table['cancelled'].max()}")


def privacy_inventory() -> None:
    total = 0
    print("| File | Column or key | Class |")
    print("| --- | --- | --- |")
    for name, classes in PRIVACY.items():
        columns = file_columns(name)
        assert sorted(columns) == sorted(classes), f"{name}: columns {columns} vs classified {sorted(classes)}"
        for column in columns:
            print(f"| {name} | {column} | {classes[column]} |")
        total += len(columns)
    print(f"\nEvery column of all 8 generated files classified: {total} columns or keys.")


def oversight(test: pd.DataFrame, proba: np.ndarray, threshold: float) -> None:
    bands = [("low", 0.0, threshold, "automatic: no contact"),
             ("medium", threshold, HIGH_BAND, "human support confirmation call"),
             ("high", HIGH_BAND, 1.01, "human call before a rider is assigned")]
    n, total = len(test), 0.0
    print("| Band | P(cancel) | Action | Orders per 1,000 | Cancellations per 1,000 | "
          "False-alarm call cost per 1,000 (INR) | Missed-cancellation cost per 1,000 (INR) |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for name, low, high, action in bands:
        part = test[(proba >= low) & (proba < high)]
        orders = len(part) / n * 1000
        cancels = part["cancelled"].sum() / n * 1000
        contacted = name != "low"
        call_cost = (orders - cancels) * COST_FP if contacted else 0.0   # as in Part B: false alarms cost INR 15
        missed_cost = 0.0 if contacted else cancels * COST_FN
        upper = "1.00" if high > 1 else f"{high:.2f}"
        print(f"| {name} | {low:.2f} to < {upper} | {action} | {orders:.1f} | {cancels:.1f} | {call_cost:.0f} "
              f"| {missed_cost:.0f} |")
        total += call_cost + missed_cost
    print(f"\nTotal expected cost per 1,000 orders: INR {total:.0f} (Part B test figure at 0.10: INR 5,468)")


def main() -> None:
    models = load_models()
    test = pd.read_csv(DATA / "test.csv")
    proba = models["cancel"].predict_proba(test)[:, 1]
    flags = (proba >= models["threshold"]).astype(int)
    print(f"=== Task 6: responsible AI | model {models['cancel_version']}, threshold {models['threshold']:.2f} ===")
    print(f"\n(i) Fairness by city on data/test.csv ({len(test)} orders, {int(flags.sum())} flagged)\n")
    fairness(test, flags)
    print("\n(ii) Privacy: every column of every generated data file\n")
    privacy_inventory()
    print(f"\n(iv) Oversight bands on data/test.csv (call cost INR {COST_FP}, missed cancellation INR {COST_FN})\n")
    oversight(test, proba, models["threshold"])


if __name__ == "__main__":
    main()
