"""Part E task 5 - data drift: KS test and PSI for six inputs, categorical PSI for weather.

Run from the project root:
    python mlops/drift.py
Reference: data/train.csv. Compared: (a) data/test.csv and (b) a shifted copy of the test set
(distance_km + 4, and clear/rain rows relabelled heavy_rain until heavy_rain is 25% of rows).
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

from src.features import NUMERIC_FEATURES  # noqa: E402

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_LEVELS = ["clear", "rain", "heavy_rain", "missing"]
N_BINS = 10
EMPTY_SHARE = 1e-4
SEED = 42
HEAVY_RAIN_SHARE = 0.25


def flag(psi: float) -> str:
    if psi < 0.1:
        return "no drift"
    return "monitor" if psi <= 0.2 else "significant drift"


def psi_from_shares(expected: np.ndarray, actual: np.ndarray) -> float:
    """PSI = sum (actual - expected) x ln(actual / expected); empty bins get a share of 1e-4."""
    expected = np.where(expected == 0, EMPTY_SHARE, expected)
    actual = np.where(actual == 0, EMPTY_SHARE, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_psi(reference: pd.Series, current: pd.Series) -> tuple[float, int]:
    """PSI over 10 reference-quantile bins; duplicate edges are dropped. Returns (PSI, bin count)."""
    ref, cur = reference.dropna().to_numpy(), current.dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, N_BINS + 1)))
    if len(edges) < 2:                       # a single value: one bin, PSI 0 by definition
        return 0.0, 1
    edges[0], edges[-1] = -np.inf, np.inf   # values outside the reference range fall in the end bins
    bins = len(edges) - 1
    if bins == 1:
        return 0.0, 1
    expected = np.histogram(ref, bins=edges)[0] / len(ref)
    actual = np.histogram(cur, bins=edges)[0] / len(cur)
    return psi_from_shares(expected, actual), bins


def weather_psi(reference: pd.Series, current: pd.Series) -> float:
    ref = reference.fillna("missing").value_counts(normalize=True).reindex(WEATHER_LEVELS, fill_value=0)
    cur = current.fillna("missing").value_counts(normalize=True).reindex(WEATHER_LEVELS, fill_value=0)
    return psi_from_shares(ref.to_numpy(), cur.to_numpy())


def drift_table(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in NUMERIC_INPUTS:
        psi, bins = numeric_psi(reference[column], current[column])
        ks = ks_2samp(reference[column].dropna(), current[column].dropna())
        rows.append({"feature": column, "model feature": "yes" if column in NUMERIC_FEATURES else "not a model feature",
                     "bins": bins, "KS statistic": ks.statistic, "KS p-value": ks.pvalue, "PSI": psi,
                     "flag": flag(psi)})
    psi = weather_psi(reference["weather"], current["weather"])
    rows.append({"feature": "weather (categorical)", "model feature": "yes", "bins": len(WEATHER_LEVELS),
                 "KS statistic": np.nan, "KS p-value": np.nan, "PSI": psi, "flag": flag(psi)})
    return pd.DataFrame(rows)


def shifted_copy(test: pd.DataFrame) -> pd.DataFrame:
    """distance_km + 4; clear/rain rows chosen at random (seed 42) become heavy_rain until it is 25%."""
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    target = int(round(HEAVY_RAIN_SHARE * len(shifted)))
    needed = target - int((shifted["weather"] == "heavy_rain").sum())
    candidates = shifted.index[shifted["weather"].isin(["clear", "rain"])].to_numpy()
    chosen = np.random.default_rng(SEED).choice(candidates, size=needed, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    assert (shifted["weather"] == "heavy_rain").sum() == target
    return shifted


def print_table(title: str, table: pd.DataFrame) -> None:
    print(f"\n{title}\n")
    print("| Feature | Model feature | Bins | KS statistic | KS p-value | PSI | Flag |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in table.itertuples(index=False):
        ks_stat = "-" if np.isnan(r[3]) else f"{r[3]:.4f}"
        ks_p = "-" if np.isnan(r[4]) else f"{r[4]:.4g}"
        print(f"| {r[0]} | {r[1]} | {r[2]} | {ks_stat} | {ks_p} | {r[5]:.4f} | {r[6]} |")


def main() -> None:
    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    test = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")
    shifted = shifted_copy(test)
    print("=== Task 5: drift detection | reference data/train.csv ===")
    print(f"Shifted copy: distance_km + 4; heavy_rain {(test['weather'] == 'heavy_rain').sum()} -> "
          f"{(shifted['weather'] == 'heavy_rain').sum()} of {len(shifted)} rows (seed {SEED})")
    table_a, table_b = drift_table(train, test), drift_table(train, shifted)
    print_table("(a) data/test.csv against data/train.csv", table_a)
    print_table("(b) shifted test copy against data/train.csv", table_b)
    assert (table_a["PSI"] <= 0.2).all(), "the unshifted test set should show no significant drift"
    assert table_b.set_index("feature").loc["distance_km", "PSI"] > 0.2, "distance_km should drift when shifted"
    print("\nChecks: no feature above 0.2 in (a); distance_km above 0.2 in (b).")


if __name__ == "__main__":
    main()
