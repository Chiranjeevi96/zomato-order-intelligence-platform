"""Part E task 4 - send 200 prediction requests through the TestClient and report latency.

Run from the project root:
    python scripts/partE_load_test.py
Uses the first 100 rows of data/test.csv, each sent to /predict/eta and /predict/cancel-risk.
Missing values are sent as null, as the app would send them. Latency is measured inside the
service (model work only) by mlops/monitoring.py.
"""

import json
import math
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.serving import REQUEST_FIELDS  # noqa: E402
from mlops.monitoring import LOG_PATH  # noqa: E402

N_ROWS = 100           # 100 rows x 2 endpoints = 200 requests
SAMPLE_LINES = 20


def body(row: pd.Series) -> dict:
    out = {}
    for field in REQUEST_FIELDS:
        value = row[field]
        if isinstance(value, float) and math.isnan(value):
            value = None
        out[field] = value.item() if hasattr(value, "item") else value
    return out


def main() -> None:
    rows = pd.read_csv(PROJECT_ROOT / "data" / "test.csv").head(N_ROWS)
    lines_before = LOG_PATH.read_text(encoding="utf-8").count("\n") if LOG_PATH.exists() else 0

    with TestClient(app) as client:
        statuses = []
        for _, row in rows.iterrows():
            for path in ["/predict/eta", "/predict/cancel-risk"]:
                statuses.append(client.post(path, json=body(row)).status_code)
        snapshot = client.get("/metrics").json()

    assert statuses.count(200) == 2 * N_ROWS, f"non-200 answers: {[s for s in statuses if s != 200]}"
    latency = snapshot["latency"]
    print("=== Task 4: 200 prediction requests through the TestClient ===")
    print(f"Requests: {len(statuses)} ({N_ROWS} x /predict/eta, {N_ROWS} x /predict/cancel-risk), all 200")
    print("\n| Metric | Value |")
    print("| --- | --- |")
    print(f"| Total predictions (counter) | {snapshot['total_predictions']} |")
    print(f"| Total errors (counter) | {snapshot['total_errors']} |")
    gauge = snapshot["flagged_share_last_100"]
    print(f"| Flagged share of the last 100 cancellation-risk predictions (gauge) | {gauge:.2f} |")
    print(f"| Latency P50 (ms) | {latency['p50_ms']:.3f} |")
    print(f"| Latency P95 (ms) | {latency['p95_ms']:.3f} |")
    print(f"| Latency P99 (ms) | {latency['p99_ms']:.3f} |")
    print(f"| Latency mean (ms) | {latency['mean_ms']:.3f} |")
    print(f"| Latency max (ms) | {latency['max_ms']:.3f} |")

    new_lines = LOG_PATH.read_text(encoding="utf-8").splitlines()[lines_before:]
    assert len(new_lines) == 2 * N_ROWS, f"expected {2 * N_ROWS} new log lines, found {len(new_lines)}"
    allowed = {"timestamp", "endpoint", "model_version", "prediction", "confidence", "confidence_type", "latency_ms"}
    assert all(set(json.loads(line)) == allowed for line in new_lines), "a log line has unexpected keys"
    print(f"\n{len(new_lines)} new lines in logs/predictions.jsonl, every one with exactly these keys: "
          f"{', '.join(sorted(allowed))}")
    print(f"First {SAMPLE_LINES} of them:\n")
    for line in new_lines[:SAMPLE_LINES]:
        print(line)


if __name__ == "__main__":
    main()
