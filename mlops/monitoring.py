"""Structured prediction logging and in-process metrics for the API (Part E task 4).

PredictionLogger writes one JSON line per prediction to logs/predictions.jsonl. A line holds only
the timestamp, endpoint, model version, prediction, confidence and latency: never the request body,
an identifier or any personal data.

Monitor keeps the three metric types:
    counters  total predictions and total errors,
    gauge     share of the last 100 cancellation-risk predictions that were flagged,
    summary   latency percentiles (P50, P95, P99) in milliseconds.
"""

import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"
GAUGE_WINDOW = 100


class PredictionLogger:
    """Append-only JSON-lines log of predictions."""

    def __init__(self, path: Path = LOG_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, endpoint: str, model_version: str, prediction, confidence, confidence_type: str,
              latency_ms: float) -> dict:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "endpoint": endpoint,
            "model_version": model_version,
            "prediction": prediction,
            "confidence": confidence,
            "confidence_type": confidence_type,
            "latency_ms": round(latency_ms, 3),
        }
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record


class Monitor:
    """Counters, a flagged-share gauge and a latency summary, kept in memory."""

    def __init__(self, window: int = GAUGE_WINDOW):
        self._lock = threading.Lock()
        self.total_predictions = 0
        self.total_errors = 0
        self.recent_flags = deque(maxlen=window)
        self.latencies_ms = []

    def record_prediction(self, latency_ms: float, flagged: bool | None = None) -> None:
        with self._lock:
            self.total_predictions += 1
            self.latencies_ms.append(latency_ms)
            if flagged is not None:
                self.recent_flags.append(bool(flagged))

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    def flagged_share(self) -> float | None:
        """Gauge: share of the last 100 cancellation-risk predictions that were flagged."""
        with self._lock:
            return sum(self.recent_flags) / len(self.recent_flags) if self.recent_flags else None

    def latency_summary(self) -> dict:
        with self._lock:
            values = np.array(self.latencies_ms, dtype=float)
        if values.size == 0:
            return {"count": 0}
        p50, p95, p99 = np.percentile(values, [50, 95, 99])
        return {"count": int(values.size), "mean_ms": float(values.mean()), "p50_ms": float(p50),
                "p95_ms": float(p95), "p99_ms": float(p99), "max_ms": float(values.max())}

    def snapshot(self) -> dict:
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share(), "latency": self.latency_summary()}
