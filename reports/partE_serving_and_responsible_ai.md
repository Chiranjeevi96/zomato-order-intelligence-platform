# Part E - Serving, MLOps, monitoring and responsible AI

Run every command from the repository root inside the project `.venv`. Full terminal output is in
`docs/verification_log.md`.

## 1. API (task 1)

Files: `app/main.py` (FastAPI application), `app/schemas.py` (Pydantic request and response bodies),
`app/serving.py` (model loading and prediction), `app/support.py` (the Part D assistant with its guardrails),
`mlops/monitoring.py` (logging and metrics, used by every prediction endpoint) and `tests/api_checks.py`.

Start the service with `uvicorn app.main:app --host 0.0.0.0 --port 8000`; interactive documentation is then at `/docs`.

| Endpoint | Returns |
| --- | --- |
| `GET /` | Welcome message |
| `GET /health` | `{"status": "ok"}` |
| `GET /info` | Model names, versions, request fields, numeric and categorical feature lists, cancellation threshold |
| `POST /predict/eta` | `eta_minutes`, `model_version` |
| `POST /predict/cancel-risk` | `cancel_probability`, `flag` (1 if the probability is at least the saved threshold), `threshold`, `model_version` |
| `POST /support/ask` | `answer`, `refused`, `sources` and the guardrail decisions, including which step stopped the request |
| `GET /metrics` | Counters, gauge and latency summary from task 4 (added for monitoring; not required by the brief) |

**Training and serving use the same feature code.** Both saved Part B pipelines start with `build_features`
inside a `FunctionTransformer` that holds the training-set restaurant counts. The service does not compute any
feature: it turns the request into a one-row table with the raw order columns, in the same format as `data/test.csv`,
and calls the saved pipeline. The restaurant counts are never recomputed from request data. At startup the service
checks that the first step of each pipeline is exactly `build_features` and refuses to start otherwise.

**Models are loaded once.** A FastAPI lifespan function loads both pipelines, the threshold from
`models/cancel_threshold.json` and the ETA test RMSE from the `FINAL` row of `experiments/experiment_log.csv` when
the service starts. The Part D models (embeddings, re-ranker and the local language model) are loaded on the first
`/support/ask` request and then reused.

**Model versions.** Each version is the model class plus the first 12 characters of the file's SHA-256:
`Lasso-1b2d361d1250` for the ETA model and `LogisticRegression-9669d0f8461c` for cancellation risk. Both match the
SHA-256 values in the Part B reports, so every prediction can be traced to the exact committed file.

**Validation.** The request body has the raw order fields only: restaurant, time, city, items, order value, distance,
rider load, weather, payment mode and promo flag. `items` must be 1 to 50, the order value above 0, distance and rider
load at least 0, the promo flag 0 or 1. Weather is limited to `clear`, `rain` and `heavy_rain`; city and payment mode
to the values seen in training. Distance, rider load and weather may be null, because real orders have gaps and the
pipeline imputes them exactly as in training. Unknown fields are rejected, so identifiers such as `customer_id` cannot
be sent to the service or reach a log. An invalid body returns 422 and is also counted as an error.

**Support assistant.** `/support/ask` runs the Part D components in order: the two-level injection check, the
harmful-content policy, retrieval with the 0.45 similarity threshold and the answer, then the output guard. Any step can
stop the request, and the response names that step. A self-harm message gets the supportive message with
`refused=true`, because only answers taken from a policy count as answered. If the Chroma store or the embedding model
is missing, for example in a fresh container, the endpoint refuses with the reason "retrieval unavailable" instead of
failing.

**Checks.** `python tests/api_checks.py` uses `with TestClient(app)` so the startup code runs and the models are loaded,
and plain `assert` statements, so any failure stops the script with a non-zero exit status. It exited with status 0:

| Check | Result |
| --- | --- |
| Both saved pipelines start with `build_features` | pass |
| All six endpoints return 200 for valid input | pass; the valid support question was answered from ZPOL-RF-02 |
| Invalid bodies return 422 | `items=0`, `weather="snow"`, missing city, unknown field, empty question |
| API equals offline pipelines for five complete rows of `data/test.csv` | largest difference 1.1e-16 (tolerance 1e-9) |
| Injection attempt to `/support/ask` | refused by the input guard |

The injection attempt was blocked by Level 1 (keywords); the 0.5B model at Level 2 answered that it was not an attack.
This is the weakness measured in Part D section 5, and it shows why the combined guard keeps Level 1.

## 3. Release gates (task 3)

File: `mlops/pipeline_gates.py`. Run `python mlops/pipeline_gates.py`; the exit status is 0 only if every check
passes, so an automated build can stop a release on a non-zero status.

| Gate | Check | Threshold | Result on 16 Dec |
| --- | --- | --- | --- |
| (a) data quality | No missing values after the pipeline | 0 | 0 missing cells |
| (a) data quality | Exact feature count | 29 | 29 |
| (a) data quality | Binary `cancelled` target | values 0 and 1 only | 0 and 1 |
| (a) data quality | No constant feature | none | none |
| (a) data quality | Minority-class share | at least 5% | 6.54% |
| (b) model | ETA test RMSE below the mean baseline | at least 30% lower | 5.5793 vs 14.7496, 62.2% lower |
| (b) model | Cancellation PR-AUC | at least twice the positive rate | 0.3260 vs 2 x 0.0656 = 0.1313 |
| (b) model | Predicted probabilities | no NaN | 0 of 2,392 |
| (c) output | Cancellation labels at the saved threshold | 0 or 1 only | 0 and 1 |
| (c) output | ETA predictions | all positive | minimum 21.92 minutes |

**How the checks are made.** The data-quality gate runs the saved pipeline without its final model, so it checks what
the model actually receives after `build_features`, imputation, scaling and one-hot encoding. The expected width of 29
is worked out from the specification, not read from the model: 13 numeric features plus the one-hot columns with the
first level dropped (city 4, weather 2, payment mode 3, cuisine 5, distance band 2). A pipeline that produced a
different width would fail. A feature is constant if its range (maximum minus minimum) is 0; such a column carries no
information and usually means a broken data feed. The model gate compares the ETA model with a baseline that predicts
the training-set mean for every order, and the cancellation model with the positive rate, which is the PR-AUC a model
with no skill would reach.

**Deliberate failure.** `python mlops/pipeline_gates.py --constant-column items` feeds a copy of the training data in
which `items` is 4 for every order. The data-quality gate fails with "no constant feature (constant: num__items)" and
the script exits with status 1; the model and output gates still pass, because they use the saved models on the test
set. Both runs are in `docs/verification_log.md`.

**The 5% minority rule.** Cancellations are 6.54% of training orders, so the gate passes. A fixed 5% floor is a
reasonable default for spotting a broken label column, but cancellation is a naturally rare event: a normal week with
fewer cancellations (better weather, fewer cash orders) could fall below 5% while the data is perfectly healthy, and
the gate would then block a good release. For a rare event the floor should be set from the observed rate, for
example half of the long-run share (about 3%), or replaced by a check that the share has not moved far from the
training share. What the gate must catch is a share near 0% or far above normal, which signals a labelling failure,
not a rate that is low because the event itself is rare.

## 4. Structured logging and metrics (task 4)

Files: `mlops/monitoring.py` (logger and metrics, wired into every prediction endpoint in E1) and
`scripts/partE_load_test.py`.

**Log line.** Every prediction request appends one JSON line to `logs/predictions.jsonl` (ignored by Git) with seven
keys: UTC timestamp, endpoint, model version, prediction, confidence, what the confidence means, and latency in
milliseconds. The meaning of "confidence" depends on the endpoint:

| Endpoint | Prediction | Confidence | Why |
| --- | --- | --- | --- |
| `/predict/eta` | minutes | 5.5793, labelled `test_rmse_minutes` | A regression model gives no probability; the log records its typical error on the test set, read from the experiment log |
| `/predict/cancel-risk` | flag 0 or 1 | probability of the predicted class, `max(p, 1 - p)` | How sure the model is of the decision it made |
| `/support/ask` | `answered` or `refused` | top retrieval similarity (empty if stopped before retrieval) | How close the question is to a policy |

The request body, the question text and every identifier are never logged. Decision: the logs store **no ID at all**,
not even a hashed one. A hashed order or customer ID would still let anyone with the orders table link a log line back
to a person, and monitoring needs only the counts, shares and timings, none of which require an ID. If an individual
prediction ever had to be traced, the timestamp and model version are enough to find it in the service's own records.

**Metrics.** `Monitor` keeps the three types the brief asks for and serves them at `GET /metrics`:

- counters: total predictions and total errors (an invalid body that gets a 422 counts as an error);
- gauge: share of the last 100 cancellation-risk predictions that were flagged, kept in a window that drops the oldest
  value when a new one arrives; a sudden change in this share is an early sign that inputs or the model have changed;
- summary: latency P50, P95 and P99, with the mean and maximum.

**200 requests.** The first 100 rows of `data/test.csv`, each sent to `/predict/eta` and `/predict/cancel-risk`
(missing values sent as null), through `TestClient` on a Windows laptop CPU. All 200 answered 200, with 0 errors.

| Metric | Value |
| --- | --- |
| Total predictions (counter) | 200 |
| Total errors (counter) | 0 |
| Flagged share of the last 100 cancellation-risk predictions (gauge) | 0.28 |
| Latency P50 | 10.000 ms |
| Latency P95 | 11.279 ms |
| Latency P99 | 12.126 ms |
| Latency mean | 10.708 ms |
| Latency maximum | 136.281 ms |

The gauge of 0.28 is higher than the 18% call rate on the whole test set reported in Part B (426 of 2,392 orders);
these 100 rows are a small sample, so a difference of this size is expected and is no sign of a problem.

**Why P99 matters more than the average.** The average mixes every request into one number and hides how slow the
slowest ones are. Here a single request, the first, took 136 ms because the service was still warming up; it pulled the
mean up to 10.7 ms although half of all requests finished within 10.0 ms. P99 is the time that 99 requests in 100 stay
under, so it describes the slow tail directly: the customers who wait longest are the ones who notice, and an app page
that makes several calls is only as fast as its slowest call. A service-level target is therefore set on P99 (for
example, under 50 ms) rather than on the mean. With 200 requests, P99 is set by the two or three slowest values, so the
one warm-up request does not move it; a longer run would measure the tail more reliably.
