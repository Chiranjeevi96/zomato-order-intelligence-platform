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
