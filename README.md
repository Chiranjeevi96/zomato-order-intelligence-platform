# Zomato Order Intelligence Platform

## About the Project

This project is part of my AI/ML capstone. The idea is to work with food delivery data and build an order intelligence platform using Python and data analytics.

The project is built in five parts. Each part uses the outputs of the earlier parts:

- **Part A** cleans and audits the order data, splits it into train and test sets, and tests the first business questions statistically.
- **Part B** builds three predictive models: delivery time (ETA), cancellation risk, and a neural-network challenger.
- **Part C** segments customers, detects unusual orders and recommends restaurants.
- **Part D** builds a support assistant that answers customer questions from help-centre policies, with guardrails.
- **Part E** serves the models through an API and adds monitoring, release checks and responsible-AI documentation.

The datasets are synthetic and are generated using a Python script with a fixed random seed (`2026`). All my own scripts use the seed `42`.

## Project Progress

| Part | Topic | Status |
| --- | --- | --- |
| A | Data foundation and statistical audit | Complete |
| B | Predictive modelling: ETA regression, cancellation classifier, neural network | Complete |
| C | Segmentation, anomaly detection and recommendation | Complete |
| D | Support assistant | Complete |
| E | Serving, MLOps and responsible AI | Complete |

## Tech Stack

- **Python:** 3.12.10
- **Main libraries (Part A):** numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1
- **Added in Part B:** xgboost 3.4.1, imbalanced-learn 0.14.2, shap 0.54.1, torch 2.15.0 (CPU)
- **Part C:** no new libraries; the recommender is written with NumPy and pandas
- **Added in Part D:** transformers 5.27.0, sentence-transformers 6.3.0, chromadb 1.5.9, rank-bm25 0.2.2
- **Added in Part E:** fastapi 0.168.1, uvicorn 0.56.0, pydantic 2.14.4, httpx2 2.18.1 (for the FastAPI test client), Docker
- All exact versions are pinned in `requirements.txt`, taken from `pip freeze` on the development PC.

## Free-Tool Choices

Every tool in this project is free and runs locally. No API key, token, account or paid plan is used; the three Hugging Face models are downloaded without an account the first time they are needed.

| Component | Used in | My choice |
| --- | --- | --- |
| Local language model | Part D | `Qwen/Qwen2.5-0.5B-Instruct` on CPU with greedy decoding (about 1 GB download). Setting `ZOMATO_LLM=stub` switches to deterministic keyword rules, so the scripts also run without the model. |
| Sentence embeddings | Part D | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, normalised) |
| Cross-encoder re-ranker | Part D | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Keyword retrieval | Part D | BM25 (`rank-bm25`) |
| Vector store | Part D | ChromaDB, persistent collection in `chroma_store/` with cosine distance |
| Docker | Part E | Docker Desktop; image `python:3.12-slim` with CPU-only PyTorch. Without Docker, the same API runs with `uvicorn` (see Running the API). |

## Project Setup

**Environment:** Python 3.12, VS Code

Create a virtual environment, activate it and install the pinned libraries. On Windows (PowerShell):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

On macOS and Linux, activate with `source .venv/bin/activate` instead; the other two commands are the same.

The extra index supplies the CPU-only build of PyTorch. Without it, `pip` on Linux downloads the much larger GPU build with its NVIDIA libraries; the project never uses a GPU. `uvloop` is installed on macOS and Linux only, because `requirements.txt` marks it as not needed on Windows.

## How to Reproduce the Results

Run every command from the project root folder, in this order, with the project root on the Python path so that `src`, `app`, `guardrails` and `mlops` can be imported: in PowerShell run `$env:PYTHONPATH = "."` once per terminal; in bash put `PYTHONPATH=.` in front of each command (for example `PYTHONPATH=. python scripts/partB_eta.py`). Each script also adds the project root to the path itself, so the commands below work as written either way.

### 1. Generate the datasets

```bash
python data/generate_data.py
```

Prints: 12,400 raw order rows, 12,000 unique order IDs and 400 duplicates, and writes all datasets into `data/`.

### 2. Part A: cleaning, split, analysis and hypothesis tests

```bash
python scripts/partA_clean_and_audit.py
```

Prints: the cleaned row count (11,960), the outlier counts (124 in train, 30 in test) and the maximum NumPy vs pandas difference (0). Writes the train and test files into `data/` and the report `reports/partA_data_audit.md`.

### 3. Part B: predictive modelling

Run the three stages in this order. Stage 3 loads the pipeline that Stage 2 saves.

```bash
python scripts/partB_eta.py
python scripts/partB_cancel.py
python scripts/partB_neural.py
```

- `partB_eta.py` (about 1.5 minutes) prints the baseline test RMSE (14.7496 minutes) and the experiment log, whose FINAL row is Lasso with a test RMSE of 5.5793 minutes (target met). Writes `experiments/experiment_log.csv` and `models/eta_pipeline.joblib`.
- `partB_cancel.py` (about 30 seconds) prints the five-approach comparison (default logistic regression best, CV PR-AUC 0.2595) and the cost-based threshold of 0.10 (test cost INR 5,468 per 1,000 orders). Writes `models/cancel_threshold.json` and `models/cancel_pipeline.joblib`.
- `partB_neural.py` (about 15 seconds) prints the epoch table (best epoch 10, early stopping after epoch 18) and the test comparison with logistic regression. Writes `models/cancel_mlp.pt`.

The results are explained in `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md` and `reports/partB_neural_challenger.md`.

### 4. Part C: segmentation, anomaly detection and recommendation

```bash
python scripts/partC_customer_intelligence.py
```

Prints: the K-Means table for K = 2 to 7 (chosen K = 3, Dunn index 0.3342), the three segment profiles (338, 842 and 620 customers), the PCA variance table (three components needed for 95%), the anomaly-detection scores (F1: z-score 1.0000, IQR 0.8696, Isolation Forest 0.9750), the contamination sweep, and the recommender's test RMSE (1.0055 against 1.1751 for the global mean) with the top 5 restaurants for users 1, 2 and 3. The results are explained in `reports/partC_customer_intelligence.md`.

### 5. Part D: support assistant

Run `partD_build_index.py` before the three scripts that read the index (retrieval, answers and judge). The first run downloads the language model and the two retrieval models.

```bash
python scripts/partD_triage.py
python scripts/partD_build_index.py
python scripts/partD_retrieval_eval.py
python scripts/partD_rag_answers.py
python scripts/partD_guardrails.py
python scripts/partD_judge_eval.py
```

- `partD_triage.py` (about 10 minutes on CPU) prints the accuracy of the zero-shot and few-shot prompts on 100 tickets (0.85 and 0.96, no invalid outputs), with per-class precision and recall and both confusion matrices.
- `partD_build_index.py` prints 18 chunks (one per policy, 384-dimensional unit vectors) and the top three policies for a demo question, and writes the Chroma index into `chroma_store/`.
- `partD_retrieval_eval.py` prints the rank of the expected policy for each of the 16 golden questions and the Hit Rate@3 and MRR of the four retrievers (best Hit Rate@3: hybrid 0.9375; best MRR: re-rank 0.8605).
- `partD_rag_answers.py` prints the threshold sweep (chosen 0.45: 19 of 24 correct decisions), the 16 golden answers and the refusals of all 11 out-of-scope questions.
- `partD_guardrails.py` (about 2 minutes) prints the injection results for 20 messages (Level 1 precision 0.64, recall 0.70), the harmful-content decisions for 7 messages and the output guard before and after for 8 replies.
- `partD_judge_eval.py` (about 9 minutes) prints the judge scores for the 16 golden answers (mean accuracy 3.00), the component-wise failure table and the human check (mean absolute difference 2.375).

The results are explained in `reports/partD_support_assistant.md`.

### 6. Part E: serving, MLOps and responsible AI

These use the saved Part B models and the Part D index.

```bash
python tests/api_checks.py
python scripts/partE_load_test.py
python mlops/pipeline_gates.py
python mlops/pipeline_gates.py --constant-column items
python mlops/drift.py
python scripts/partE_responsible_ai.py
```

- `tests/api_checks.py` prints a pass line for every check and exits with status 0: API predictions equal the offline pipelines (largest difference 1.1e-16), five invalid bodies return 422 and the injection attempt is refused.
- `partE_load_test.py` sends 200 prediction requests and prints 0 errors, the latency P50, P95 and P99 (10.000, 11.279 and 12.126 ms on the development PC) and 20 lines of `logs/predictions.jsonl`.
- `pipeline_gates.py` prints every release check as PASS and exits with status 0. With `--constant-column items` it prints "RELEASE BLOCKED" with the reason and exits with status 1. Check the status with `$LASTEXITCODE` in PowerShell or `echo $?` in bash.
- `drift.py` prints the KS and PSI table for the test set (no drift) and for a shifted copy (`distance_km` PSI 4.8945 and `weather` PSI 0.2330, both flagged).
- `partE_responsible_ai.py` prints the fairness table by city (selection ratio 0.6471, flagged as below 0.80), the privacy classes for all 38 columns and the human-oversight bands (821.9, 143.8 and 34.3 orders per 1,000).

The results are explained in `reports/partE_serving_and_responsible_ai.md`, and the full terminal output is in `docs/verification_log.md`.

## Results Summary

### Part A: Data Foundation and Statistical Audit (complete)

Full report: `reports/partA_data_audit.md`

- **Cleaning:** 400 exact duplicates and 40 impossible orders (0 items or negative distance) were removed, leaving 11,960 orders. The text "NA" in `weather` was turned into a real missing value, both date formats were parsed with their own format string, and city names were standardised.
- **Split:** 80/20 train/test split with seed 42, stratified on `cancelled` (9,568 train rows, 2,392 test rows). The split was done before any statistic was calculated.
- **No data leakage:** medians, the weather mode and the outlier fences were learned from the training set only and then applied to the test set.
- **Outliers:** 124 training orders and 30 test orders are flagged as unusually large, and are kept for Part C.
- **Key findings:**
  - Rain adds about 6 minutes to delivery time on average (51.5 vs 57.5 minutes), and the difference is statistically significant.
  - Delivery time does not differ significantly between the five cities (p = 0.559).
  - Cash on delivery orders are cancelled 13.6% of the time, compared with about 5% for other payment modes; this is an association, not proof of cause.
  - The 95% confidence interval for the mean delivery time is 53.6 to 54.2 minutes.

### Part B: Predictive Modelling (complete)

Full reports: `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, `reports/partB_neural_challenger.md`

- **No test-set choices:** every choice (k, penalty strength, model, approach, threshold, number of epochs) was made with cross-validation, a validation split or out-of-fold predictions on the training set. The test set was only used to report final figures.
- **Leakage register:** `refund_issued`, `delivery_time_min` (for cancellation) and `prep_time_min` are not used as inputs. `rider_load` is kept because the estimate and the risk score are computed once a rider is assigned.
- **Stage 1, delivery time:** Lasso regression gives a test RMSE of 5.58 minutes against a baseline of 14.75 minutes (62% lower; the target was 30%). The estimate is typically off by about 4 minutes (MAE 4.15). The least reliable orders are those without a distance (RMSE 14.17).
- **Stage 2, cancellation risk:** only 6.5% of orders are cancelled, so models are judged by PR-AUC, not accuracy. Default logistic regression was best (CV PR-AUC 0.2595, a near-tie with random forest). A threshold of 0.10, chosen by business cost, catches 90 of 157 test cancellations and costs INR 5,468 per 1,000 orders instead of INR 7,274 at 0.5. The main risk drivers are rider load, cash on delivery, order value and distance.
- **Stage 3, neural network:** a PyTorch network (29 -> 64 -> 32 -> 1, 4,225 parameters) reached a test PR-AUC of 0.295 against 0.326 for logistic regression, at a higher cost. Logistic regression is the model to serve.

### Part C: Segmentation, Anomaly Detection and Recommendation (complete)

Full report: `reports/partC_customer_intelligence.md`

- **Segments:** K-Means on the four standardised behaviour columns gives three segments (K = 3 has both the clear elbow and the highest Dunn index, 0.3342): late-night premium spenders (338 customers), occasional low spenders (842) and frequent promo-driven regulars (620), each with a business action.
- **PCA:** two components keep 93.9% of the variance, so three are needed for 95%.
- **Anomalies:** of the three methods, the z-score rule scored F1 1.0000, Isolation Forest 0.9750 and the IQR rule 0.8696. I would deploy the IQR rule: it caught all 120 injected orders, needs no setting tied to the unknown anomaly rate and its fence barely moves when anomalies are present, while the z-score cut-off is pulled from INR 2,056 to INR 9,183 by the anomalies themselves.
- **Recommendation:** item-based collaborative filtering, written from scratch, has a test RMSE of 1.0055 against 1.1751 for the global mean (14.4% lower) on a matrix that is 91.78% empty. The top 5 for users 1 and 2 match the brief's reference run.

### Part D: Support Assistant (complete)

Full report: `reports/partD_support_assistant.md`

- **Triage:** with a local 0.5B language model, one example per category raised accuracy on 100 tickets from 0.85 (zero-shot) to 0.96 (few-shot); every reply was valid JSON.
- **Retrieval:** of four retrievers on 16 golden questions, hybrid (dense + BM25) found the right policy in the top three most often (0.9375) and the cross-encoder re-ranker put it first most often (MRR 0.8605), so the assistant uses the re-ranker. Both failures traced to different wording between customer and policy.
- **Grounded answers:** a cosine-similarity threshold of 0.45 makes 19 of 24 decisions correctly: every out-of-scope question is refused, at the cost of refusing 5 answerable golden questions.
- **Guardrails:** keyword injection checks reach precision 0.64 and recall 0.70; the 0.5B model adds no attack the keywords miss. Self-harm messages get a helpline reply, abuse is blocked, and the output guard masks phone, card and e-mail details and removes links outside `zomato.com`.
- **Evaluation:** the model judge gives a mean accuracy of 3.00, but my own check shows only 6 of 16 golden questions get a correct answer (mean absolute difference from my grades 2.375), so a 0.5B model is not a usable judge for policy answers.

### Part E: Serving, MLOps and Responsible AI (complete)

Full report: `reports/partE_serving_and_responsible_ai.md`; terminal output in `docs/verification_log.md`

- **API:** FastAPI serves the ETA model, the cancellation model and the support assistant; Pydantic rejects bad input with 422. API predictions equal the saved pipelines to 1.1e-16.
- **Docker:** the image builds from the pinned requirements with CPU-only PyTorch (3.33 GB) and gives the same predictions as Windows for the test order, to every printed digit.
- **Release gates:** data-quality, model and output checks pass on the real data; a copy with a constant column blocks the release with a non-zero exit status.
- **Monitoring:** every prediction is logged as one JSON line with no identifiers; a counter, a gauge and latency percentiles are kept (P95 11.3 ms over 200 requests).
- **Drift:** KS and PSI show no drift on the test set; a shifted copy (+4 km, more heavy rain) is flagged on `distance_km` (PSI 4.89) and `weather` (PSI 0.23).
- **Responsible AI:** the cancellation flag rate differs by city (selection ratio 0.6471, below the 0.80 rule of thumb, flagged for review); every column is classified for privacy; two model cards, five decision records and a three-band human-oversight table are in `docs/`.

## Running the API

For a new engineer, after the project setup above. The saved models are already in `models/`, so nothing needs to be trained first.

1. Build the support assistant's index once (the first time, this also downloads the retrieval models):

   ```bash
   python scripts/partD_build_index.py
   ```

2. Start the API from the project root, with the virtual environment active:

   ```bash
   uvicorn app.main:app --port 8000
   ```

   Wait for "Application startup complete". The interactive documentation, where every endpoint can be tried from the browser, is at `http://127.0.0.1:8000/docs`

3. Send a test request from a second terminal (PowerShell):

   ```powershell
   $body = @{ restaurant_id = 12; order_ts = "2026-12-17 20:15:00"; city = "Bengaluru"; items = 3; order_value_inr = 640; distance_km = 5.2; rider_load = 2; weather = "rain"; payment_mode = "upi"; promo_used = 1 } | ConvertTo-Json
   Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/eta -ContentType "application/json" -Body $body | Format-List
   ```

   or with curl on macOS and Linux:

   ```bash
   curl -X POST http://127.0.0.1:8000/predict/eta -H "Content-Type: application/json" -d '{"restaurant_id": 12, "order_ts": "2026-12-17 20:15:00", "city": "Bengaluru", "items": 3, "order_value_inr": 640, "distance_km": 5.2, "rider_load": 2, "weather": "rain", "payment_mode": "upi", "promo_used": 1}'
   ```

   The answer is `eta_minutes` 69.33038628218635 from model `Lasso-1b2d361d1250`.

4. Stop the API with Ctrl+C.

| Method | Path | What it returns |
| --- | --- | --- |
| GET | `/` | a welcome message |
| GET | `/health` | `{"status": "ok"}` |
| GET | `/info` | model names, versions, features and the cancellation threshold |
| GET | `/metrics` | prediction and error counts, flagged share and latency percentiles |
| POST | `/predict/eta` | estimated delivery time in minutes |
| POST | `/predict/cancel-risk` | cancellation probability, the 0/1 flag and the threshold (0.10) |
| POST | `/support/ask` | the assistant's answer to `{"question": "..."}`, with its source policy and guardrail decisions |

Both prediction endpoints take the same body: `restaurant_id`, `order_ts`, `city` (Bengaluru, Delhi, Hyderabad, Mumbai or Pune), `items` (1 to 50), `order_value_inr`, `payment_mode` (upi, card, cod or wallet) and `promo_used` (0 or 1) are required; `distance_km`, `rider_load` and `weather` (clear, rain or heavy_rain) may be left out. Unknown fields are rejected. Every prediction is logged to `logs/predictions.jsonl`, which stays out of Git.

**With Docker.** From the project root, with Docker Desktop running:

```bash
docker build -t zomato-api .
docker run -p 8000:8000 zomato-api
```

The first build took about 15 minutes on the development PC. The same requests then work on port 8000. The Chroma index is not part of the image, so in the container `/support/ask` refuses every question with "retrieval unavailable"; the prediction endpoints work as above.

## Dataset Details

All generated datasets are stored in the `data/` directory.

### 1. orders.csv

This is the main dataset used for the project. It contains order-level information, including customer details, restaurant details, order value, delivery information and cancellation status.

The raw file contains 12,400 rows, including 400 duplicate records. It also contains some intentionally introduced data-quality issues, which are handled in Part A.

#### Data Dictionary — orders.csv

| Column | Description | Data-quality issue in the raw file |
| --- | --- | --- |
| order_id | Unique order identifier | 400 rows are exact duplicates |
| customer_id | Customer who placed the order (joins to customers.csv) | - |
| restaurant_id | Restaurant associated with the order (joins to restaurants.csv) | - |
| order_ts | Date and time when the order was placed | Stored as text in two formats: YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM |
| city | City associated with the order | Mixed upper/lower case, extra spaces, and "Bangalore" instead of "Bengaluru" |
| items | Number of items in the order | 25 orders have 0 items |
| order_value_inr | Total order value in INR | Some values are stored as text, such as "INR 1,240" |
| distance_km | Delivery distance in kilometres | Some missing values; 15 negative values |
| prep_time_min | Restaurant preparation time in minutes | Some missing values |
| rider_load | Number of orders already assigned to the rider | Some missing values |
| weather | Weather condition: clear, rain or heavy_rain | Missing values written as the text "NA" |
| payment_mode | Payment method used: upi, card, cod or wallet | - |
| promo_used | Whether a promotional offer was used (1 = yes, 0 = no) | - |
| delivery_time_min | Total delivery time in minutes (target for the ETA model in Part B) | - |
| cancelled | Whether the order was cancelled (1 = yes, 0 = no; target for the cancellation model in Part B) | - |
| refund_issued | Whether a refund was issued (1 = yes, 0 = no); recorded after the order outcome | - |

### 2. Other Datasets

- **restaurants.csv** - Restaurant information, including cuisine, rating, average preparation time and price tier (1 to 3).
- **customers.csv** - Customer information, including city, monthly orders, average order value and ordering behaviour.
- **interactions.csv** - User and restaurant ratings (1 to 5) used for recommendation-related analysis. Its `user_id` belongs to a separate rating dataset, not the customer table.
- **tickets.csv** - Customer support tickets with complaint descriptions and one of six categories.
- **anomaly_truth.csv** - Contains the order IDs of the 120 deliberately generated anomalous orders. This is used only to evaluate anomaly detection.
- **help_center.json** - Help-centre documents containing policy IDs and their corresponding text.
- **golden_set.json** - Sample customer questions with expected document IDs, used to evaluate information retrieval.

## Data Generation Summary

| Dataset | Records |
| --- | ---: |
| Orders (raw) | 12,400 |
| Unique orders | 12,000 |
| Restaurants | 240 |
| Customers | 1,800 |
| Interactions | 19,694 |
| Support tickets | 600 |
| Help-centre documents | 18 |
| Golden evaluation questions | 16 |

## Project Structure

Layout of the repository. `chroma_store/` and `logs/` are created when the scripts run and are kept out of Git.

```text
Zomato_Order_Intelligence_Platform/
|
|-- app/
|   |-- __init__.py
|   |-- main.py
|   |-- schemas.py
|   |-- serving.py
|   |-- support.py
|   |-- llm.py
|   |-- triage.py
|   |-- retrieval.py
|   |-- rag.py
|   `-- judge.py
|
|-- data/
|   |-- generate_data.py
|   |-- orders.csv
|   |-- customers.csv
|   |-- restaurants.csv
|   |-- interactions.csv
|   |-- tickets.csv
|   |-- anomaly_truth.csv
|   |-- help_center.json
|   |-- golden_set.json
|   |-- oos_questions.json
|   |-- human_accuracy_grades.json
|   |-- orders_cleaned.csv
|   |-- train.csv
|   |-- test.csv
|   |-- train_imputed.csv
|   `-- test_imputed.csv
|
|-- docs/
|   |-- verification_log.md
|   |-- model_card_eta.md
|   |-- model_card_cancel_risk.md
|   `-- decisions.md
|
|-- experiments/
|   `-- experiment_log.csv
|
|-- guardrails/
|   |-- __init__.py
|   |-- input_guard.py
|   `-- output_guard.py
|
|-- mlops/
|   |-- __init__.py
|   |-- monitoring.py
|   |-- pipeline_gates.py
|   `-- drift.py
|
|-- models/
|   |-- eta_pipeline.joblib
|   |-- cancel_pipeline.joblib
|   |-- cancel_threshold.json
|   `-- cancel_mlp.pt
|
|-- prompts/
|   |-- triage_zero_shot.txt
|   |-- triage_few_shot.txt
|   |-- rag_answer.txt
|   |-- injection_check.txt
|   |-- injection_check_few_shot.txt
|   `-- judge_rubric.txt
|
|-- reports/
|   |-- partA_data_audit.md
|   |-- partB_eta_model.md
|   |-- partB_cancel_risk.md
|   |-- partB_neural_challenger.md
|   |-- partC_customer_intelligence.md
|   |-- partD_support_assistant.md
|   `-- partE_serving_and_responsible_ai.md
|
|-- scripts/
|   |-- partA_clean_and_audit.py
|   |-- partB_eta.py
|   |-- partB_cancel.py
|   |-- partB_neural.py
|   |-- partC_customer_intelligence.py
|   |-- partD_triage.py
|   |-- partD_build_index.py
|   |-- partD_retrieval_eval.py
|   |-- partD_rag_answers.py
|   |-- partD_guardrails.py
|   |-- partD_judge_eval.py
|   |-- partE_load_test.py
|   `-- partE_responsible_ai.py
|
|-- src/
|   |-- cleaning.py
|   `-- features.py
|
|-- tests/
|   `-- api_checks.py
|
|-- .dockerignore
|-- .gitattributes
|-- .gitignore
|-- Dockerfile
|-- requirements.txt
`-- README.md
```

## File Descriptions

| File | Description |
| --- | --- |
| generate_data.py | Generates all synthetic project datasets using a fixed random seed. |
| orders.csv | Original raw order-level dataset. |
| orders_cleaned.csv | Order dataset after the four cleaning steps (11,960 rows). |
| train.csv | Training set (80%, 9,568 rows), stratified on `cancelled`, with the outlier flag. Missing values are kept. |
| test.csv | Test set (20%, 2,392 rows), stratified on `cancelled`, with the outlier flag. Missing values are kept. |
| train_imputed.csv | Training set with missing values filled using training statistics. |
| test_imputed.csv | Test set with missing values filled using the same training statistics. |
| customers.csv | Customer ordering behaviour information. |
| restaurants.csv | Restaurant attributes and preparation information. |
| interactions.csv | User-restaurant rating interactions. |
| tickets.csv | Customer support ticket information. |
| anomaly_truth.csv | Reference labels for generated anomalous orders. |
| help_center.json | Help-centre policy documents. |
| golden_set.json | Evaluation questions and expected document identifiers. |
| oos_questions.json | 11 out-of-scope questions (8 near-domain, 3 far-domain) used to choose the similarity threshold. |
| human_accuracy_grades.json | My own accuracy grades for 8 golden answers, compared with the judge in Part D. |
| src/cleaning.py | Reusable Part A cleaning, preprocessing, analysis and statistical functions. |
| scripts/partA_clean_and_audit.py | Entry point that runs the complete Part A pipeline. |
| reports/partA_data_audit.md | Part A report: cleaning log, split and outliers, pandas and NumPy tables, exploratory analysis, hypothesis tests and my analysis. |
| src/features.py | Feature engineering (`build_features`) and preprocessing (`make_preprocessor`) shared by all Part B models; `build_features` is the first step of every saved pipeline. |
| scripts/partB_eta.py | Part B Stage 1: delivery-time models, tuning, experiment log, error analysis and the saved ETA pipeline. |
| scripts/partB_cancel.py | Part B Stage 2: cancellation-risk models, cost-based threshold, SHAP explanations and the saved pipeline. |
| scripts/partB_neural.py | Part B Stage 3: PyTorch neural network and its comparison with the Stage 2 model. |
| experiments/experiment_log.csv | Every Stage 1 run with its settings, data version and scores; test figures only in the FINAL row. |
| models/eta_pipeline.joblib | Saved ETA pipeline (Lasso). |
| models/cancel_pipeline.joblib | Saved cancellation pipeline (logistic regression). |
| models/cancel_threshold.json | Cost-based cancellation threshold (0.10) and how it was chosen. |
| models/cancel_mlp.pt | Saved weights of the Stage 3 neural network. |
| reports/partB_eta_model.md | Stage 1 report: baseline, features, leakage register, models, tuning, error analysis and saved pipeline. |
| reports/partB_cancel_risk.md | Stage 2 report: imbalance, leakage audit, model comparison, tree rules, threshold, SHAP and saved pipeline. |
| reports/partB_neural_challenger.md | Stage 3 report: network, training, early stopping and the recommendation. |
| scripts/partC_customer_intelligence.py | Part C: K-Means segments and PCA, three anomaly detectors with the contamination sweep, and the item-based recommender. |
| reports/partC_customer_intelligence.md | Part C report: choice of K, segment profiles and actions, PCA, anomaly comparison, deployment choice and recommendations. |
| app/llm.py | Loads the local language model once and falls back to deterministic rules if it is not available. |
| app/triage.py | Ticket classifier: fills the prompt, calls the model and checks the JSON reply. |
| app/retrieval.py | Chunking, embeddings, the Chroma index and the dense, BM25, hybrid and re-ranked retrievers. |
| app/rag.py | Grounded answer: similarity threshold, re-ranked policy, answer prompt. |
| app/judge.py | Scores an answer on five dimensions with the model, or by word overlap if its reply is unreadable. |
| guardrails/input_guard.py | Two-level prompt-injection check and the harmful-content policy. |
| guardrails/output_guard.py | Removes links outside the allowed domains and masks card numbers, phone numbers and e-mail addresses. |
| prompts/ | The prompt files for triage (zero-shot and few-shot), grounded answers, the injection check (two versions) and the judge rubric. |
| scripts/partD_triage.py | Part D task 1: zero-shot and few-shot triage of 100 tickets. |
| scripts/partD_build_index.py | Part D task 2: builds the Chroma index in `chroma_store/`. |
| scripts/partD_retrieval_eval.py | Part D task 3: Hit Rate@3 and MRR of four retrievers on the golden questions. |
| scripts/partD_rag_answers.py | Part D task 4: threshold sweep and the grounded answers. |
| scripts/partD_guardrails.py | Part D task 5: injection, harmful-content and output-guard tests. |
| scripts/partD_judge_eval.py | Part D task 6: judge scores, failure table and the human check. |
| reports/partD_support_assistant.md | Part D report: triage, retrieval, threshold, guardrails and evaluation. |
| app/main.py | FastAPI application: loads the models at start-up and defines every endpoint. |
| app/schemas.py | Pydantic request and response bodies; invalid input is rejected with 422. |
| app/serving.py | Loads the saved pipelines, gives each a version and turns a request into predictions. |
| app/support.py | Runs a support question through the input guard, the content policy, the grounded answer and the output guard. |
| mlops/monitoring.py | Structured JSON logging, the prediction and error counters, the flagged-share gauge and latency percentiles. |
| mlops/pipeline_gates.py | Release gates for data quality, the models and their outputs; exits with status 1 if any check fails. |
| mlops/drift.py | KS test and PSI for the model inputs, on the test set and on a shifted copy. |
| tests/api_checks.py | API checks with the FastAPI test client; exits with status 0 only if every check passes. |
| scripts/partE_load_test.py | Sends 200 prediction requests and reports the metrics and latency percentiles. |
| scripts/partE_responsible_ai.py | Fairness by city, the privacy table and the human-oversight bands. |
| reports/partE_serving_and_responsible_ai.md | Part E report: API, Docker, release gates, monitoring, drift and responsible AI. |
| docs/verification_log.md | Terminal output of every Part E command. |
| docs/model_card_eta.md, docs/model_card_cancel_risk.md | Model cards: intended use, training data, metrics, limitations and ethical considerations. |
| docs/decisions.md | Five decision records and the risk register. |
| Dockerfile | Builds the API image: Python 3.12 slim, pinned requirements with CPU-only PyTorch, Uvicorn on port 8000. |
| .dockerignore | Keeps the virtual environment, Git history, local index, logs and documents out of the image. |
| .gitattributes | Keeps LF line endings for data files and marks model files as binary, so file fingerprints match on every OS. |
| .gitignore | Specifies files and directories that Git should exclude from version control. |
| requirements.txt | Exact versions of every Python package, from `pip freeze` on the development PC. |

## Notes

- All datasets are synthetic and generated for this project.
- The generator uses a fixed random seed, so the data can be reproduced.
- The data is split into train and test sets before any statistics are calculated, and medians, the weather mode and outlier fences are learned from the training set only, to avoid data leakage.
- `anomaly_truth.csv` is reserved for anomaly-detection evaluation.
- `golden_set.json` is reserved for retrieval evaluation.
- `refund_issued` is recorded after the order outcome, so it must not be used to predict cancellation; it would cause data leakage.
- Saved model files (`.joblib`, `.pt`) can run code when loaded; only load model files from a trusted source.
- Model file fingerprints (SHA-256) can differ between Windows and Linux because the compression library differs; the predictions are the same.
