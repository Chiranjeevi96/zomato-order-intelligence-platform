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
| C | Segmentation, anomaly detection and recommendation | Planned |
| D | Support assistant | Planned |
| E | Serving, MLOps and responsible AI | Planned |

## Tech Stack

- **Python:** 3.12.10
- **Main libraries (Part A):** numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1
- **Added in Part B:** xgboost 3.4.1, imbalanced-learn 0.14.2, shap 0.54.1, torch 2.15.0 (CPU)
- All exact versions are pinned in `requirements.txt`. Libraries for later parts will be added there as each part is completed.

## Free-Tool Choices

Every tool in this project is free and runs locally. No API key, token or paid plan is used.

| Component | Used in | My choice |
| --- | --- | --- |
| Local language model | Part D | To be decided in Part D |
| Sentence embeddings | Part D | To be decided in Part D |
| Cross-encoder re-ranker | Part D | To be decided in Part D |
| Vector store | Part D | To be decided in Part D |
| Docker | Part E | To be decided in Part E |

## Project Setup

**Environment:** Python 3.12, VS Code

Create a virtual environment and install the required libraries:

```bash
python -m venv .venv
pip install -r requirements.txt
```

Activate the environment before installing: `.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on macOS and Linux.
On Windows and macOS, `pip install` gets the CPU build of PyTorch automatically. On Linux, the default PyTorch download is the larger GPU build (it also runs on a CPU); to install the smaller CPU-only build first, run `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu` and then `pip install -r requirements.txt`.

## How to Reproduce the Results

Run every command from the project root folder, in this order. Each script adds the project root to the Python path itself, so the commands work as written on Windows, macOS and Linux. The equivalent forms `PYTHONPATH=. python scripts/<name>.py` or `python -m scripts.<name>` also work.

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

Planned. Commands will be added when Part C is complete.

### 5. Part D: support assistant

Planned. Commands will be added when Part D is complete.

### 6. Part E: serving, MLOps and responsible AI**

Planned. Commands will be added when Part E is complete.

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

### Part C: Segmentation, Anomaly Detection and Recommendation

Planned.

### Part D: Support Assistant

Planned.

### Part E: Serving, MLOps and Responsible AI

Planned.

## Running the API

Planned for Part E. This section will explain how a new engineer starts the API and sends a test request.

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

Current layout (folders for Parts B to E will be added as each part is completed):

```text
Zomato_Order_Intelligence_Platform/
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
|   |-- orders_cleaned.csv
|   |-- train.csv
|   |-- test.csv
|   |-- train_imputed.csv
|   `-- test_imputed.csv
|-- experiments/
|   `-- experiment_log.csv
|
|-- models/
|   |-- eta_pipeline.joblib
|   |-- cancel_pipeline.joblib
|   |-- cancel_threshold.json
|   `-- cancel_mlp.pt
|
|-- reports/
|   |-- partA_data_audit.md
|   |-- partB_eta_model.md
|   |-- partB_cancel_risk.md
|   `-- partB_neural_challenger.md
|
|-- scripts/
|   |-- partA_clean_and_audit.py
|   |-- partB_eta.py
|   |-- partB_cancel.py
|   `-- partB_neural.py
|
|-- src/
|   |-- cleaning.py
|   `-- features.py
|
|-- .gitattributes
|-- .gitignore
|-- requirements.txt
`-- README.md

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
| .gitattributes | Keeps LF line endings for data files and marks model files as binary, so file fingerprints match on every OS. |
| .gitignore | Specifies files and directories that Git should exclude from version control. |
| requirements.txt | Lists the Python dependencies required to install and run the project. |

## Notes

- All datasets are synthetic and generated for this project.
- The generator uses a fixed random seed, so the data can be reproduced.
- The data is split into train and test sets before any statistics are calculated, and medians, the weather mode and outlier fences are learned from the training set only, to avoid data leakage.
- `anomaly_truth.csv` is reserved for anomaly-detection evaluation.
- `golden_set.json` is reserved for retrieval evaluation.
- `refund_issued` is recorded after the order outcome, so it must not be used to predict cancellation; it would cause data leakage.
- Saved model files (`.joblib`, `.pt`) can run code when loaded; only load model files from a trusted source.
- Model file fingerprints (SHA-256) can differ between Windows and Linux because the compression library differs; the predictions are the same.
