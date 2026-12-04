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
|---|---|---|
| A | Data foundation and statistical audit | Complete |
| B | Predictive modelling: ETA regression, cancellation classifier, neural network | Work in progress |
| C | Segmentation, anomaly detection and recommendation | Planned |
| D | Support assistant | Planned |
| E | Serving, MLOps and responsible AI | Planned |

## Tech Stack

- **Python:** 3.12.10
- **Main libraries (Part A):** numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1
- All exact versions are pinned in `requirements.txt`. Libraries for later parts will be added there as each part is completed.

## Free-Tool Choices

Every tool in this project is free and runs locally. No API key, token or paid plan is used.

| Component | Used in | My choice |
|---|---|---|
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

## How to Reproduce the Results

Run every command from the project root folder, in this order. Each script adds the project root to the Python path itself, so the commands work as written on Windows, macOS and Linux. The equivalent forms `PYTHONPATH=. python scripts/<name>.py` or `python -m scripts.<name>` also work.

**1. Generate the datasets**

```bash
python data/generate_data.py
```

Prints: 12,400 raw order rows, 12,000 unique order IDs and 400 duplicates, and writes all datasets into `data/`.

**2. Part A: cleaning, split, analysis and hypothesis tests**

```bash
python scripts/partA_clean_and_audit.py
```

Prints: the cleaned row count (11,960), the outlier counts (124 in train, 30 in test) and the maximum NumPy vs pandas difference (0). Writes the train and test files into `data/` and the report `reports/partA_data_audit.md`.

**3. Part B: predictive modelling**

Work in progress. Commands will be added when Part B is complete.

**4. Part C: segmentation, anomaly detection and recommendation**

Planned. Commands will be added when Part C is complete.

**5. Part D: support assistant**

Planned. Commands will be added when Part D is complete.

**6. Part E: serving, MLOps and responsible AI**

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

### Part B: Predictive Modelling

Work in progress.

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
|---|---|---|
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
|---|---:|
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
|
|-- reports/
|   `-- partA_data_audit.md
|
|-- scripts/
|   `-- partA_clean_and_audit.py
|
|-- src/
|   `-- cleaning.py
|
|-- .gitignore
|-- requirements.txt
`-- README.md
```

## File Descriptions

| File | Description |
|---|---|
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
| .gitignore | Specifies files and directories that Git should exclude from version control. |
| requirements.txt | Lists the Python dependencies required to install and run the project. |

## Notes

- All datasets are synthetic and generated for this project.
- The generator uses a fixed random seed, so the data can be reproduced.
- The data is split into train and test sets before any statistics are calculated, and medians, the weather mode and outlier fences are learned from the training set only, to avoid data leakage.
- `anomaly_truth.csv` is reserved for anomaly-detection evaluation.
- `golden_set.json` is reserved for retrieval evaluation.
- `refund_issued` is recorded after the order outcome, so it must not be used to predict cancellation; it would cause data leakage.