

# Zomato Order Intelligence Platform

## About the Project

This project is part of my AI/ML capstone. The idea is to work with food delivery data and build an order intelligence platform using Python and data analytics.

I'll be working through data cleaning, exploratory data analysis, statistical analysis, data integration and machine learning as part of the project.

The datasets are synthetic and are generated using a Python script with a fixed random seed (`2026`).

## Project Setup

**Environment:** Python 3.12, VS Code

Install the required libraries:

```bash
pip install -r requirements.txt
```

Generate the datasets:

```bash
python data/generate_data.py
```

## Dataset Details

All generated datasets are stored in the `data/` directory.

### 1. orders.csv

This is the main dataset used for the project. It contains order-level information, including customer details, restaurant details, order value, delivery information and cancellation status.

The raw file contains 12,400 rows, including 400 duplicate records. It also contains some intentionally introduced data-quality issues that will be handled during the cleaning stage.

| Column | Description |
|---|---|
| order_id | Unique order identifier |
| customer_id | Customer who placed the order |
| restaurant_id | Restaurant associated with the order |
| order_ts | Date and time when the order was placed |
| city | City associated with the order |
| items | Number of items in the order |
| order_value_inr | Total order value in INR |
| distance_km | Delivery distance in kilometres |
| prep_time_min | Restaurant preparation time in minutes |
| rider_load | Rider workload |
| weather | Weather condition |
| payment_mode | Payment method used |
| promo_used | Whether a promotional offer was used |
| delivery_time_min | Total delivery time in minutes |
| cancelled | Whether the order was cancelled |
| refund_issued | Whether a refund was issued |

### 2. Other Datasets

- **restaurants.csv** - Restaurant information, including cuisine, rating, average preparation time and price tier.
- **customers.csv** - Customer information, including city, monthly orders, average order value and ordering behaviour.
- **interactions.csv** - User and restaurant ratings used for recommendation-related analysis. Its `user_id` belongs to a separate rating dataset, not the customer table.
- **tickets.csv** - Customer support tickets with complaint descriptions and categories.
- **anomaly_truth.csv** - Contains order IDs of deliberately generated anomalous orders. This is intended for evaluation.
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

```text
Zomato_Order_Intelligence_Platform/
|
|-- data/
|   |-- generate_data.py
|   |-- orders.csv
|   |-- restaurants.csv
|   |-- customers.csv
|   |-- interactions.csv
|   |-- tickets.csv
|   |-- anomaly_truth.csv
|   |-- help_center.json
|   `-- golden_set.json
|
|-- docs/
|-- reports/
|-- scripts/
|-- src/
|
|-- .gitignore
|-- requirements.txt
`-- README.md
```

## Notes

- All datasets are synthetic and generated for this project.
- The generator uses a fixed random seed, so the data can be reproduced.
- `anomaly_truth.csv` is reserved for anomaly-detection evaluation.
- `golden_set.json` is reserved for retrieval evaluation.
- `refund_issued` needs to be handled carefully during predictive modelling because it may cause data leakage.