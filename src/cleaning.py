"""Zomato Order Intelligence Platform - Part A analysis pipeline.

This module implements the data-cleaning, audit, split, outlier,
imputation, Pandas, NumPy, EDA, and hypothesis-testing tasks in Part A.

Run from the project root with:
    python scripts/partA_clean_and_audit.py
(that script calls main() below; "python src/cleaning.py" works too).

All modelling-related statistics and tests use the imputed training set only.
The test set is kept separate and is never used to fit preprocessing values.
"""

import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import (
    chi2_contingency,
    f_oneway,
    kruskal,
    mannwhitneyu,
    shapiro,
    ttest_ind,
)
from sklearn.model_selection import train_test_split


# =====================================================================
# 1. PROJECT CONFIGURATION AND FILE PATHS
# =====================================================================

# Resolve the project root from this file's location (project/src/cleaning.py).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Raw and cleaned datasets.
RAW_ORDERS_PATH = DATA_DIR / "orders.csv"
CLEANED_ORDERS_PATH = DATA_DIR / "orders_cleaned.csv"

# Lookup datasets for Task 5.
RESTAURANTS_PATH = DATA_DIR / "restaurants.csv"
CUSTOMERS_PATH = DATA_DIR / "customers.csv"

# Task 4 outputs: flagged, non-imputed split files.
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

# Task 4 outputs: imputed split files.
TRAIN_IMPUTED_PATH = DATA_DIR / "train_imputed.csv"
TEST_IMPUTED_PATH = DATA_DIR / "test_imputed.csv"

# The brief names ONE Part A report; every section is written into it.
AUDIT_REPORT_PATH = REPORTS_DIR / "partA_data_audit.md"
REPORT_TITLE = "# Part A - Data foundation and statistical audit"
OWN_WORDS_MARKER = "_(write it here)_"

# The assessment defines missing-value audit counts across these four columns.
MISSING_AUDIT_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]

# Reproducibility and acceptance settings from the assessment.
RANDOM_STATE = 42
TEST_SIZE = 0.20
SIGNIFICANCE_LEVEL = 0.05
SHAPIRO_SAMPLE_SIZE = 500
NUMPY_PANDAS_TOLERANCE = 1e-6

# Reference counts quoted in the brief. Used for comparison only, never asserted,
# because the brief allows small library-version differences.
REFERENCE_ROW_COUNTS = [12400, 12000, 12000, 12000, 11960]
REFERENCE_MISSING_COUNTS = [1245, 1200, 1440, 1440, 1437]

# Columns that are IDs, the target, outcomes or derived flags - not features.
NON_FEATURE_COLUMNS = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "is_value_outlier",
]


# =====================================================================
# 2. LOAD THE RAW DATASET
# =====================================================================

def load_raw_orders(file_path: Path) -> pd.DataFrame:
    """Load the raw orders CSV while preserving literal text 'NA'."""

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    # Empty strings become missing values; text such as 'NA' remains text
    # until the string-standardisation cleaning step explicitly converts it.
    data = pd.read_csv(
        file_path,
        keep_default_na=False,
        na_values=[""],
    )

    print(f"Dataset loaded: {file_path.name}")
    print(f"Raw dataset shape: {data.shape}")
    return data


# =====================================================================
# 3. TASK 2 - CLEANING STEP 1: REMOVE EXACT DUPLICATES
# =====================================================================

def remove_exact_duplicates(data: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows, keeping the first occurrence."""

    initial_rows = len(data)
    cleaned_data = data.drop_duplicates(keep="first").copy()
    removed_rows = initial_rows - len(cleaned_data)

    print(f"Duplicate rows removed: {removed_rows}")
    return cleaned_data


# =====================================================================
# 4. TASK 2 - CLEANING STEP 2: STANDARDISE STRINGS
# =====================================================================

def standardize_strings(data: pd.DataFrame) -> pd.DataFrame:
    """Strip text whitespace, standardise city names, and convert weather NA."""

    cleaned_data = data.copy()

    # Strip leading and trailing whitespace from all string columns.
    for column in cleaned_data.columns:
        if pd.api.types.is_string_dtype(cleaned_data[column].dtype):
            cleaned_data[column] = cleaned_data[column].str.strip()

    # Convert city names to title case and map Bangalore to Bengaluru.
    cleaned_data["city"] = (
        cleaned_data["city"]
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )

    # Only now convert the literal text 'NA' in weather to a true missing value.
    cleaned_data["weather"] = cleaned_data["weather"].replace("NA", pd.NA)

    print("String standardisation completed.")
    print(
        "Unique cities:",
        sorted(cleaned_data["city"].dropna().unique()),
    )
    print(
        "Missing weather values:",
        int(cleaned_data["weather"].isna().sum()),
    )
    return cleaned_data


# =====================================================================
# 5. TASK 2 - CLEANING STEP 3: CORRECT DATA TYPES
# =====================================================================

def correct_data_types(data: pd.DataFrame) -> pd.DataFrame:
    """Convert order values to float and parse both timestamp formats."""

    corrected_data = data.copy()

    # Remove the currency prefix and thousands separators before conversion.
    corrected_data["order_value_inr"] = pd.to_numeric(
        corrected_data["order_value_inr"]
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="raise",
    ).astype(float)

    # The dataset contains DD/MM/YYYY HH:MM and YYYY-MM-DD HH:MM strings.
    raw_timestamps = corrected_data["order_ts"].astype("string").str.strip()
    day_first_mask = raw_timestamps.str.contains("/", na=False)

    # Create a datetime series first; assigning datetime values directly to a
    # string-typed source column can cause dtype assignment errors.
    parsed_timestamps = pd.Series(
        pd.NaT,
        index=corrected_data.index,
        dtype="datetime64[ns]",
    )

    # Parse day-first timestamps with their explicit format.
    parsed_timestamps.loc[day_first_mask] = pd.to_datetime(
        raw_timestamps.loc[day_first_mask],
        format="%d/%m/%Y %H:%M",
        errors="raise",
    )

    # Parse year-first timestamps with their explicit format.
    parsed_timestamps.loc[~day_first_mask] = pd.to_datetime(
        raw_timestamps.loc[~day_first_mask],
        format="%Y-%m-%d %H:%M",
        errors="raise",
    )

    corrected_data["order_ts"] = parsed_timestamps

    print("Data type correction completed.")
    print("Order value dtype:", corrected_data["order_value_inr"].dtype)
    print("Timestamp dtype:", corrected_data["order_ts"].dtype)
    return corrected_data


# =====================================================================
# 6. TASK 2 - CLEANING STEP 4: REMOVE IMPOSSIBLE RECORDS
# =====================================================================

def remove_impossible_records(data: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with zero items or negative distance; retain missing distance."""

    initial_rows = len(data)

    # Missing distance values are not negative and therefore are retained.
    invalid_mask = (data["items"] == 0) | (data["distance_km"] < 0)
    cleaned_data = data.loc[~invalid_mask].copy()

    print(f"Impossible records removed: {initial_rows - len(cleaned_data)}")
    return cleaned_data


# =====================================================================
# 7. TASK 2 - CLEANING AUDIT METRICS AND REPORT
# =====================================================================

def get_audit_metrics(stage: str, data: pd.DataFrame) -> dict:
    """Capture row count and missing-cell count for the four audit columns."""

    missing_count = int(data[MISSING_AUDIT_COLUMNS].isna().sum().sum())
    return {
        "Cleaning stage": stage,
        "Rows": len(data),
        "Missing values": missing_count,
    }


def log_audit_stage(
    stage: str,
    data: pd.DataFrame,
    audit_records: list[dict],
) -> None:
    """Store and print the audit metrics after one cleaning stage."""

    metrics = get_audit_metrics(stage, data)
    audit_records.append(metrics)
    print(
        f"{stage}: Rows = {metrics['Rows']}, "
        f"Missing values = {metrics['Missing values']}"
    )


def build_cleaning_log_markdown(audit_records: list[dict]) -> str:
    """Return the audit table: the four cleaning steps plus the task 4 steps."""

    lines = [
        "## 1. Cleaning-step log (tasks 2 to 4)",
        "",
        "| Cleaning stage | Row count | Missing values | Matches the brief's reference run |",
        "|---|---:|---:|---|",
    ]

    for position, record in enumerate(audit_records):
        if position < len(REFERENCE_ROW_COUNTS):
            matches = (
                "yes"
                if record["Rows"] == REFERENCE_ROW_COUNTS[position]
                and record["Missing values"] == REFERENCE_MISSING_COUNTS[position]
                else "NO - use your own figures and say so"
            )
        else:
            matches = "n/a (task 4 step, no reference value)"

        lines.append(
            f"| {record['Cleaning stage']} "
            f"| {record['Rows']} "
            f"| {record['Missing values']} "
            f"| {matches} |"
        )

    raw, step1, step2, step3, step4 = audit_records[:5]
    lines += [
        "",
        f"Duplicates removed: {raw['Rows'] - step1['Rows']}. "
        f"Missing cells rise by {step2['Missing values'] - step1['Missing values']} "
        "when the text NA becomes a real missing value. "
        f"Impossible rows removed: {step3['Rows'] - step4['Rows']}. "
        f"Cleaned row count after the four steps: {step4['Rows']}.",
        "",
    ]
    return "\n".join(lines)


# =====================================================================
# 8. TASK 2 - REQUIRED clean_orders(df) FUNCTION
# =====================================================================

def clean_orders(
    df: pd.DataFrame,
    audit_records: list[dict] | None = None,
) -> pd.DataFrame:
    """Run the four cleaning steps in order and log each audit checkpoint.

    The return value is still just the cleaned DataFrame. If a list is passed
    as audit_records, one record per stage is appended to it so the Part A
    script can write the audit table into the report. This function does not
    write any file.
    """

    if audit_records is None:
        audit_records = []

    # Raw data baseline.
    log_audit_stage("Raw dataset", df, audit_records)

    # Cleaning step 1: exact duplicate removal.
    cleaned_data = remove_exact_duplicates(df)
    log_audit_stage("After cleaning step 1", cleaned_data, audit_records)

    # Cleaning step 2: string standardisation and weather NA conversion.
    cleaned_data = standardize_strings(cleaned_data)
    log_audit_stage("After cleaning step 2", cleaned_data, audit_records)

    # Cleaning step 3: numeric and timestamp type correction.
    cleaned_data = correct_data_types(cleaned_data)
    log_audit_stage("After cleaning step 3", cleaned_data, audit_records)

    # Cleaning step 4: remove zero-item and negative-distance rows.
    cleaned_data = remove_impossible_records(cleaned_data)
    log_audit_stage("After cleaning step 4", cleaned_data, audit_records)

    return cleaned_data


# =====================================================================
# 9. TASK 3 - REQUIRED PLAIN ASSERTION CHECKS
# =====================================================================

def validate_cleaned_data(data: pd.DataFrame) -> None:
    """Run the plain assert statements specified by Part A Task 3."""

    expected_cities = {
        "Bengaluru",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Pune",
    }

    # The cleaned dataset must contain no exact duplicate rows.
    assert data.duplicated().sum() == 0, "Duplicate rows found."

    # Exactly the five required standardised city values must remain.
    assert set(data["city"].dropna().unique()) == expected_cities, (
        "Unexpected city values found."
    )

    # Every order must contain at least one item.
    assert (data["items"] >= 1).all(), "Items contains values below 1."

    # Distance must be strictly positive wherever a value is present.
    assert data["distance_km"].dropna().gt(0).all(), (
        "Non-positive distance found."
    )

    # Every timestamp must be parsed and non-missing.
    assert pd.api.types.is_datetime64_any_dtype(data["order_ts"]), (
        "Timestamp column is not datetime."
    )
    assert data["order_ts"].notna().all(), "Missing timestamps found."

    # All timestamps must fall within the assessment's inclusive window.
    start_date = pd.Timestamp("2026-01-01 00:00:00")
    end_date = pd.Timestamp("2026-04-30 23:59:00")
    assert data["order_ts"].between(
        start_date,
        end_date,
        inclusive="both",
    ).all(), "Timestamp outside the required date range."

    # Order value must be numeric.
    assert pd.api.types.is_numeric_dtype(data["order_value_inr"]), (
        "Order value is not numeric."
    )

    print("\nAll Part A assertion checks passed.")
    print(f"Cleaned row count: {len(data)}")
    # Compared with the brief's reference run, printed but not asserted: the
    # brief allows small library-version differences, and a failed assert would
    # stop the run instead of letting you report your own figure.
    print(
        "Reference-run count in the brief: 11960 -> "
        + ("matches" if len(data) == 11960 else "differs; report your own printed figure")
    )
    print(f"Final column count: {len(data.columns)}")
    print("Total missing cells across all columns:", int(data.isna().sum().sum()))


# =====================================================================
# 10. EXPORT CLEANED DATASET
# =====================================================================

def save_cleaned_data(data: pd.DataFrame, file_path: Path) -> None:
    """Save the cleaned dataset without writing the DataFrame index."""

    file_path.parent.mkdir(parents=True, exist_ok=True)
    # LF line endings on every OS, so the file's SHA-256 is identical on Windows, macOS and Linux.
    data.to_csv(file_path, index=False, lineterminator="\n") 
    print(f"\nCleaned dataset saved: {file_path}")
    print(f"Exported rows: {len(data)}")


# =====================================================================
# 11. TASK 4 - STRATIFIED TRAIN/TEST SPLIT
# =====================================================================

def split_train_test(
    cleaned_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the reproducible 80/20 split stratified on cancelled."""

    train_df, test_df = train_test_split(
        cleaned_data,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=cleaned_data["cancelled"],
    )

    # Check expected split sizes and that no source row is in both sets.
    assert len(train_df) + len(test_df) == len(cleaned_data), "Rows lost in the split."
    assert len(test_df) == int(np.ceil(TEST_SIZE * len(cleaned_data))), (
        "Unexpected test-set size."
    )
    assert set(train_df.index).isdisjoint(set(test_df.index)), (
        "Training and test rows overlap."
    )

    # Display cancellation proportions to verify stratification.
    distribution = pd.DataFrame(
        {
            "Full dataset": cleaned_data["cancelled"].value_counts(normalize=True),
            "Training": train_df["cancelled"].value_counts(normalize=True),
            "Testing": test_df["cancelled"].value_counts(normalize=True),
        }
    ).sort_index()

    print("\nTrain-test split completed.")
    print(f"Training rows: {len(train_df)}")
    print(f"Testing rows: {len(test_df)}")
    print("\nCancellation class proportions:")
    print(distribution)

    return train_df.copy(), test_df.copy()


# =====================================================================
# 12. TASK 4 - TRAINING-ONLY OUTLIER FENCES AND FLAGS
# =====================================================================

def calculate_iqr_fences(train: pd.DataFrame) -> tuple[float, float, float, float]:
    """Return (Q1, Q3, lower fence, upper fence) from TRAINING order values."""

    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    return q1, q3, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def flag_outliers(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit IQR fences on training order values and flag both datasets."""

    train_df = train.copy()
    test_df = test.copy()

    # Fit quartiles and IQR only on the training set to avoid leakage.
    q1, q3, lower_fence, upper_fence = calculate_iqr_fences(train_df)
    iqr = q3 - q1

    # Apply the same training-derived fences to train and test.
    train_df["is_value_outlier"] = (
        (train_df["order_value_inr"] < lower_fence)
        | (train_df["order_value_inr"] > upper_fence)
    ).astype(int)

    test_df["is_value_outlier"] = (
        (test_df["order_value_inr"] < lower_fence)
        | (test_df["order_value_inr"] > upper_fence)
    ).astype(int)

    # Keep all flagged rows; do not remove or cap extreme baskets.
    print("\nOutlier detection completed.")
    print(f"Q1: {q1}")
    print(f"Q3: {q3}")
    print(f"IQR: {iqr}")
    print(f"Lower fence: {lower_fence}")
    print(f"Upper fence: {upper_fence}")
    print(f"Training outliers: {int(train_df['is_value_outlier'].sum())}")
    print(f"Testing outliers: {int(test_df['is_value_outlier'].sum())}")

    # The flag is added; no records may be lost during flagging.
    assert len(train_df) == len(train)
    assert len(test_df) == len(test)

    return train_df, test_df


def save_train_test(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Save the flagged but not imputed train and test files."""

    train.to_csv(TRAIN_PATH, index=False, lineterminator="\n")
    test.to_csv(TEST_PATH, index=False, lineterminator="\n")
    print("\nTrain and test datasets saved.")
    print(f"Training file: {TRAIN_PATH}")
    print(f"Testing file: {TEST_PATH}")


# =====================================================================
# 13. TASK 4 - TRAINING-ONLY IMPUTATION
# =====================================================================

def learn_imputation_values(train: pd.DataFrame):
    """Learn numeric medians and the weather mode from the TRAINING set only."""

    numeric_columns = train.select_dtypes(include="number").columns
    medians = train[numeric_columns].median()
    weather_mode = train["weather"].mode(dropna=True).iloc[0]
    return numeric_columns, medians, weather_mode


def impute_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit numeric medians and weather mode on train; apply to both sets."""

    train_imputed = train.copy()
    test_imputed = test.copy()

    # Medians and the weather mode are learned from the training set only.
    numeric_columns, train_medians, weather_mode = learn_imputation_values(train)

    # Apply the training-derived medians to both datasets.
    train_imputed[numeric_columns] = train_imputed[numeric_columns].fillna(
        train_medians
    )
    test_imputed[numeric_columns] = test_imputed[numeric_columns].fillna(
        train_medians
    )

    # Apply the training-derived weather mode to both datasets.
    train_imputed["weather"] = train_imputed["weather"].fillna(weather_mode)
    test_imputed["weather"] = test_imputed["weather"].fillna(weather_mode)

    print("\nTraining-only imputation completed.")
    print("\nTraining-derived numeric medians:")
    for column in numeric_columns:
        if train[column].isna().any() or test[column].isna().any():
            print(f"{column}: {train_medians[column]}")
    print(f"\nTraining-derived weather mode: {weather_mode}")

    train_missing = int(train_imputed.isna().sum().sum())
    test_missing = int(test_imputed.isna().sum().sum())
    print("Remaining missing values in training:", train_missing)
    print("Remaining missing values in testing:", test_missing)

    # These assertions verify this dataset's expected imputation completion.
    assert train_missing == 0, "Training data still contains missing values."
    assert test_missing == 0, "Test data still contains missing values."

    return train_imputed, test_imputed


def save_imputed_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    """Save imputed datasets separately from the non-imputed split files."""

    train.to_csv(TRAIN_IMPUTED_PATH, index=False, lineterminator="\n")
    test.to_csv(TEST_IMPUTED_PATH, index=False, lineterminator="\n")
    print("\nImputed datasets saved successfully.")
    print(f"Training: {TRAIN_IMPUTED_PATH}")
    print(f"Testing: {TEST_IMPUTED_PATH}")


# =====================================================================
# 14. TASK 5 - PANDAS LEFT JOINS
# =====================================================================

def merge_training_data(train: pd.DataFrame) -> pd.DataFrame:
    """Left-join imputed training orders to restaurants and customers."""

    # Read lookup tables.
    if not RESTAURANTS_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {RESTAURANTS_PATH}")
    if not CUSTOMERS_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {CUSTOMERS_PATH}")

    restaurants = pd.read_csv(RESTAURANTS_PATH)
    customers = pd.read_csv(CUSTOMERS_PATH)

    # The orders data already has city. Drop customers.city to avoid
    # creating duplicate city columns (or a city_x/city_y pair).
    customers = customers.drop(columns=["city"], errors="raise")

    # First left join: add restaurant attributes.
    merged_data = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one",
    )

    # Second left join: add customer attributes.
    merged_data = merged_data.merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        validate="many_to_one",
    )

    # Assessment requires no training order to be left unmatched.
    assert not (merged_data["_merge_restaurant"] == "left_only").any(), (
        "Some restaurants were not matched."
    )
    assert not (merged_data["_merge_customer"] == "left_only").any(), (
        "Some customers were not matched."
    )
    assert len(merged_data) == len(train), (
        "Unexpected row count after joins."
    )

    print("\nPandas joins completed.")
    print(f"Merged dataset shape: {merged_data.shape}")
    print("\nRestaurant merge results:")
    print(merged_data["_merge_restaurant"].value_counts())
    print("\nCustomer merge results:")
    print(merged_data["_merge_customer"].value_counts())
    print("\nBoth joins passed validation.")

    return merged_data


# =====================================================================
# 15. TASK 5 - PANDAS BUSINESS AGGREGATIONS
# =====================================================================

def build_business_analysis(
    merged_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create city/weather metrics and per-city late-delivery percentages."""

    # Table A: mean delivery time, order count, cancellation rate by city/weather.
    city_weather_summary = (
        merged_data
        .groupby(["city", "weather"], as_index=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "size"),
            cancellation_rate_pct=("cancelled", lambda values: values.mean() * 100),
        )
        .sort_values(["city", "weather"])
        .reset_index(drop=True)
    )

    # Table B: percentage of orders in each city taking more than 60 minutes.
    late_delivery_data = merged_data.assign(
        is_delivery_over_60=merged_data["delivery_time_min"] > 60
    )
    city_late_delivery = (
        late_delivery_data
        .groupby("city", as_index=False)
        .agg(
            pct_orders_over_60_min=(
                "is_delivery_over_60",
                lambda values: values.mean() * 100,
            )
        )
        .sort_values("city")
        .reset_index(drop=True)
    )

    print("\nTable A: Delivery performance by city and weather")
    print(city_weather_summary.round(2).to_string(index=False))
    print("\nTable B: Percentage of orders over 60 minutes by city")
    print(city_late_delivery.round(2).to_string(index=False))

    return city_weather_summary, city_late_delivery


# =====================================================================
# 16. TASK 6 - NUMPY CALCULATIONS AND PANDAS COMPARISON
# =====================================================================

def build_numpy_analysis(
    merged_data: pd.DataFrame,
    city_late_delivery: pd.DataFrame,
    city_weather_summary: pd.DataFrame,
) -> dict:
    """Reproduce Task 5 percentages and means using NumPy masks/axes."""

    # Convert the relevant columns into NumPy arrays.
    delivery_times = merged_data["delivery_time_min"].to_numpy(dtype=float)
    cities = merged_data["city"].to_numpy()
    weather = merged_data["weather"].to_numpy()

    # Use sorted category labels so the NumPy and Pandas tables align.
    city_categories = np.sort(np.unique(cities))
    weather_categories = np.sort(np.unique(weather))

    # A. Percentage of orders per city with delivery_time_min > 60.
    city_masks = cities[:, np.newaxis] == city_categories[np.newaxis, :]
    late_orders = delivery_times > 60
    city_order_counts = city_masks.sum(axis=0)
    city_late_counts = (city_masks & late_orders[:, np.newaxis]).sum(axis=0)
    numpy_city_late_pct = city_late_counts / city_order_counts * 100

    # B. Five-by-three mean delivery-time matrix by city and weather.
    city_weather_masks = (
        (cities[:, np.newaxis, np.newaxis] == city_categories[np.newaxis, :, np.newaxis])
        & (weather[:, np.newaxis, np.newaxis] == weather_categories[np.newaxis, np.newaxis, :])
    )

    group_counts = city_weather_masks.sum(axis=0)
    assert (group_counts > 0).all(), "An empty city-weather group was found."

    group_delivery_totals = (
        city_weather_masks * delivery_times[:, np.newaxis, np.newaxis]
    ).sum(axis=0)
    numpy_mean_matrix = group_delivery_totals / group_counts

    # Retrieve the equivalent Pandas results in matching category order.
    pandas_city_late_pct = (
        city_late_delivery
        .set_index("city")
        .reindex(city_categories)["pct_orders_over_60_min"]
        .to_numpy(dtype=float)
    )

    pandas_mean_matrix = (
        city_weather_summary
        .pivot(
            index="city",
            columns="weather",
            values="mean_delivery_time_min",
        )
        .reindex(index=city_categories, columns=weather_categories)
        .to_numpy(dtype=float)
    )

    # Compare the maximum absolute difference against the required tolerance.
    late_pct_difference = float(
        np.max(np.abs(numpy_city_late_pct - pandas_city_late_pct))
    )
    mean_matrix_difference = float(
        np.max(np.abs(numpy_mean_matrix - pandas_mean_matrix))
    )

    assert late_pct_difference <= NUMPY_PANDAS_TOLERANCE, (
        "NumPy and Pandas late-delivery percentages differ."
    )
    assert mean_matrix_difference <= NUMPY_PANDAS_TOLERANCE, (
        "NumPy and Pandas mean delivery-time matrices differ."
    )

    # Display NumPy outputs for inspection.
    numpy_late_table = pd.DataFrame(
        {
            "city": city_categories,
            "pct_orders_over_60_min": numpy_city_late_pct,
        }
    )

    numpy_matrix_table = pd.DataFrame(
        numpy_mean_matrix,
        index=city_categories,
        columns=weather_categories,
    )

    print("\nNumPy result A: Late-delivery percentage by city")
    print(numpy_late_table.round(4).to_string(index=False))
    print("\nNumPy result B: Mean delivery-time matrix")
    print(numpy_matrix_table.round(4))
    print("\nMaximum absolute differences:")
    print(f"Late-delivery percentage: {late_pct_difference:.12f}")
    print(f"Mean delivery matrix: {mean_matrix_difference:.12f}")
    print("\nNumPy and Pandas results agree within 1e-6.")

    return {
        "late_table": numpy_late_table,
        "matrix_table": numpy_matrix_table,
        "late_pct_difference": late_pct_difference,
        "mean_matrix_difference": mean_matrix_difference,
    }


# =====================================================================
# 17. TASK 7 - SKEWNESS BEFORE/AFTER LOG TRANSFORMATION
# =====================================================================

def calculate_skewness(train: pd.DataFrame) -> pd.DataFrame:
    """Compare skewness before and after log1p for the two required fields."""

    columns = ["delivery_time_min", "order_value_inr"]
    results = []

    for column in columns:
        # Compute skewness on the original training feature.
        original_skewness = train[column].skew()

        # log1p(x) is ln(1+x); it is defined for non-negative values.
        if (train[column] < 0).any():
            raise ValueError(f"Cannot apply log1p to negative values in {column}.")
        transformed_skewness = np.log1p(train[column]).skew()

        results.append(
            {
                "Feature": column,
                "Skewness before": original_skewness,
                "Skewness after log": transformed_skewness,
            }
        )

    skewness_table = pd.DataFrame(results)
    print("\nSkewness comparison:")
    print(skewness_table.round(4).to_string(index=False))
    return skewness_table


# =====================================================================
# 18. TASK 7 - TOP THREE CORRELATIONS WITH DELIVERY TIME
# =====================================================================

def calculate_top_correlations(
    data: pd.DataFrame,
    source_label: str = "",
) -> pd.DataFrame:
    """Find the three numeric features most correlated with delivery time.

    IDs, the target, the outcome columns (cancelled, refund_issued) and the
    derived is_value_outlier flag are not features and are excluded.
    """

    target = "delivery_time_min"
    numeric_data = data.select_dtypes(include="number").drop(
        columns=NON_FEATURE_COLUMNS,
        errors="ignore",
    )

    correlations = numeric_data.corrwith(data[target]).dropna()
    top_features = correlations.abs().sort_values(ascending=False).head(3).index

    # Sort by absolute magnitude while keeping each signed coefficient.
    correlation_table = (
        correlations.loc[top_features]
        .rename("Correlation with delivery_time_min")
        .reset_index()
        .rename(columns={"index": "Feature"})
    )

    print(f"\nTop three features correlated with delivery time ({source_label}):")
    print(correlation_table.round(4).to_string(index=False))
    return correlation_table


# =====================================================================
# 19. TASK 7 - FOUR-DIMENSION DATA-QUALITY TABLE
# =====================================================================

def build_data_quality_table(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Describe accuracy, completeness, consistency and timeliness defects."""

    # Use the de-duplicated raw records for source-defect counts.
    data = raw_data.drop_duplicates(keep="first").copy()

    # Accuracy: rows with impossible item count or negative distance.
    accuracy_mask = (data["items"] == 0) | (data["distance_km"] < 0)
    accuracy_rows = int(accuracy_mask.sum())

    # Completeness: count blank/missing values plus literal weather NA,
    # after applying the assessment's explicit text-NA conversion rule.
    completeness_data = data[MISSING_AUDIT_COLUMNS].copy()
    completeness_data["weather"] = (
        completeness_data["weather"].str.strip().replace("NA", pd.NA)
    )
    completeness_rows = int(completeness_data.isna().any(axis=1).sum())
    completeness_cells = int(completeness_data.isna().sum().sum())
    na_text_rows = int(data["weather"].str.strip().eq("NA").sum())

    # Consistency: compare raw city labels with the required normal form.
    raw_city = data["city"].astype("string")
    standard_city = (
        raw_city.str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    )
    inconsistent_city_rows = int(raw_city.ne(standard_city).fillna(False).sum())

    # Count the two source timestamp encodings.
    raw_timestamps = data["order_ts"].astype("string").str.strip()
    day_first_mask = raw_timestamps.str.contains("/", na=False)
    day_first_rows = int(day_first_mask.sum())
    iso_rows = int((~day_first_mask).sum())

    # Count only values written as text such as "INR 1,240". (The whole raw
    # column loads as strings, so counting strings would give every row.)
    text_order_value_rows = int(
        data["order_value_inr"].astype(str).str.contains("INR", regex=False).sum()
    )

    # Timeliness: parse both formats and check the stated inclusive window.
    parsed_timestamps = pd.Series(
        pd.NaT,
        index=data.index,
        dtype="datetime64[ns]",
    )
    parsed_timestamps.loc[day_first_mask] = pd.to_datetime(
        raw_timestamps.loc[day_first_mask],
        format="%d/%m/%Y %H:%M",
        errors="raise",
    )
    parsed_timestamps.loc[~day_first_mask] = pd.to_datetime(
        raw_timestamps.loc[~day_first_mask],
        format="%Y-%m-%d %H:%M",
        errors="raise",
    )

    start_date = pd.Timestamp("2026-01-01 00:00:00")
    end_date = pd.Timestamp("2026-04-30 23:59:00")
    outside_window_rows = int(
        (~parsed_timestamps.between(start_date, end_date, inclusive="both")).sum()
    )
    future_rows = int((parsed_timestamps > pd.Timestamp.now()).sum())

    # Defect counts for city, timestamps, and order-value formats are
    # separate checks and may overlap; they are not unique-row totals.
    quality_table = pd.DataFrame(
        [
            {
                "Dimension": "Accuracy",
                "Defect found": "Orders with zero items or negative distance",
                "Affected rows": accuracy_rows,
                "Cleaning step": "Step 4: Remove impossible records",
            },
            {
                "Dimension": "Completeness",
                "Defect found": (
                    f"Missing values: {completeness_cells} cells across "
                    f"{completeness_rows} rows; {na_text_rows} literal "
                    "weather NA values"
                ),
                "Affected rows": completeness_rows,
                "Cleaning step": (
                    "Step 2: Convert text NA to missing and preserve blanks; "
                    "Task 4: Training-only imputation"
                ),
            },
            {
                "Dimension": "Consistency",
                "Defect found": (
                    f"City labels requiring standardisation: {inconsistent_city_rows} rows; "
                    f"timestamps: {day_first_rows} rows in the second (day-first) format; "
                    f"order values stored as text: {text_order_value_rows} rows"
                ),
                "Affected rows": (
                    f"City: {inconsistent_city_rows}; timestamps: {day_first_rows}; "
                    f"order values: {text_order_value_rows}"
                ),
                "Cleaning step": "Step 2: String standardisation; Step 3: Type correction",
            },
            {
                "Dimension": "Timeliness",
                "Defect found": (
                    f"Outside required date window: {outside_window_rows}; "
                    f"future timestamps: {future_rows}"
                ),
                "Affected rows": outside_window_rows,
                "Cleaning step": (
                    "None required if no defects found; Step 3 parses timestamps "
                    "and Task 3 assertions validate the date window"
                ),
            },
        ]
    )

    print("\nData-quality assessment:")
    print(quality_table.to_string(index=False))
    return quality_table


# =====================================================================
# 20. TASK 7 - MARKDOWN REPORT HELPERS
# =====================================================================

def dataframe_to_markdown(data: pd.DataFrame) -> str:
    """Convert a DataFrame to a simple Markdown table without extra packages."""

    headers = [str(column) for column in data.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in data.itertuples(index=False, name=None):
        values = []
        for value in row:
            if pd.isna(value):
                formatted = ""
            elif isinstance(value, (float, np.floating)):
                formatted = f"{value:.4f}"
            else:
                formatted = str(value)
            formatted = formatted.replace("|", "\\|").replace("\n", " ")
            values.append(formatted)
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def own_words_slot(prompt: str) -> str:
    """Return a Markdown slot where the student writes their own analysis."""

    return "\n".join(
        [
            f"> **YOUR WORDS** - {prompt}",
            ">",
            f"> {OWN_WORDS_MARKER}",
            "",
        ]
    )


def build_report_header() -> str:
    """Return the report title and the environment line."""

    return "\n".join(
        [
            REPORT_TITLE,
            "",
            f"_Environment: Python {platform.python_version()}, numpy {np.__version__}, "
            f"pandas {pd.__version__}, scipy {scipy.__version__}, "
            f"scikit-learn {sklearn.__version__}. Every number below is printed by "
            f"`scripts/partA_clean_and_audit.py` (seed {RANDOM_STATE})._",
            "",
        ]
    )


def build_split_markdown(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fences: tuple[float, float],
    imputation_values: tuple[pd.Series, str],
) -> str:
    """Return the task 4 section: training-only rule, flags and imputation."""

    lower_fence, upper_fence = fences
    medians, weather_mode = imputation_values

    flag_table = pd.DataFrame(
        {
            "set": ["train", "test"],
            "rows": [len(train_df), len(test_df)],
            "is_value_outlier = 1": [
                int(train_df["is_value_outlier"].sum()),
                int(test_df["is_value_outlier"].sum()),
            ],
            "share_pct": [
                train_df["is_value_outlier"].mean() * 100,
                test_df["is_value_outlier"].mean() * 100,
            ],
        }
    )
    median_text = ", ".join(f"{column} = {value}" for column, value in medians.items())

    lines = [
        "## 2. Training-only rule, split and outlier flags (task 4)",
        "",
        f"The cleaned orders were split 80/20 with seed {RANDOM_STATE}, stratified on "
        f"`cancelled`, **before** any statistic was computed: train = {len(train_df)} rows, "
        f"test = {len(test_df)} rows. Every median, mode, IQR fence, skewness value, "
        "correlation and test statistic in this report is computed from the **training "
        "rows only**; the test set is only ever transformed with values learned on train.",
        "",
        f"IQR fences learned on train: low = {lower_fence:.1f}, high = {upper_fence:.1f} (INR). "
        "Outliers are flagged in `is_value_outlier` and never removed or capped "
        "(Part C needs them).",
        "",
        dataframe_to_markdown(flag_table),
        "",
        f"Imputation values learned on train: {median_text}; weather mode = {weather_mode}. "
        "Missing cells after imputation: 0 in both imputed files.",
        "",
        own_words_slot(
            "Why must the fences and medians come from train only? "
            "What would go wrong (name the term) if the test set leaked in?"
        ),
    ]
    return "\n".join(lines)


def build_pandas_markdown(
    city_weather_summary: pd.DataFrame,
    city_late_delivery: pd.DataFrame,
) -> str:
    """Return the task 5 section: merge checks and the two pandas tables."""

    lines = [
        "## 3. Merge checks and pandas tables (task 5)",
        "",
        "Left joins on `restaurant_id` (indicator `_merge_restaurant`) then `customer_id` "
        "(indicator `_merge_customer`); customer `city` was dropped before merging to avoid "
        "a column clash. No row is `left_only` in either indicator.",
        "",
        "**(a) Mean delivery time, order count and cancellation rate by city and weather**",
        "",
        dataframe_to_markdown(city_weather_summary),
        "",
        "**(b) Percentage of orders with delivery_time_min above 60, by city**",
        "",
        dataframe_to_markdown(city_late_delivery),
        "",
    ]
    return "\n".join(lines)


def build_numpy_markdown(numpy_results: dict) -> str:
    """Return the task 6 section: NumPy results and the max differences."""

    matrix = numpy_results["matrix_table"].reset_index().rename(columns={"index": "city"})
    lines = [
        "## 4. NumPy re-computation (task 6)",
        "",
        "Maximum absolute difference NumPy vs pandas: "
        f"per-city percentage = {numpy_results['late_pct_difference']:.2e}; "
        f"5x3 matrix = {numpy_results['mean_matrix_difference']:.2e} "
        f"(both below {NUMPY_PANDAS_TOLERANCE:g}).",
        "",
        "**(a) Percentage of orders over 60 minutes, by city (NumPy)**",
        "",
        dataframe_to_markdown(numpy_results["late_table"]),
        "",
        "**(b) 5x3 mean delivery time, rows = city and columns = weather (NumPy)**",
        "",
        dataframe_to_markdown(matrix),
        "",
    ]
    return "\n".join(lines)


def build_eda_markdown(
    skewness_table: pd.DataFrame,
    correlation_table: pd.DataFrame,
    order_level_correlation_table: pd.DataFrame,
    quality_table: pd.DataFrame,
) -> str:
    """Return the task 7 section: skewness, correlations, data quality."""

    lines = [
        "## 5. Exploratory analysis on the training set (task 7)",
        "",
        "**Skewness before and after a log transform** "
        "(pandas `.skew()`; log1p(X) = ln(1 + X))",
        "",
        dataframe_to_markdown(skewness_table),
        "",
        own_words_slot(
            "Which variable is more skewed, and why does a log transform help (or not) for each?"
        ),
        "**Top three features correlated with delivery_time_min (Pearson r)**",
        "",
        "Candidate features: every numeric column except the IDs, the target, the outcome "
        "columns (`cancelled`, `refund_issued`) and the derived `is_value_outlier` flag.",
        "",
        "**Answer - top three on the imputed training set (order-level columns):**",
        "",
        dataframe_to_markdown(order_level_correlation_table),
        "",
        "_Supplementary only - the same ranking after joining restaurant and customer columns "
        "(the task 5 table); a restaurant-level column can enter the list here:_",
        "",
        dataframe_to_markdown(correlation_table),
        "",
        own_words_slot(
            "Do the top three in the answer table make physical sense for a delivery? Which one "
            "matters most and why? Why might the supplementary table differ?"
        ),
        "**Data-quality table** (defect counts come from the raw file after exact duplicates "
        "were dropped, because cleaning runs before the split)",
        "",
        dataframe_to_markdown(quality_table),
        "",
        "Consistency counts are separate checks and may overlap.",
        "",
    ]
    return "\n".join(lines)


# =====================================================================
# 21. TASK 8 - EXERCISE 1: CLEAR VS RAIN
# =====================================================================

def test_clear_vs_rain(train: pd.DataFrame) -> dict:
    """Shapiro samples (n=500), then compare all clear/rain training orders."""

    alpha = SIGNIFICANCE_LEVEL

    # The full groups are used for the comparison test.
    clear_data = train.loc[
        train["weather"] == "clear", "delivery_time_min"
    ].dropna()
    rain_data = train.loc[
        train["weather"] == "rain", "delivery_time_min"
    ].dropna()

    # The assessment specifies a random sample of 500 in each group
    # for the Shapiro-Wilk normality checks.
    if len(clear_data) < SHAPIRO_SAMPLE_SIZE or len(rain_data) < SHAPIRO_SAMPLE_SIZE:
        raise ValueError("Not enough clear or rain observations for Shapiro samples of 500.")

    clear_sample = clear_data.sample(
        n=SHAPIRO_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
    )
    rain_sample = rain_data.sample(
        n=SHAPIRO_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
    )

    clear_normality = shapiro(clear_sample)
    rain_normality = shapiro(rain_sample)
    clear_is_normal = bool(clear_normality.pvalue > alpha)
    rain_is_normal = bool(rain_normality.pvalue > alpha)
    both_samples_normal = clear_is_normal and rain_is_normal

    # If both Shapiro samples look normal, compare full-group means with
    # the independent two-sample t-test. Otherwise use Mann-Whitney U.
    if both_samples_normal:
        comparison = ttest_ind(
            clear_data,
            rain_data,
            equal_var=True,
            alternative="two-sided",
        )
        test_name = "Independent two-sample t-test"
        statistic_name = "t-statistic"
        h0 = "The population mean delivery times in clear and rain weather are equal."
        h1 = "The population mean delivery times in clear and rain weather are different."
        test_scope_note = "The t-test compares the two full training groups' means."
    else:
        comparison = mannwhitneyu(
            clear_data,
            rain_data,
            alternative="two-sided",
        )
        test_name = "Mann-Whitney U test"
        statistic_name = "U-statistic"
        h0 = "The clear-weather and rain-weather delivery-time distributions are equal."
        h1 = "The clear-weather and rain-weather delivery-time distributions differ."
        test_scope_note = (
            "Mann-Whitney compares the groups' rank/distribution patterns; "
            "it is not a direct test of arithmetic means."
        )

    p_value = float(comparison.pvalue)
    statistic = float(comparison.statistic)
    if p_value < alpha:
        decision = (
            "Reject H0: the training data provide statistically significant "
            "evidence of a delivery-time difference between clear and rain weather."
        )
    else:
        decision = (
            "Fail to reject H0: the training data do not provide sufficient "
            "evidence of a delivery-time difference between clear and rain weather."
        )

    result = {
        "Test": test_name,
        "H0": h0,
        "H1": h1,
        "Clear Shapiro W": float(clear_normality.statistic),
        "Clear Shapiro p": float(clear_normality.pvalue),
        "Rain Shapiro W": float(rain_normality.statistic),
        "Rain Shapiro p": float(rain_normality.pvalue),
        "Both samples normal": both_samples_normal,
        "Comparison statistic name": statistic_name,
        "Test statistic": statistic,
        "p-value": p_value,
        "Significance level": alpha,
        "Clear group n": int(len(clear_data)),
        "Rain group n": int(len(rain_data)),
        "Clear mean delivery time": float(clear_data.mean()),
        "Rain mean delivery time": float(rain_data.mean()),
        "Test scope note": test_scope_note,
        "Decision": decision,
    }

    print("\nEXERCISE 1: CLEAR VS RAIN")
    print("Shapiro-Wilk normality results (random samples of 500 each):")
    print(
        f"Clear: W={result['Clear Shapiro W']:.6f}, "
        f"p-value={result['Clear Shapiro p']:.8g}"
    )
    print(
        f"Rain: W={result['Rain Shapiro W']:.6f}, "
        f"p-value={result['Rain Shapiro p']:.8g}"
    )
    print("Selected comparison test:", test_name)
    print("H0:", h0)
    print("H1:", h1)
    print(f"Clear full-group mean: {clear_data.mean():.4f} minutes (n={len(clear_data)})")
    print(f"Rain full-group mean: {rain_data.mean():.4f} minutes (n={len(rain_data)})")
    print(f"{statistic_name}: {statistic:.6f}")
    print(f"p-value: {p_value:.8g}")
    print(f"Significance level: {alpha}")
    print("Test interpretation:", test_scope_note)
    print("Business decision:", decision)

    return result


# =====================================================================
# 22. TASK 8 - EXERCISE 2: DELIVERY TIME ACROSS FIVE CITIES
# =====================================================================

def test_delivery_time_across_cities(
    train: pd.DataFrame,
    both_weather_samples_normal: bool,
) -> tuple[dict, pd.DataFrame]:
    """Compare delivery-time groups across five cities using ANOVA or Kruskal."""

    alpha = SIGNIFICANCE_LEVEL
    city_groups = {
        city: group["delivery_time_min"].dropna().to_numpy(dtype=float)
        for city, group in train.groupby("city", sort=True)
    }

    expected_cities = {"Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"}
    assert set(city_groups) == expected_cities, "Unexpected city groups for Exercise 2."
    assert all(len(values) > 0 for values in city_groups.values())

    # Descriptive group means are reported whichever inferential test is used.
    city_means = pd.DataFrame(
        {
            "city": list(city_groups.keys()),
            "n": [len(values) for values in city_groups.values()],
            "mean_delivery_time_min": [values.mean() for values in city_groups.values()],
        }
    )

    # The brief ties the ANOVA / Kruskal-Wallis choice to the Exercise 1 normality
    # check, so that rule decides the test. Exercise 1 looked at weather groups, not
    # cities, so Shapiro-Wilk is also run on 500 random orders per city as supporting
    # evidence, and ANOVA is run as a robustness check on the same data.
    city_shapiro_p = {
        city: float(
            shapiro(
                pd.Series(values).sample(n=SHAPIRO_SAMPLE_SIZE, random_state=RANDOM_STATE)
            ).pvalue
        )
        for city, values in city_groups.items()
    }
    cities_failing_normality = sum(p <= alpha for p in city_shapiro_p.values())
    anova_robustness_p = float(f_oneway(*city_groups.values()).pvalue)

    if both_weather_samples_normal:
        comparison = f_oneway(*city_groups.values())
        test_name = "One-way ANOVA"
        statistic_name = "F-statistic"
        h0 = "The population mean delivery times are equal across all five cities."
        h1 = "At least one city's population mean delivery time differs."
        test_scope_note = (
            "One-way ANOVA was selected because the Exercise 1 normality check passed "
            "for both groups; Shapiro-Wilk on 500 random orders per city rejected "
            f"normality in {cities_failing_normality} of 5 cities."
        )
    else:
        comparison = kruskal(*city_groups.values())
        test_name = "Kruskal-Wallis test"
        statistic_name = "H-statistic"
        h0 = "The delivery-time distributions are the same across all five cities."
        h1 = "At least one city's delivery-time distribution differs."
        test_scope_note = (
            "Kruskal-Wallis was selected because the Exercise 1 normality check failed "
            "for at least one group, which argues against ANOVA; Shapiro-Wilk on 500 "
            f"random orders per city also rejected normality in {cities_failing_normality} of 5 cities."
        )

    statistic = float(comparison.statistic)
    p_value = float(comparison.pvalue)

    if p_value < alpha:
        decision = (
            "Reject H0: delivery-time outcomes differ significantly across at least "
            "some cities; operations may need city-specific investigation."
        )
    else:
        decision = (
            "Fail to reject H0: there is insufficient evidence of a city-level "
            "difference in delivery-time outcomes in this training sample."
        )

    result = {
        "Test": test_name,
        "H0": h0,
        "H1": h1,
        "Statistic name": statistic_name,
        "Test statistic": statistic,
        "p-value": p_value,
        "Significance level": alpha,
        "Decision": decision,
        "Selection justification": test_scope_note,
        "City Shapiro p": city_shapiro_p,
        "ANOVA robustness p": anova_robustness_p,
    }

    print("\nEXERCISE 2: DELIVERY TIME ACROSS FIVE CITIES")
    print("City descriptive statistics:")
    print(city_means.round(4).to_string(index=False))
    print("Selected test:", test_name)
    print("H0:", h0)
    print("H1:", h1)
    print(f"{statistic_name}: {statistic:.6f}")
    print(f"p-value: {p_value:.8g}")
    print(f"Significance level: {alpha}")
    print("Test selection:", test_scope_note)
    print(
        "Per-city Shapiro-Wilk p-values:",
        {city: f"{p:.3g}" for city, p in city_shapiro_p.items()},
    )
    print(f"ANOVA robustness check p-value: {anova_robustness_p:.4g}")
    print("Business decision:", decision)

    return result, city_means


# =====================================================================
# 23. TASK 8 - EXERCISE 3: PAYMENT MODE VS CANCELLATION
# =====================================================================

def test_payment_mode_vs_cancellation(train: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Run chi-square independence test and return observed/expected tables."""

    alpha = SIGNIFICANCE_LEVEL

    # Observed frequency table: rows=payment mode, columns=cancelled status.
    observed = pd.crosstab(train["payment_mode"], train["cancelled"])
    chi2_stat, p_value, degrees_of_freedom, expected_values = chi2_contingency(observed)

    expected = pd.DataFrame(
        expected_values,
        index=observed.index,
        columns=observed.columns,
    )

    h0 = "Payment mode and cancellation status are independent."
    h1 = "Payment mode and cancellation status are associated."

    if p_value < alpha:
        decision = (
            "Reject H0: payment mode and cancellation status show a statistically "
            "significant association in the training data. This association does "
            "not establish that payment mode causes cancellation."
        )
    else:
        decision = (
            "Fail to reject H0: the training data do not provide sufficient evidence "
            "of an association between payment mode and cancellation status."
        )

    result = {
        "Test": "Chi-square test of independence",
        "H0": h0,
        "H1": h1,
        "Chi-square statistic": float(chi2_stat),
        "Degrees of freedom": int(degrees_of_freedom),
        "Minimum expected count": float(expected_values.min()),
        "p-value": float(p_value),
        "Significance level": alpha,
        "Decision": decision,
        "Causation note": (
            "A significant chi-square association does not prove causation; "
            "other factors or confounders may influence cancellation."
        ),
    }

    print("\nEXERCISE 3: PAYMENT MODE VS CANCELLATION")
    print("H0:", h0)
    print("H1:", h1)
    print("Observed frequency table:")
    print(observed)
    print("Expected frequency table:")
    print(expected.round(4))
    print(f"Chi-square statistic: {chi2_stat:.6f}")
    print(f"Degrees of freedom: {degrees_of_freedom}")
    print(f"Minimum expected count: {expected_values.min():.2f} (chi-square needs 5 or more)")
    print(f"p-value: {p_value:.8g}")
    print(f"Significance level: {alpha}")
    print("Business decision:", decision)
    print("Causation note:", result["Causation note"])

    return result, observed, expected


# =====================================================================
# 24. TASK 8 - EXERCISE 4: 95% CONFIDENCE INTERVAL
# =====================================================================

def calculate_delivery_time_confidence_interval(train: pd.DataFrame) -> dict:
    """Calculate the assessment's 95% CI using x-bar +/- 1.96*s/sqrt(n)."""

    values = train["delivery_time_min"].dropna()
    n = int(values.count())
    sample_mean = float(values.mean())
    sample_std = float(values.std(ddof=1))
    standard_error = sample_std / np.sqrt(n)
    margin_of_error = 1.96 * standard_error
    lower_bound = sample_mean - margin_of_error
    upper_bound = sample_mean + margin_of_error

    interpretation = (
        "If repeated samples were drawn and an interval were constructed by this "
        "same method each time, approximately 95% of those intervals would contain "
        "the true population mean delivery time."
    )

    result = {
        "Metric": "Mean delivery time",
        "Sample size": n,
        "Sample mean": sample_mean,
        "Sample standard deviation": sample_std,
        "Standard error": float(standard_error),
        "Confidence level": 0.95,
        "Critical value": 1.96,
        "Lower 95% bound": float(lower_bound),
        "Upper 95% bound": float(upper_bound),
        "Interpretation": interpretation,
    }

    print("\nEXERCISE 4: 95% CONFIDENCE INTERVAL")
    print(f"n: {n}")
    print(f"Sample mean: {sample_mean:.6f} minutes")
    print(f"Sample standard deviation: {sample_std:.6f}")
    print(f"Standard error: {standard_error:.6f}")
    print(f"95% confidence interval: [{lower_bound:.6f}, {upper_bound:.6f}] minutes")
    print("Interpretation:", interpretation)

    return result


# =====================================================================
# 25. TASK 8 - HYPOTHESIS TESTING MARKDOWN REPORT
# =====================================================================

def build_hypothesis_markdown(
    weather_result: dict,
    city_result: dict,
    city_means: pd.DataFrame,
    payment_result: dict,
    payment_observed: pd.DataFrame,
    payment_expected: pd.DataFrame,
    confidence_interval: dict,
) -> str:
    """Return the task 8 section. Business wording is left for the student."""

    w, c, p, ci = weather_result, city_result, payment_result, confidence_interval

    lines = [
        "## 6. Hypothesis tests (task 8; imputed training set only)",
        "",
        f"Significance level for every test: {SIGNIFICANCE_LEVEL}.",
        "",
        "### (i) Clear vs rain delivery time",
        "",
        "- Shapiro-Wilk H0: the sample comes from a normal distribution. H1: it does not.",
        f"- Shapiro-Wilk, 500 random clear times: W = {w['Clear Shapiro W']:.6f}, "
        f"p = {w['Clear Shapiro p']:.4g}",
        f"- Shapiro-Wilk, 500 random rain times: W = {w['Rain Shapiro W']:.6f}, "
        f"p = {w['Rain Shapiro p']:.4g}",
        f"- Both samples normal? {w['Both samples normal']}",
        f"- Comparison test: {w['Test']}, run on all {w['Clear group n']} clear and "
        f"{w['Rain group n']} rain training orders",
        f"- H0: {w['H0']}",
        f"- H1: {w['H1']}",
        f"- {w['Comparison statistic name']} = {w['Test statistic']:.8g}, "
        f"p-value = {w['p-value']:.4g}, alpha = {w['Significance level']}",
        f"- Statistical decision: {w['Decision']}",
        f"- Group means: clear {w['Clear mean delivery time']:.4f} min, "
        f"rain {w['Rain mean delivery time']:.4f} min",
        "",
        own_words_slot(
            "Justify the test choice from the Shapiro results; give ONE sentence of business "
            "decision; then define a Type I error and a Type II error for THIS test."
        ),
        "### (ii) Delivery time across the five cities",
        "",
        dataframe_to_markdown(city_means),
        "",
        f"- Test: {c['Test']} ({c['Selection justification']})",
        f"- H0: {c['H0']}",
        f"- H1: {c['H1']}",
        f"- {c['Statistic name']} = {c['Test statistic']:.8g}, "
        f"p-value = {c['p-value']:.4g}, alpha = {c['Significance level']}",
        "- Supporting normality check (Shapiro-Wilk, 500 random orders per city), p-values: "
        + ", ".join(f"{city} {p:.3g}" for city, p in c["City Shapiro p"].items()),
        f"- Robustness check: one-way ANOVA on the same data gives p = {c['ANOVA robustness p']:.4g}, "
        + (
            "the same decision."
            if (c["ANOVA robustness p"] < c["Significance level"]) == (c["p-value"] < c["Significance level"])
            else "a different decision, so discuss this in your own words."
        ),
        f"- Statistical decision: {c['Decision']}",
        "",
        own_words_slot(
            "State what a significant and a non-significant result would mean for the business, "
            "and which one you got. (Failing to reject H0 is not proof that the cities are equal.)"
        ),
        "### (iii) payment_mode vs cancelled (chi-square test of independence)",
        "",
        "Observed counts:",
        "",
        dataframe_to_markdown(payment_observed.reset_index()),
        "",
        "Expected counts under independence:",
        "",
        dataframe_to_markdown(payment_expected.reset_index()),
        "",
        f"- H0: {p['H0']}",
        f"- H1: {p['H1']}",
        f"- Chi-square = {p['Chi-square statistic']:.8g}, dof = {p['Degrees of freedom']}, "
        f"p-value = {p['p-value']:.4g}, alpha = {p['Significance level']}",
        f"- Smallest expected count = {p['Minimum expected count']:.2f} (5 or more, so the test is valid)",
        "",
        own_words_slot(
            "Business decision in one sentence, plus one sentence on why a significant "
            "association does NOT prove that payment mode causes cancellation."
        ),
        "### (iv) 95% confidence interval for mean delivery time",
        "",
        f"- n = {ci['Sample size']}, x-bar = {ci['Sample mean']:.6f} min, "
        f"s = {ci['Sample standard deviation']:.6f} min, "
        f"standard error = {ci['Standard error']:.6f}",
        "- Formula: x-bar +/- 1.96 * s / sqrt(n)",
        f"- 95% confidence interval: ({ci['Lower 95% bound']:.6f}, "
        f"{ci['Upper 95% bound']:.6f}) minutes",
        "- A confidence interval is an estimate, so it has no H0, H1 or p-value.",
        "",
        own_words_slot(
            "State the CORRECT interpretation of a 95% confidence interval in one sentence "
            "(it describes the method, not a 95% chance for this one interval)."
        ),
    ]
    return "\n".join(lines)


def write_full_report(sections: list[str]) -> Path:
    """Write the single Part A report, never overwriting the student's own words."""

    text = "\n".join(sections)
    target = AUDIT_REPORT_PATH

    if target.exists():
        existing = target.read_text(encoding="utf-8")
        edited = (
            existing.startswith(REPORT_TITLE)
            and existing.count(OWN_WORDS_MARKER) < text.count(OWN_WORDS_MARKER)
        )
        if edited:
            target = target.with_name("partA_data_audit.generated.md")
            print(f"\nNOTE: {AUDIT_REPORT_PATH.name} already contains your own words, so it")
            print("was NOT overwritten. Fresh numbers were written to the .generated.md file.")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    print(f"\nPart A report saved: {target}")
    return target


# =====================================================================
# 26. MAIN EXECUTION - RUN PART A TASKS IN THE REQUIRED ORDER
# =====================================================================

def main() -> None:
    """Run the complete Part A workflow from raw data through Task 8."""

    audit_records: list[dict] = []

    # -----------------------------------------------------------------
    # Task 2 and Task 3: clean, audit, validate, and export cleaned data.
    # -----------------------------------------------------------------
    raw_df = load_raw_orders(RAW_ORDERS_PATH)
    cleaned_df = clean_orders(raw_df, audit_records)
    validate_cleaned_data(cleaned_df)
    save_cleaned_data(cleaned_df, CLEANED_ORDERS_PATH)

    # -----------------------------------------------------------------
    # Task 4: split first, then fit outlier fences and imputation on train.
    # -----------------------------------------------------------------
    train_df, test_df = split_train_test(cleaned_df)
    train_df, test_df = flag_outliers(train_df, test_df)
    save_train_test(train_df, test_df)
    _, _, lower_fence, upper_fence = calculate_iqr_fences(train_df)
    log_audit_stage(
        "Task 4 - flag value outliers, rows kept (train + test)",
        pd.concat([train_df, test_df]),
        audit_records,
    )

    train_imputed_df, test_imputed_df = impute_train_test(train_df, test_df)
    save_imputed_train_test(train_imputed_df, test_imputed_df)
    _, train_medians, weather_mode = learn_imputation_values(train_df)
    log_audit_stage(
        "Task 4 - impute with train-only median and mode (train + test)",
        pd.concat([train_imputed_df, test_imputed_df]),
        audit_records,
    )

    # -----------------------------------------------------------------
    # Task 5: joins and grouped Pandas business-analysis tables.
    # -----------------------------------------------------------------
    merged_train_df = merge_training_data(train_imputed_df)
    city_weather_summary, city_late_delivery = build_business_analysis(
        merged_train_df
    )

    # -----------------------------------------------------------------
    # Task 6: reproduce Task 5 calculations using NumPy and compare.
    # -----------------------------------------------------------------
    numpy_results = build_numpy_analysis(
        merged_train_df,
        city_late_delivery,
        city_weather_summary,
    )

    # -----------------------------------------------------------------
    # Task 7: training-set EDA and source-data quality assessment.
    # -----------------------------------------------------------------
    skewness_table = calculate_skewness(train_imputed_df)
    order_level_correlations = calculate_top_correlations(
        train_imputed_df, "order-level columns only"
    )
    merged_correlations = calculate_top_correlations(
        merged_train_df, "after joining restaurant and customer data"
    )
    quality_table = build_data_quality_table(raw_df)

    # -----------------------------------------------------------------
    # Task 8: all four hypothesis-testing / interval exercises.
    # -----------------------------------------------------------------
    weather_result = test_clear_vs_rain(train_imputed_df)

    city_result, city_means = test_delivery_time_across_cities(
        train_imputed_df,
        weather_result["Both samples normal"],
    )

    payment_result, payment_observed, payment_expected = (
        test_payment_mode_vs_cancellation(train_imputed_df)
    )

    confidence_interval = calculate_delivery_time_confidence_interval(
        train_imputed_df
    )

    # -----------------------------------------------------------------
    # One report, reports/partA_data_audit.md, holds every section.
    # -----------------------------------------------------------------
    imputed_numeric_columns = ["distance_km", "prep_time_min", "rider_load"]
    report_path = write_full_report(
        [
            build_report_header(),
            build_cleaning_log_markdown(audit_records),
            build_split_markdown(
                train_df,
                test_df,
                (lower_fence, upper_fence),
                (train_medians[imputed_numeric_columns], weather_mode),
            ),
            build_pandas_markdown(city_weather_summary, city_late_delivery),
            build_numpy_markdown(numpy_results),
            build_eda_markdown(
                skewness_table,
                merged_correlations,
                order_level_correlations,
                quality_table,
            ),
            build_hypothesis_markdown(
                weather_result,
                city_result,
                city_means,
                payment_result,
                payment_observed,
                payment_expected,
                confidence_interval,
            ),
        ]
    )

    print("\n" + "=" * 68)
    print("PART A PIPELINE COMPLETED")
    print("=" * 68)
    print("Cleaned orders:", CLEANED_ORDERS_PATH)
    print("Training split:", TRAIN_PATH)
    print("Test split:", TEST_PATH)
    print("Imputed training split:", TRAIN_IMPUTED_PATH)
    print("Imputed test split:", TEST_IMPUTED_PATH)
    print("Part A report:", report_path)
    print(f"Final cleaned row count: {len(cleaned_df)}")


if __name__ == "__main__":
    main()