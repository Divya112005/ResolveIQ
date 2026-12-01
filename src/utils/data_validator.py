
import pandas as pd
import uuid


REQUIRED_COLUMNS = [
    "complaint_text",
    "category"
]

VALID_SENTIMENTS = [
    "Positive", "Neutral", "Negative"
]

VALID_PRIORITIES = [
    "Low", "Medium", "High", "Critical"
]

VALID_STATUSES = [
    "Open", "In Progress", "Resolved"
]


def validate_complaints(dataframe):

    df = dataframe.copy()
    errors = []

    # Check mandatory columns
    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        return None, [
            f"Missing required columns: {', '.join(missing)}"
        ]

    if df.empty:
        return None, ["The uploaded file contains no records."]

    # Remove rows without complaint text
    df["complaint_text"] = (
        df["complaint_text"].fillna("").astype(str).str.strip()
    )

    df = df[df["complaint_text"] != ""].copy()

    if df.empty:
        return None, ["No valid complaint text was found."]

    # Generate missing identifiers
    if "complaint_id" not in df.columns:
        df["complaint_id"] = [
            f"UPLOAD-{uuid.uuid4().hex[:8].upper()}"
            for _ in range(len(df))
        ]

    if "customer_id" not in df.columns:
        df["customer_id"] = [
            f"UNKNOWN-{i + 1}" for i in range(len(df))
        ]

    # Default values for optional columns
    defaults = {
        "date": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "product": "Unknown",
        "channel": "CSV Upload",
        "sentiment": "Neutral",
        "priority": "Medium",
        "repeat_customer": 0,
        "satisfaction_score": 3,
        "resolution_days": 0,
        "status": "Open"
    }

    for column, default in defaults.items():
        if column not in df.columns:
            df[column] = default

    # Clean category
    df["category"] = (
        df["category"].fillna("Uncategorized").astype(str).str.strip()
    )

    df.loc[df["category"] == "", "category"] = "Uncategorized"

    # Validate sentiment
    df["sentiment"] = df["sentiment"].fillna("Neutral").astype(str)

    df.loc[
        ~df["sentiment"].isin(VALID_SENTIMENTS),
        "sentiment"
    ] = "Neutral"

    # Validate priority
    df["priority"] = df["priority"].fillna("Medium").astype(str)

    df.loc[
        ~df["priority"].isin(VALID_PRIORITIES),
        "priority"
    ] = "Medium"

    # Validate status
    df["status"] = df["status"].fillna("Open").astype(str)

    df.loc[
        ~df["status"].isin(VALID_STATUSES),
        "status"
    ] = "Open"

    # Convert numeric fields safely
    numeric_defaults = {
        "repeat_customer": 0,
        "satisfaction_score": 3,
        "resolution_days": 0
    }

    for column, default in numeric_defaults.items():
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        ).fillna(default)

    df["repeat_customer"] = (
        df["repeat_customer"].clip(0, 1).astype(int)
    )

    df["satisfaction_score"] = (
        df["satisfaction_score"].clip(1, 5).round().astype(int)
    )

    df["resolution_days"] = (
        df["resolution_days"].clip(lower=0).round().astype(int)
    )

    # Normalize dates
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    df["date"] = df["date"].fillna(
        pd.Timestamp.today().strftime("%Y-%m-%d")
    )

    # Clean text columns
    for column in ["customer_id", "product", "channel"]:
        df[column] = df[column].fillna("Unknown").astype(str)

    # Remove duplicate complaint IDs
    if df["complaint_id"].duplicated().any():
        errors.append(
            "Duplicate complaint IDs were found. "
            "Duplicate rows have been removed."
        )
        df = df.drop_duplicates(
            subset=["complaint_id"],
            keep="first"
        )

    # Keep database column order
    final_columns = [
        "complaint_id",
        "customer_id",
        "date",
        "product",
        "channel",
        "complaint_text",
        "category",
        "sentiment",
        "priority",
        "repeat_customer",
        "satisfaction_score",
        "resolution_days",
        "status"
    ]

    df = df[final_columns]

    return df, errors
