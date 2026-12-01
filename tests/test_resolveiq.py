
import pandas as pd

from src.ai.predict import predict_complaint
from src.utils.data_validator import validate_complaints
from src.analytics.root_cause import (
    find_root_cause_themes,
    category_insights
)


def test_complaint_prediction():

    result = predict_complaint(
        "I was charged twice for my order. This is terrible!",
        repeat_customer=True,
        satisfaction_score=1
    )

    assert result["category"] == "Billing"
    assert result["sentiment"] == "Negative"
    assert result["priority"] == "Critical"
    assert result["customer_risk"] == "High"


def test_empty_complaint():

    try:
        predict_complaint("   ")
        assert False, "Expected ValueError"
    except ValueError:
        assert True


def test_csv_validation():

    sample = pd.DataFrame({
        "complaint_text": [
            "My order has not arrived.",
            "I was charged twice."
        ],
        "category": [
            "Delivery",
            "Billing"
        ]
    })

    validated, errors = validate_complaints(sample)

    assert validated is not None
    assert len(validated) == 2
    assert "complaint_id" in validated.columns
    assert "customer_id" in validated.columns
    assert "priority" in validated.columns


def test_missing_required_columns():

    sample = pd.DataFrame({
        "customer_id": ["C001"]
    })

    validated, errors = validate_complaints(sample)

    assert validated is None
    assert len(errors) > 0


def test_root_cause_themes():

    sample = pd.DataFrame({
        "complaint_text": [
            "My delivery is delayed.",
            "The delivery has not arrived.",
            "My package delivery is late.",
            "I have a billing problem."
        ]
    })

    themes = find_root_cause_themes(sample)

    assert not themes.empty
    assert "Theme" in themes.columns
    assert "Importance" in themes.columns


def test_category_insights():

    sample = pd.DataFrame({
        "complaint_id": ["C001", "C002", "C003"],
        "category": ["Billing", "Billing", "Delivery"],
        "satisfaction_score": [2, 3, 4],
        "resolution_days": [5, 4, 2]
    })

    insights = category_insights(sample)

    assert len(insights) == 2
    assert "Total_Complaints" in insights.columns
