
from pathlib import Path

import joblib
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "category_model.pkl"

# Load trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Category model not found. Run src/ai/train_models.py first."
    )

category_model = joblib.load(MODEL_PATH)
sentiment_analyzer = SentimentIntensityAnalyzer()


# Resolution knowledge base
RESOLUTIONS = {
    "Billing": "Verify the transaction history and invoice. If a duplicate charge is confirmed, initiate a refund.",
    "Delivery": "Check the shipment tracking details and contact the delivery partner. Provide the customer with an updated delivery estimate.",
    "Product Quality": "Request product photos or evidence, inspect the quality issue, and offer a replacement or refund according to policy.",
    "Technical": "Collect error details, check system status, and guide the customer through troubleshooting. Escalate unresolved technical issues.",
    "Refund": "Verify refund eligibility and payment status. Process the refund and share the expected completion timeline.",
    "Account": "Verify customer identity securely and investigate account access or profile issues.",
    "Customer Service": "Review the previous support interaction and assign the complaint to a support specialist for follow-up."
}


def analyze_sentiment(complaint):
    scores = sentiment_analyzer.polarity_scores(complaint)
    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return sentiment, scores


def predict_complaint(
    complaint,
    repeat_customer=False,
    satisfaction_score=None
):
    """Analyse a complaint and generate an intelligence report."""

    complaint = complaint.strip()

    if not complaint:
        raise ValueError("Please enter a complaint.")

    # Category prediction
    category = category_model.predict([complaint])[0]

    probabilities = category_model.predict_proba([complaint])[0]
    confidence = float(max(probabilities)) * 100

    # Sentiment analysis
    sentiment, sentiment_scores = analyze_sentiment(complaint)

    # Urgency estimation
    urgent_words = [
        "immediately", "urgent", "emergency", "fraud",
        "unsafe", "stolen", "charged twice", "blocked"
    ]

    text_lower = complaint.lower()
    urgent_flag = any(word in text_lower for word in urgent_words)

    if urgent_flag or (
        sentiment == "Negative"
        and sentiment_scores["compound"] <= -0.6
    ):
        priority = "Critical"
    elif sentiment == "Negative":
        priority = "High"
    elif sentiment == "Neutral":
        priority = "Medium"
    else:
        priority = "Low"

    # Customer risk indicator (rule-based, not an ML prediction)
    risk_score = 0

    if repeat_customer:
        risk_score += 40

    if sentiment == "Negative":
        risk_score += 30

    if satisfaction_score is not None:
        if satisfaction_score <= 2:
            risk_score += 30
        elif satisfaction_score == 3:
            risk_score += 15

    risk_score = min(risk_score, 100)

    if risk_score >= 70:
        customer_risk = "High"
    elif risk_score >= 35:
        customer_risk = "Medium"
    else:
        customer_risk = "Low"

    # Resolution recommendation
    recommendation = RESOLUTIONS.get(
        category,
        "Review the complaint and assign it to the appropriate support team."
    )

    return {
        "category": category,
        "confidence": round(confidence, 2),
        "sentiment": sentiment,
        "sentiment_scores": sentiment_scores,
        "priority": priority,
        "customer_risk": customer_risk,
        "risk_score": risk_score,
        "recommendation": recommendation
    }


if __name__ == "__main__":
    examples = [
        "I was charged twice for my order. This is terrible!",
        "My delivery has not arrived. Please resolve this immediately!",
        "I am unable to log in to my account."
    ]

    for complaint in examples:
        result = predict_complaint(
            complaint,
            repeat_customer=True,
            satisfaction_score=2
        )

        print("\nComplaint:", complaint)

        for key, value in result.items():
            print(f"{key}: {value}")
