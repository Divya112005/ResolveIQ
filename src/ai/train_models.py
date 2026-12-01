
from pathlib import Path

import joblib
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "complaints.csv"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["complaint_text", "category"])

X = df["complaint_text"].astype(str)
y = df["category"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Build machine learning pipeline
category_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train model
print("Training complaint classification model...")
category_model.fit(X_train, y_train)

# Evaluate model
predictions = category_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nCategory Model Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Save trained model
model_path = MODEL_DIR / "category_model.pkl"
joblib.dump(category_model, model_path)

print(f"\nModel saved successfully: {model_path}")

# Sentiment analysis example
analyzer = SentimentIntensityAnalyzer()


def analyze_sentiment(complaint):
    scores = analyzer.polarity_scores(complaint)
    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return sentiment, scores


# Test predictions
print("\nSample AI Predictions:")

for complaint in [
    "I was charged twice for my order. This is terrible!",
    "My delivery has not arrived yet.",
    "Thank you, your support team was excellent."
]:
    predicted_category = category_model.predict([complaint])[0]
    sentiment, scores = analyze_sentiment(complaint)

    print("\nComplaint:", complaint)
    print("Predicted Category:", predicted_category)
    print("Predicted Sentiment:", sentiment)
