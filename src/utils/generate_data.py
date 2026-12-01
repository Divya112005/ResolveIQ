
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

random.seed(42)

complaints = {
    "Billing": [
        "I was charged twice for my recent order.",
        "There is an incorrect amount on my invoice.",
        "My payment was deducted but the order failed."
    ],
    "Delivery": [
        "My order has not arrived yet.",
        "The package was delivered to the wrong address.",
        "My delivery is delayed and there is no update."
    ],
    "Product Quality": [
        "The product arrived damaged.",
        "The item quality is very poor.",
        "The product stopped working after two days."
    ],
    "Technical": [
        "The application keeps crashing.",
        "I cannot log in to my account.",
        "The website is not loading properly."
    ],
    "Refund": [
        "I have not received my refund.",
        "Please process my refund immediately.",
        "My refund request is still pending."
    ],
    "Account": [
        "I cannot update my account details.",
        "My account was blocked unexpectedly.",
        "I am unable to reset my password."
    ],
    "Customer Service": [
        "Nobody is responding to my support request.",
        "The customer service team was unhelpful.",
        "I have contacted support several times without a solution."
    ]
}

positive_words = ["good", "helpful", "resolved", "satisfied", "excellent"]
negative_words = ["angry", "terrible", "disappointed", "unacceptable", "frustrated"]

rows = []
start_date = datetime(2025, 1, 1)

for i in range(1, 1001):
    category = random.choice(list(complaints.keys()))
    complaint_text = random.choice(complaints[category])

    sentiment = random.choices(
        ["Positive", "Neutral", "Negative"],
        weights=[10, 20, 70]
    )[0]

    if sentiment == "Negative":
        complaint_text += " I am very " + random.choice(negative_words) + "."
    elif sentiment == "Positive":
        complaint_text += " The support team was " + random.choice(positive_words) + "."

    priority = random.choices(
        ["Low", "Medium", "High", "Critical"],
        weights=[15, 35, 35, 15]
    )[0]

    repeat_customer = random.choice([0, 1])
    satisfaction = random.randint(1, 5)

    if sentiment == "Negative":
        satisfaction = random.randint(1, 2)
    elif sentiment == "Positive":
        satisfaction = random.randint(4, 5)

    rows.append({
        "complaint_id": f"CMP{i:04d}",
        "customer_id": f"CUST{random.randint(1, 300):04d}",
        "date": (start_date + timedelta(days=random.randint(0, 600))).date(),
        "product": random.choice(["Electronics", "Clothing", "Home", "Beauty", "Accessories"]),
        "channel": random.choice(["Email", "Website", "Phone", "Social Media", "Chat"]),
        "complaint_text": complaint_text,
        "category": category,
        "sentiment": sentiment,
        "priority": priority,
        "repeat_customer": repeat_customer,
        "satisfaction_score": satisfaction,
        "resolution_days": random.randint(1, 15),
        "status": random.choice(["Open", "In Progress", "Resolved"])
    })

df = pd.DataFrame(rows)

project_root = Path(__file__).resolve().parents[2]
output_path = project_root / "data" / "complaints.csv"

df.to_csv(output_path, index=False)

print("Dataset generated successfully!")
print(f"Total complaints: {len(df)}")
print(f"Saved to: {output_path}")
print("\nCategory distribution:")
print(df["category"].value_counts())
print("\nFirst five records:")
print(df.head())
