# ResolveIQ – AI-Powered Customer Complaint Intelligence

ResolveIQ is an AI-powered customer complaint intelligence platform that helps businesses analyze customer complaints, identify recurring issues, understand customer sentiment, assess urgency, and recommend appropriate resolutions.

The application combines Machine Learning, Natural Language Processing (NLP), data analytics, and human review workflows to support better customer service decisions.

## Key Features

- **AI Complaint Classification:** Automatically categorizes complaints into Billing, Delivery, Product Quality, Technical, Refund, Account, and Customer Service.
- **Sentiment Analysis:** Identifies positive, negative, and neutral customer sentiment using VADER.
- **Priority Detection:** Highlights complaints requiring urgent attention.
- **Customer Risk Assessment:** Uses rule-based scoring to identify potentially high-risk customers.
- **Resolution Recommendations:** Suggests suitable actions based on complaint categories.
- **Human-in-the-Loop Review:** Allows agents to review, edit, approve, or reject AI-generated analyses.
- **Root Cause Analysis:** Identifies recurring complaint themes using TF-IDF.
- **Interactive Dashboard:** Displays complaint statistics, trends, and analytics.
- **Data Import and Validation:** Supports CSV uploads and validates complaint data.
- **Complaint Explorer:** Enables searching, filtering, and exporting complaint records.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Frontend | Streamlit |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF, VADER |
| Visualization | Plotly |
| Database | SQLite, SQLAlchemy |
| Testing | Pytest |

## Project Structure

```text
ResolveIQ/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── complaints.csv
│
├── models/
│   └── category_model.pkl
│
├── database/
│
├── src/
│   ├── ai/
│   │   ├── train_models.py
│   │   └── predict.py
│   │
│   ├── analytics/
│   │   └── root_cause.py
│   │
│   ├── database/
│   │   ├── db.py
│   │   └── review_db.py
│   │
│   └── utils/
│       ├── generate_data.py
│       └── data_validator.py
│
└── tests/
    └── test_resolveiq.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Divya112005/ResolveIQ.git
cd ResolveIQ
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Machine Learning Approach

ResolveIQ uses a TF-IDF vectorizer and Logistic Regression model for complaint category classification.

Additional analysis includes:

- VADER-based sentiment analysis.
- Rule-based priority detection.
- Transparent rule-based customer risk scoring.
- TF-IDF-based recurring complaint theme discovery.
- Category-based resolution recommendations.

## Testing

The project includes automated tests using Pytest.

Run:

```bash
python -m pytest -v
```

**Latest test result:** 6 tests passed.

## Dataset

The project uses a synthetic dataset containing 1,000 customer complaint records. It is designed for demonstration and testing and does not contain real customer information.

## Limitations

- The classification model is trained on synthetic data, so its performance may not represent real-world customer complaints.
- Customer risk assessment is rule-based, not a trained churn prediction model.
- Root cause analysis identifies recurring themes and does not establish proven business causation.
- AI recommendations should be reviewed by a human before being used in customer interactions.

## Future Enhancements

- Advanced transformer-based NLP models.
- Multilingual complaint classification.
- Real-time complaint monitoring.
- More advanced customer churn prediction.
- Cloud database integration.
- Role-based user authentication.

## Author

**Divya Panchal**

Git