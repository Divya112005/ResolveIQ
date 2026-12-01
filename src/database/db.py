
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "complaints.csv"
DATABASE_PATH = PROJECT_ROOT / "database" / "resolveiq.db"

# SQLite connection
engine = create_engine(
    f"sqlite:///{DATABASE_PATH.as_posix()}",
    echo=False
)


def initialize_database():
    """Create the database and complaints table if needed."""
    with engine.connect() as connection:
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS complaints (
                complaint_id TEXT PRIMARY KEY,
                customer_id TEXT,
                date TEXT,
                product TEXT,
                channel TEXT,
                complaint_text TEXT,
                category TEXT,
                sentiment TEXT,
                priority TEXT,
                repeat_customer INTEGER,
                satisfaction_score INTEGER,
                resolution_days INTEGER,
                status TEXT
            )
        """))
        connection.commit()


def save_complaints(dataframe):
    """Save complaint records into SQLite."""
    dataframe.to_sql(
        "complaints",
        engine,
        if_exists="replace",
        index=False
    )
    print(f"Saved {len(dataframe)} complaints to the database.")


def get_complaints():
    """Retrieve all complaint records."""
    return pd.read_sql("SELECT * FROM complaints", engine)


def get_summary():
    """Get basic complaint analytics."""
    query = """
        SELECT
            COUNT(*) AS total_complaints,
            COUNT(DISTINCT customer_id) AS total_customers,
            SUM(CASE WHEN status = 'Open' THEN 1 ELSE 0 END) AS open_complaints,
            AVG(satisfaction_score) AS average_satisfaction
        FROM complaints
    """
    with engine.connect() as connection:
        result = connection.execute(text(query)).mappings().first()
        return dict(result)


if __name__ == "__main__":
    initialize_database()

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)
    save_complaints(df)

    print("\nDatabase summary:")
    print(get_summary())

    print("\nFirst five database records:")
    print(get_complaints().head())
