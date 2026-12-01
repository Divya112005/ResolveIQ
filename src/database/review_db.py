
import sqlite3
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "database" / "resolveiq.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_review_table():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS ai_reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                complaint_text TEXT,
                category TEXT,
                sentiment TEXT,
                priority TEXT,
                customer_risk TEXT,
                risk_score INTEGER,
                recommendation TEXT,
                agent_response TEXT,
                review_status TEXT DEFAULT 'Pending'
            )
        """)


def save_analysis(complaint, result):
    initialize_review_table()

    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO ai_reviews (
                created_at,
                complaint_text,
                category,
                sentiment,
                priority,
                customer_risk,
                risk_score,
                recommendation,
                agent_response,
                review_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            complaint,
            result["category"],
            result["sentiment"],
            result["priority"],
            result["customer_risk"],
            result["risk_score"],
            result["recommendation"],
            result["recommendation"],
            "Pending"
        ))

        return cursor.lastrowid


def get_all_reviews():
    initialize_review_table()

    with get_connection() as connection:
        return connection.execute("""
            SELECT * FROM ai_reviews
            ORDER BY id DESC
        """).fetchall()


def update_review(review_id, agent_response, status):
    with get_connection() as connection:
        connection.execute("""
            UPDATE ai_reviews
            SET agent_response = ?,
                review_status = ?
            WHERE id = ?
        """, (agent_response, status, review_id))


def get_review_statistics():
    initialize_review_table()

    with get_connection() as connection:
        return connection.execute("""
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN review_status = 'Pending' THEN 1 ELSE 0 END),
                SUM(CASE WHEN review_status = 'Approved' THEN 1 ELSE 0 END),
                SUM(CASE WHEN review_status = 'Rejected' THEN 1 ELSE 0 END)
            FROM ai_reviews
        """).fetchone()
