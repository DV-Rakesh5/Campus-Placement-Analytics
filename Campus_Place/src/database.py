import sqlite3
from pathlib import Path
import pandas as pd


DB_PATH = Path(__file__).resolve().parent.parent / "data" / "campus_placement.db"


def store_records(df: pd.DataFrame) -> Path:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("placement_records", conn, if_exists="replace", index=False)
    return DB_PATH


def read_records() -> pd.DataFrame | None:
    if not DB_PATH.exists():
        return None
    with sqlite3.connect(DB_PATH) as conn:
        try:
            return pd.read_sql_query("SELECT * FROM placement_records", conn)
        except pd.errors.DatabaseError:
            return None


def run_summary(query: str) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn)
