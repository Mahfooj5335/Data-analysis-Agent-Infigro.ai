# Reusable PostgreSQL data retrieval function
import psycopg2
import pandas as pd
import os
from dotenv import load_dotenv

load_dotenv()

def get_data(query: str, params=None, db_url=None) -> pd.DataFrame:
    """
    Retrieve data from PostgreSQL database using a SQL query.
    Args:
        query (str): SQL query string (Postgres compatible)
        params (tuple or list, optional): Query parameters for parameterized SQL
        db_url (str, optional): PostgreSQL connection string. If None, uses env var POSTGRES_DB_URL
    Returns:
        pd.DataFrame: DataFrame containing query results
    """
    if db_url is None:
        db_url = os.getenv("POSTGRES_DB_URL")
    if not db_url:
        raise ValueError("PostgreSQL connection string not found. Set POSTGRES_DB_URL in .env.")

    conn = None
    try:
        conn = psycopg2.connect(db_url)
        df = pd.read_sql_query(query, conn, params=params)
        return df
    finally:
        if conn:
            conn.close()

