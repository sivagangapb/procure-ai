"""Shared helper: open a Snowflake connection with key-pair login (settings from .env).

Every other script (loading, ML, AI assistant, Airflow) imports get_connection() from here,
so the login details live in exactly one place.
"""
import os

import snowflake.connector
from dotenv import load_dotenv

load_dotenv()  # reads the .env file in the project root


def get_connection(schema: str | None = None):
    """Return an open Snowflake connection. Optionally start in a given schema (RAW/CLEAN/ANALYTICS)."""
    return snowflake.connector.connect(
        account=os.getenv("SNOWFLAKE_ACCOUNT"),
        user=os.getenv("SNOWFLAKE_USER"),
        authenticator="SNOWFLAKE_JWT",                            # key-pair login, no password
        private_key_file=os.getenv("SNOWFLAKE_PRIVATE_KEY_PATH"),
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"),
        database=os.getenv("SNOWFLAKE_DATABASE"),
        role=os.getenv("SNOWFLAKE_ROLE"),
        schema=schema,
        enable_server_session_keep_alive_auto_detection=True,    # silences a FutureWarning
    )


if __name__ == "__main__":
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT CURRENT_USER(), CURRENT_WAREHOUSE(), CURRENT_DATABASE(), CURRENT_REGION()")
        print("Connected!", cur.fetchone())