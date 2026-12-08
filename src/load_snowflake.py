"""Step 3 - Load the data into Snowflake, one layer per schema.

  RAW        - the messy data exactly as delivered (all text, nothing changed)
  CLEAN      - the trusted data after the data quality step (proper types)
  ANALYTICS  - the data quality reports, so dashboards can show data quality too
"""
import pandas as pd
from snowflake.connector.pandas_tools import write_pandas

from sf_connect import get_connection

DATE_COLUMNS = ["order_date", "promised_date", "delivery_date"]

# (csv file, target schema, target table)
RAW_TABLES = [
    ("data/raw/suppliers.csv", "RAW", "SUPPLIERS"),
    ("data/raw/purchase_orders.csv", "RAW", "PURCHASE_ORDERS"),
    ("data/raw/deliveries.csv", "RAW", "DELIVERIES"),
]
CLEAN_TABLES = [
    ("data/clean/suppliers.csv", "CLEAN", "SUPPLIERS"),
    ("data/clean/purchase_orders.csv", "CLEAN", "PURCHASE_ORDERS"),
    ("data/clean/deliveries.csv", "CLEAN", "DELIVERIES"),
    ("reports/quarantine_orders.csv", "CLEAN", "QUARANTINE_ORDERS"),
]
REPORT_TABLES = [
    ("reports/dq_comparison.csv", "ANALYTICS", "DQ_COMPARISON"),
    ("reports/cleaning_log.csv", "ANALYTICS", "CLEANING_LOG"),
]


def read_raw(path: str) -> pd.DataFrame:
    """RAW layer: keep everything as text, exactly as delivered (even '03.11.2025' or '-150')."""
    return pd.read_csv(path, dtype=str)


def read_typed(path: str) -> pd.DataFrame:
    """CLEAN / ANALYTICS layer: proper data types, dates become real DATE columns."""
    df = pd.read_csv(path)
    for col in DATE_COLUMNS:
        if col in df.columns and path.startswith("data/clean"):
            dates = pd.to_datetime(df[col]).dt.date
            df[col] = dates.where(dates.notna(), None)   # missing dates -> NULL in Snowflake
    return df


def upload(conn, df: pd.DataFrame, schema: str, table: str) -> int:
    """Create (or replace) the table and upload the DataFrame. Returns number of rows loaded."""
    df = df.copy()
    # "table" and "check" are reserved SQL words -> give them safe names
    df = df.rename(columns={"table": "table_name", "check": "check_name"})
    df.columns = [c.upper() for c in df.columns]           # Snowflake convention: UPPERCASE columns
    success, _, nrows, _ = write_pandas(
        conn, df, table_name=table, schema=schema,
        auto_create_table=True,     # create the table from the DataFrame's columns
        overwrite=True,             # replace old data -> running the script twice is safe
        quote_identifiers=False,    # plain uppercase names, easy to query in SQL
    )
    if not success:
        raise RuntimeError(f"Upload failed for {schema}.{table}")
    return nrows


if __name__ == "__main__":
    with get_connection() as conn:
        for path, schema, table in RAW_TABLES:
            n = upload(conn, read_raw(path), schema, table)
            print(f"{schema}.{table:<18} {n:>5} rows")

        for path, schema, table in CLEAN_TABLES + REPORT_TABLES:
            n = upload(conn, read_typed(path), schema, table)
            print(f"{schema}.{table:<18} {n:>5} rows")

        # Double-check: count the rows directly in Snowflake
        cur = conn.cursor()
        cur.execute("""
            SELECT 'RAW.PURCHASE_ORDERS', COUNT(*) FROM RAW.PURCHASE_ORDERS
            UNION ALL SELECT 'CLEAN.PURCHASE_ORDERS', COUNT(*) FROM CLEAN.PURCHASE_ORDERS
            UNION ALL SELECT 'CLEAN.QUARANTINE_ORDERS', COUNT(*) FROM CLEAN.QUARANTINE_ORDERS
        """)
        print("\nCheck in Snowflake:")
        for name, count in cur.fetchall():
            print(f"  {name:<26} {count}")