"""Step 5 - ProcureAI assistant: ask purchasing questions in plain English.

Flow:  question -> LLM writes SQL -> safety check -> Snowflake runs it -> LLM explains the result

Run:   uv run uvicorn api.main:app --reload
Open:  http://127.0.0.1:8000/docs
"""
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from sf_connect import get_connection  # noqa: E402

load_dotenv()

# Works with OpenAI, or with a local Ollama model (set LLM_BASE_URL=http://localhost:11434/v1)
llm = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", "ollama"),
    base_url=os.getenv("LLM_BASE_URL") or None,
)
MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
MAX_ROWS = 50

# ---------------------------------------------------------------------------
# 1. What the LLM is allowed to know: the tables it may query (only ANALYTICS)
# ---------------------------------------------------------------------------
SCHEMA = """
Snowflake database PROCURE_AI, schema ANALYTICS. Only these tables/views exist:

V_ORDERS (one row per purchase order, clean data)
  PO_ID, SUPPLIER_ID, SUPPLIER_NAME, COUNTRY, REGION ('Europe','Asia','North America'),
  MATERIAL, QUANTITY, UNIT_PRICE, SPEND_EUR, ORDER_DATE, PROMISED_DATE, DELIVERY_DATE,
  DELIVERED_QTY, ORDER_MONTH, DAYS_LATE, IS_LATE (1 late, 0 on time, NULL unknown),
  LEAD_TIME_DAYS, IS_PARTIAL (1 = partial delivery)

V_SUPPLIER_PERFORMANCE (one row per supplier)
  SUPPLIER_ID, SUPPLIER_NAME, REGION, COUNTRY, ORDERS, TOTAL_SPEND_EUR, ON_TIME_RATE_PCT,
  AVG_DELAY_WHEN_LATE_DAYS, AVG_LEAD_TIME_DAYS, PARTIAL_DELIVERIES

V_MONTHLY_SPEND (one row per month and region)
  ORDER_MONTH, REGION, ORDERS, QUANTITY, SPEND_EUR

V_PRICE_SAVINGS (one row per material and supplier)
  MATERIAL, SUPPLIER_ID, SUPPLIER_NAME, AVG_PRICE, BEST_PRICE, PRICE_ABOVE_BEST_PCT,
  QUANTITY, POTENTIAL_SAVING_EUR

ML_DELIVERY_RISK (model output, one row per order)
  PO_ID, SUPPLIER_ID, REGION, MATERIAL, ORDER_DATE, IS_LATE, LATE_RISK (0-1), RISK_LEVEL ('low','medium','high')

ML_DEMAND_FORECAST (model output)
  MATERIAL, MONTH, FORECAST_QUANTITY

DQ_COMPARISON (data quality before vs after cleaning)
  TABLE_NAME, DIMENSION, CHECK_NAME, ISSUES_BEFORE, ISSUES_AFTER
"""

SQL_PROMPT = f"""You are a purchasing analyst who writes Snowflake SQL.
{SCHEMA}
Rules:
- Write ONE read-only SELECT query (WITH ... SELECT is fine). Never modify data.
- Always prefix tables with ANALYTICS. (e.g. ANALYTICS.V_ORDERS).
- Use only the columns listed above. Round money and percentages to 2 decimals.
- Return ONLY the SQL, no explanation, no markdown.
"""

ANSWER_PROMPT = """You are a helpful purchasing analyst. Answer the user's question in 2-4 short
sentences, using ONLY the query result given. Mention the key numbers. If the result is empty,
say that no data matched. Do not invent anything."""

# ---------------------------------------------------------------------------
# 2. Safety: the LLM's SQL is never trusted blindly
# ---------------------------------------------------------------------------
FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|DROP|ALTER|CREATE|TRUNCATE|GRANT|REVOKE|COPY|PUT|GET|CALL|USE)\b",
    re.IGNORECASE,
)


def clean_sql(text: str) -> str:
    """Remove ```sql fences the model might add, and the trailing semicolon."""
    text = re.sub(r"```(?:sql)?", "", text, flags=re.IGNORECASE).strip()
    return text.rstrip(";").strip()


def check_sql(sql: str) -> None:
    """Raise an error if the SQL is not a single, read-only query on the ANALYTICS layer."""
    if not re.match(r"^(SELECT|WITH)\b", sql, re.IGNORECASE):
        raise ValueError("Only SELECT queries are allowed.")
    if ";" in sql:
        raise ValueError("Only one statement is allowed.")
    if FORBIDDEN.search(sql):
        raise ValueError("The query contains a forbidden keyword.")
    if re.search(r"\b(RAW|CLEAN)\.", sql, re.IGNORECASE):
        raise ValueError("Only the ANALYTICS layer may be queried.")


# ---------------------------------------------------------------------------
# 3. The pipeline: question -> SQL -> rows -> answer
# ---------------------------------------------------------------------------
def generate_sql(question: str) -> str:
    resp = llm.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": SQL_PROMPT},
                  {"role": "user", "content": question}],
    )
    return clean_sql(resp.choices[0].message.content)


def run_sql(sql: str) -> list[dict]:
    with get_connection(schema="ANALYTICS") as conn:
        cur = conn.cursor()
        cur.execute(f"SELECT * FROM ({sql}) LIMIT {MAX_ROWS}")   # hard row limit
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def explain(question: str, rows: list[dict]) -> str:
    resp = llm.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": ANSWER_PROMPT},
                  {"role": "user", "content": f"Question: {question}\nQuery result: {rows}"}],
    )
    return resp.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# 4. The API
# ---------------------------------------------------------------------------
app = FastAPI(title="ProcureAI Assistant",
              description="Ask purchasing questions in plain English - answered from Snowflake.")


class Question(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(q: Question):
    sql = generate_sql(q.question)
    try:
        check_sql(sql)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Unsafe query blocked: {e} | SQL: {sql}")
    try:
        rows = run_sql(sql)
    except Exception as e:  # e.g. the LLM used a column that doesn't exist
        raise HTTPException(status_code=400, detail=f"Query failed: {e} | SQL: {sql}")
    return {"question": q.question, "sql": sql, "rows": rows, "answer": explain(q.question, rows)}