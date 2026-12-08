"""Step 4 - Machine learning on the clean purchasing data (read from Snowflake).

  Model A: Delivery-risk classifier  -> "Will this order arrive late?"
  Model B: Demand forecast           -> "How much of each material will we order next months?"

Results are written back to Snowflake (ANALYTICS schema) so the dashboard and the AI
assistant can use them, and the trained models are saved to models/.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
SPLIT_DATE = "2026-03-01"   # train on the past, test on the most recent months (like real life)


# ---------------------------------------------------------------------------
# 0. Load data
# ---------------------------------------------------------------------------
def load_orders() -> pd.DataFrame:
    """Read the enriched orders view from Snowflake."""
    from sf_connect import get_connection
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM ANALYTICS.V_ORDERS")
        df = cur.fetch_pandas_all()
    df.columns = [c.lower() for c in df.columns]
    for col in ["order_date", "promised_date", "delivery_date", "order_month"]:
        df[col] = pd.to_datetime(df[col])
    return df


# ---------------------------------------------------------------------------
# Model A - Delivery-risk classifier
# ---------------------------------------------------------------------------
FEATURES_A_CAT = ["supplier_id", "region", "material", "promised_month"]
FEATURES_A_NUM = ["quantity", "promised_lead_days"]


def prepare_delivery_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Only facts that are known WHEN THE ORDER IS PLACED (no delivery info -> no cheating)
    df["promised_month"] = df["promised_date"].dt.month.astype(str)
    df["promised_lead_days"] = (df["promised_date"] - df["order_date"]).dt.days
    return df


def train_delivery_model(df: pd.DataFrame):
    df = prepare_delivery_features(df)
    known = df[df["is_late"].notna()]                      # unknown deliveries can't be used to learn
    train = known[known["order_date"] < SPLIT_DATE]
    test = known[known["order_date"] >= SPLIT_DATE]

    model = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES_A_CAT),
            ("num", "passthrough", FEATURES_A_NUM),
        ])),
        ("clf", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, class_weight="balanced", random_state=42)),
    ])
    X_cols = FEATURES_A_CAT + FEATURES_A_NUM
    model.fit(train[X_cols], train["is_late"].astype(int))

    proba = model.predict_proba(test[X_cols])[:, 1]
    pred = (proba >= 0.5).astype(int)
    y_test = test["is_late"].astype(int)

    print("=== MODEL A: DELIVERY RISK ===")
    print(f"Train: {len(train)} orders (before {SPLIT_DATE}) | Test: {len(test)} orders (after)")
    print(f"Late share in test set: {y_test.mean():.1%}")
    print(f"ROC-AUC: {roc_auc_score(y_test, proba):.3f}   (0.5 = coin flip, 1.0 = perfect)")
    print(classification_report(y_test, pred, target_names=["on time", "late"], digits=2))

    # Which factors does the model rely on? (sum importance back to the original features)
    names = model.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(model.named_steps["clf"].feature_importances_, index=names)
    grouped = imp.groupby(lambda n: next(f for f in X_cols if f in n)).sum().sort_values(ascending=False)
    print("What drives lateness (feature importance):")
    print((grouped * 100).round(1).astype(str) + " %")

    # Risk score for every order -> written to Snowflake
    scored = df[["po_id", "supplier_id", "region", "material", "order_date", "is_late"]].copy()
    scored["late_risk"] = model.predict_proba(df[X_cols])[:, 1].round(3)
    scored["risk_level"] = pd.cut(scored["late_risk"], [0, 0.3, 0.6, 1.0],
                                  labels=["low", "medium", "high"], include_lowest=True).astype(str)
    return model, scored


# ---------------------------------------------------------------------------
# Model B - Demand forecast (monthly quantity per material)
# ---------------------------------------------------------------------------
def monthly_demand(df: pd.DataFrame) -> pd.DataFrame:
    m = (df.groupby(["material", "order_month"], as_index=False)["quantity"].sum()
           .rename(columns={"order_month": "month"}))
    m["month_of_year"] = m["month"].dt.month
    m["t"] = (m["month"].dt.year - 2024) * 12 + m["month"].dt.month   # time index for trend
    return m


def train_demand_model(df: pd.DataFrame):
    m = monthly_demand(df)
    train = m[m["month"] < SPLIT_DATE]
    test = m[m["month"] >= SPLIT_DATE]

    model = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["material"]),
            ("num", "passthrough", ["month_of_year", "t"]),
        ])),
        ("reg", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42)),
    ])
    X_cols = ["material", "month_of_year", "t"]
    model.fit(train[X_cols], train["quantity"])
    pred = model.predict(test[X_cols])

    # Baseline: "same month last year" - a model is only useful if it beats this
    last_year = m.assign(t=m["t"] + 12)[["material", "t", "quantity"]].rename(columns={"quantity": "naive"})
    test = test.merge(last_year, on=["material", "t"], how="left")

    print("\n=== MODEL B: DEMAND FORECAST ===")
    print(f"Train months: before {SPLIT_DATE} | Test months: {test['month'].nunique()}")
    print(f"Average monthly quantity per material: {test['quantity'].mean():.0f}")
    print(f"MAE model:                   {mean_absolute_error(test['quantity'], pred):.0f} units")
    print(f"MAE baseline (last year):    {mean_absolute_error(test['quantity'], test['naive']):.0f} units")

    # Retrain on ALL months, then forecast the next 3 months
    model.fit(m[X_cols], m["quantity"])
    last = m["month"].max()
    future = []
    for k in range(1, 4):
        month = last + pd.DateOffset(months=k)
        for mat in m["material"].unique():
            future.append({"material": mat, "month": month, "month_of_year": month.month,
                           "t": (month.year - 2024) * 12 + month.month})
    future = pd.DataFrame(future)
    future["forecast_quantity"] = model.predict(future[X_cols]).round(0).astype(int)
    print("\nForecast next 3 months (total over all materials):")
    print(future.groupby(future["month"].dt.strftime("%Y-%m"))["forecast_quantity"].sum())
    return model, future[["material", "month", "forecast_quantity"]]


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
def save_to_snowflake(scored: pd.DataFrame, forecast: pd.DataFrame):
    from load_snowflake import upload
    from sf_connect import get_connection
    scored = scored.assign(order_date=scored["order_date"].dt.date)
    forecast = forecast.assign(month=forecast["month"].dt.date)
    with get_connection() as conn:
        n1 = upload(conn, scored, "ANALYTICS", "ML_DELIVERY_RISK")
        n2 = upload(conn, forecast, "ANALYTICS", "ML_DEMAND_FORECAST")
    print(f"\nSaved to Snowflake: ANALYTICS.ML_DELIVERY_RISK ({n1} rows), "
          f"ANALYTICS.ML_DEMAND_FORECAST ({n2} rows)")


if __name__ == "__main__":
    orders = load_orders()
    print(f"Loaded {len(orders)} orders from Snowflake\n")

    risk_model, scored = train_delivery_model(orders)
    demand_model, forecast = train_demand_model(orders)

    joblib.dump(risk_model, MODEL_DIR / "delivery_risk_model.joblib")
    joblib.dump(demand_model, MODEL_DIR / "demand_model.joblib")
    save_to_snowflake(scored, forecast)