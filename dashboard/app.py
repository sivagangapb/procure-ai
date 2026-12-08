"""ProcureAI dashboard - live on Snowflake.

Run:  uv run streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from sf_connect import get_connection  # noqa: E402

st.set_page_config(page_title="ProcureAI", page_icon="📦", layout="wide")


# ---------------------------------------------------------------------------
# Data: read the ANALYTICS layer from Snowflake (cached for 10 minutes)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=600)
def query(sql: str) -> pd.DataFrame:
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute(sql)
        df = cur.fetch_pandas_all()
    df.columns = [c.lower() for c in df.columns]
    return df


orders = query("SELECT * FROM ANALYTICS.V_ORDERS")
suppliers = query("SELECT * FROM ANALYTICS.V_SUPPLIER_PERFORMANCE")
monthly = query("SELECT * FROM ANALYTICS.V_MONTHLY_SPEND ORDER BY ORDER_MONTH")
savings = query("SELECT * FROM ANALYTICS.V_PRICE_SAVINGS")
dq = query("SELECT * FROM ANALYTICS.DQ_COMPARISON")
risk = query("SELECT * FROM ANALYTICS.ML_DELIVERY_RISK")
forecast = query("SELECT * FROM ANALYTICS.ML_DEMAND_FORECAST ORDER BY MONTH")

# ---------------------------------------------------------------------------
# Sidebar filter
# ---------------------------------------------------------------------------
st.sidebar.title("📦 ProcureAI")
st.sidebar.caption("Purchasing data quality, analytics & AI - live from Snowflake")
regions = st.sidebar.multiselect("Region", sorted(orders["region"].unique()),
                                 default=sorted(orders["region"].unique()))
o = orders[orders["region"].isin(regions)]
s = suppliers[suppliers["region"].isin(regions)]

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Suppliers", "Savings", "Data quality", "AI insights"])

# ---------------------------------------------------------------------------
# 1. Overview
# ---------------------------------------------------------------------------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total spend", f"€{o['spend_eur'].sum() / 1e6:.1f}M")
    c2.metric("Orders", f"{len(o):,}")
    c3.metric("On-time rate", f"{(1 - o['is_late'].mean()) * 100:.1f}%")
    c4.metric("Avg lead time", f"{o['lead_time_days'].mean():.0f} days")

    m = monthly[monthly["region"].isin(regions)]
    st.plotly_chart(px.bar(m, x="order_month", y="spend_eur", color="region",
                           title="Monthly spend by region (heating season peaks in autumn/winter)",
                           labels={"spend_eur": "Spend (€)", "order_month": "Month"}),
                    width="stretch")

    by_region = (o.groupby("region")
                   .agg(spend_eur=("spend_eur", "sum"), late_rate=("is_late", "mean"))
                   .reset_index())
    by_region["late_rate"] = (by_region["late_rate"] * 100).round(1)
    st.plotly_chart(px.bar(by_region, x="region", y="late_rate", text="late_rate",
                           title="Late delivery rate by region (%)",
                           labels={"late_rate": "Late deliveries (%)", "region": ""}),
                    width="stretch")

# ---------------------------------------------------------------------------
# 2. Suppliers - the risk matrix
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Supplier risk matrix: spend vs reliability")
    st.caption("Top-left = high spend but unreliable → the suppliers to talk to first.")
    st.plotly_chart(px.scatter(s, x="on_time_rate_pct", y="total_spend_eur", color="region",
                               size="orders", hover_name="supplier_name",
                               labels={"on_time_rate_pct": "On-time rate (%)",
                                       "total_spend_eur": "Total spend (€)"}),
                    width="stretch")
    st.dataframe(s.sort_values("on_time_rate_pct")[
        ["supplier_id", "supplier_name", "region", "orders", "total_spend_eur",
         "on_time_rate_pct", "avg_delay_when_late_days", "avg_lead_time_days"]],
        hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# 3. Savings
# ---------------------------------------------------------------------------
with tab3:
    total_saving = savings["potential_saving_eur"].sum()
    total_spend = orders["spend_eur"].sum()
    c1, c2 = st.columns(2)
    c1.metric("Theoretical saving potential", f"€{total_saving / 1e6:.2f}M")
    c2.metric("Share of total spend", f"{total_saving / total_spend * 100:.1f}%")
    st.caption("Upper bound: if every material were bought at the best supplier's average price. "
               "Check capacity, quality and on-time rate before switching suppliers.")

    by_mat = (savings.groupby("material", as_index=False)["potential_saving_eur"].sum()
                     .sort_values("potential_saving_eur", ascending=False))
    st.plotly_chart(px.bar(by_mat, x="material", y="potential_saving_eur",
                           title="Saving potential by material",
                           labels={"potential_saving_eur": "Potential saving (€)", "material": ""}),
                    width="stretch")
    st.dataframe(savings.sort_values("potential_saving_eur", ascending=False).head(15),
                 hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# 4. Data quality
# ---------------------------------------------------------------------------
with tab4:
    before, after = dq["issues_before"].sum(), dq["issues_after"].sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("Issues in raw data", f"{before}")
    c2.metric("Issues after cleaning", f"{after}", delta=f"{after - before}", delta_color="inverse")
    c3.metric("Remaining", "flagged missing delivery dates")

    by_dim = dq.groupby("dimension", as_index=False)[["issues_before", "issues_after"]].sum()
    long = by_dim.melt(id_vars="dimension", var_name="stage", value_name="issues")
    long["stage"] = long["stage"].map({"issues_before": "Before", "issues_after": "After"})
    st.plotly_chart(px.bar(long, x="dimension", y="issues", color="stage", barmode="group",
                           title="Data quality issues per dimension: before vs after cleaning",
                           labels={"dimension": "", "issues": "Issues"}),
                    width="stretch")
    st.dataframe(dq, hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# 5. AI insights
# ---------------------------------------------------------------------------
with tab5:
    st.subheader("Delivery risk (ML model)")
    r = risk[risk["region"].isin(regions)]
    counts = r["risk_level"].value_counts().reindex(["low", "medium", "high"]).fillna(0)
    c1, c2, c3 = st.columns(3)
    c1.metric("Low risk orders", int(counts["low"]))
    c2.metric("Medium risk orders", int(counts["medium"]))
    c3.metric("High risk orders", int(counts["high"]))

    check = r[r["is_late"].notna()].groupby("risk_level", as_index=False)["is_late"].mean()
    check["is_late"] = (check["is_late"] * 100).round(1)
    st.plotly_chart(px.bar(check, x="risk_level", y="is_late", text="is_late",
                           category_orders={"risk_level": ["low", "medium", "high"]},
                           title="Does the risk score work? Actual late rate per predicted risk level (%)",
                           labels={"is_late": "Actually late (%)", "risk_level": "Predicted risk"}),
                    width="stretch")

    st.subheader("Demand forecast - next 3 months")
    st.plotly_chart(px.bar(forecast, x="month", y="forecast_quantity", color="material",
                           title="Forecast quantity per material",
                           labels={"forecast_quantity": "Units", "month": "Month"}),
                    width="stretch")