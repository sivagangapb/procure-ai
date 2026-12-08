"""Step 2 - Data quality: profile the raw data (find problems), clean it, and prove the improvement.

Outputs:
  reports/dq_before.csv         - problems in the raw data
  reports/cleaning_log.csv      - what was fixed, quarantined or flagged
  reports/quarantine_orders.csv - orders set aside for a human to check
  reports/dq_after.csv          - problems left after cleaning
  reports/dq_comparison.csv     - before vs after, side by side
  data/clean/*.csv              - the cleaned, trusted data
"""
import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")
REPORT_DIR = Path("reports")
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


def load_raw():
    """Read the three messy CSV files."""
    sup = pd.read_csv(RAW_DIR / "suppliers.csv")
    po = pd.read_csv(RAW_DIR / "purchase_orders.csv")
    dl = pd.read_csv(RAW_DIR / "deliveries.csv")
    return sup, po, dl


# =====================================================================
# PART A - PROFILING (find the problems)
# =====================================================================

# --- Dimension 1: Completeness - is anything missing? ---

def check_completeness(df: pd.DataFrame, table: str) -> list[dict]:
    """Count empty cells in every column."""
    findings = []
    for col in df.columns:
        n = int(df[col].isna().sum())          # how many empty cells in this column
        if n > 0:
            findings.append({
                "table": table,
                "dimension": "Completeness",
                "check": f"missing {col}",
                "issues": n,
                "share_pct": round(n / len(df) * 100, 2),   # % of rows affected
            })
    return findings


# --- Dimension 2: Uniqueness - is anything duplicated? ---

def normalize_name(name):
    """Bring a company name into one standard form so spelling variants match."""
    if pd.isna(name):
        return name
    s = str(name).lower().strip()                                   # lowercase, trim spaces
    s = s.replace("ü", "ue").replace("ö", "oe").replace("ä", "ae").replace("ß", "ss")
    s = s.replace("g.m.b.h.", "gmbh")                               # unify legal form
    s = re.sub(r"[^a-z0-9 ]", " ", s)                               # remove punctuation
    return re.sub(r"\s+", " ", s).strip()                           # collapse double spaces


def check_uniqueness(sup: pd.DataFrame, po: pd.DataFrame) -> list[dict]:
    findings = []

    # a) Duplicate suppliers: same normalized name, different ID
    norm = sup["supplier_name"].map(normalize_name)
    n_dup_sup = int(norm.duplicated().sum())
    findings.append({"table": "suppliers", "dimension": "Uniqueness",
                     "check": "duplicate supplier (same name, different ID)",
                     "issues": n_dup_sup, "share_pct": round(n_dup_sup / len(sup) * 100, 2)})

    # b) Exact duplicate order rows (double bookings)
    n_dup_rows = int(po.duplicated().sum())
    findings.append({"table": "purchase_orders", "dimension": "Uniqueness",
                     "check": "exact duplicate rows (double booking)",
                     "issues": n_dup_rows, "share_pct": round(n_dup_rows / len(po) * 100, 2)})

    # c) Duplicate PO numbers (an order number must be unique)
    n_dup_ids = int(po["po_id"].duplicated().sum())
    findings.append({"table": "purchase_orders", "dimension": "Uniqueness",
                     "check": "duplicate po_id",
                     "issues": n_dup_ids, "share_pct": round(n_dup_ids / len(po) * 100, 2)})
    return findings


# --- Dimension 3: Validity - are the values allowed? ---

def check_validity(po: pd.DataFrame) -> list[dict]:
    findings = []

    # a) Quantity must be positive
    n_bad_qty = int((po["quantity"] <= 0).sum())
    findings.append({"table": "purchase_orders", "dimension": "Validity",
                     "check": "quantity <= 0",
                     "issues": n_bad_qty, "share_pct": round(n_bad_qty / len(po) * 100, 2)})

    # b) Price must be positive
    n_bad_price = int((po["unit_price"] <= 0).sum())
    findings.append({"table": "purchase_orders", "dimension": "Validity",
                     "check": "unit_price <= 0",
                     "issues": n_bad_price, "share_pct": round(n_bad_price / len(po) * 100, 2)})

    # c) Price outliers: more than 5x the median price of the same material
    median_price = po.groupby("material")["unit_price"].transform("median")
    n_outliers = int((po["unit_price"] > 5 * median_price).sum())
    findings.append({"table": "purchase_orders", "dimension": "Validity",
                     "check": "price > 5x material median (likely cents instead of euros)",
                     "issues": n_outliers, "share_pct": round(n_outliers / len(po) * 100, 2)})
    return findings


# --- Dimension 4: Consistency - is the same thing written the same way? ---

def check_consistency(po: pd.DataFrame) -> list[dict]:
    # A correct date looks like 2025-11-03 (ISO format: YYYY-MM-DD)
    iso = po["order_date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")
    n_bad = int((~iso).sum())                       # ~ means "NOT"
    return [{"table": "purchase_orders", "dimension": "Consistency",
             "check": "order_date not in ISO format (YYYY-MM-DD)",
             "issues": n_bad, "share_pct": round(n_bad / len(po) * 100, 2)}]


# --- Dimension 5: Referential integrity - do the links between tables work? ---

def check_references(sup: pd.DataFrame, po: pd.DataFrame, dl: pd.DataFrame) -> list[dict]:
    findings = []

    # a) Orders pointing to a supplier that doesn't exist
    n_orphan = int((~po["supplier_id"].isin(sup["supplier_id"])).sum())
    findings.append({"table": "purchase_orders", "dimension": "Referential integrity",
                     "check": "supplier_id not found in suppliers",
                     "issues": n_orphan, "share_pct": round(n_orphan / len(po) * 100, 2)})

    # b) Deliveries pointing to an order that doesn't exist
    n_orphan_dl = int((~dl["po_id"].isin(po["po_id"])).sum())
    findings.append({"table": "deliveries", "dimension": "Referential integrity",
                     "check": "po_id not found in purchase_orders",
                     "issues": n_orphan_dl, "share_pct": round(n_orphan_dl / len(dl) * 100, 2)})

    # c) Impact of duplicate suppliers: orders booked on a duplicate ID
    norm = sup["supplier_name"].map(normalize_name)
    dup_ids = sup.loc[norm.duplicated(), "supplier_id"]          # the 2nd, 3rd... copies
    n_on_dup = int(po["supplier_id"].isin(dup_ids).sum())
    findings.append({"table": "purchase_orders", "dimension": "Uniqueness",
                     "check": "orders booked on a duplicate supplier ID",
                     "issues": n_on_dup, "share_pct": round(n_on_dup / len(po) * 100, 2)})
    return findings


# --- Run all checks together ---

def profile(sup: pd.DataFrame, po: pd.DataFrame, dl: pd.DataFrame) -> pd.DataFrame:
    """Run every data quality check and return one report table."""
    findings = []
    findings += check_completeness(sup, "suppliers")
    findings += check_completeness(po, "purchase_orders")
    findings += check_completeness(dl, "deliveries")
    findings += check_uniqueness(sup, po)
    findings += check_validity(po)
    findings += check_consistency(po)
    findings += check_references(sup, po, dl)
    return pd.DataFrame(findings)


# =====================================================================
# PART B - CLEANING (fix what is certain, quarantine what is unknowable,
#                    flag what is missing - never guess)
# =====================================================================

def clean_suppliers(sup: pd.DataFrame):
    """Merge duplicate suppliers into one master record and fill missing countries."""
    log = []
    sup = sup.copy()

    # 1. Trim spaces ("Renner " -> "Renner")
    sup["supplier_name"] = sup["supplier_name"].str.strip()

    # 2. Find duplicates via the normalized name; the FIRST ID per name becomes the "master"
    sup["name_key"] = sup["supplier_name"].map(normalize_name)
    master_id = sup.groupby("name_key")["supplier_id"].transform("first")

    # 3. Translation table: every ID -> its master ID (e.g. S105 -> S049)
    id_map = dict(zip(sup["supplier_id"], master_id))

    # 4. Keep only the master records
    n_dup = int((sup["supplier_id"] != master_id).sum())
    sup = sup[sup["supplier_id"] == master_id].drop(columns="name_key")
    log.append({"action": "FIX", "step": "merge duplicate suppliers into one master record",
                "rows_affected": n_dup})

    # 5. Missing country: don't guess -> mark as "Unknown" so someone can follow up
    n_missing = int(sup["country"].isna().sum())
    sup["country"] = sup["country"].fillna("Unknown")
    log.append({"action": "FLAG", "step": "missing country set to 'Unknown' for follow-up",
                "rows_affected": n_missing})

    return sup.reset_index(drop=True), id_map, log


def parse_mixed_dates(s: pd.Series) -> pd.Series:
    """Read dates written either as 2025-11-03 (ISO) or 03.11.2025 (German)."""
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")       # try ISO first
    german = pd.to_datetime(s, format="%d.%m.%Y", errors="coerce")    # then German
    return iso.fillna(german)                                         # take whichever worked


def clean_purchase_orders(po: pd.DataFrame, id_map: dict, valid_ids: pd.Series):
    """Clean the orders. Returns (clean orders, quarantined orders, log)."""
    log = []
    po = po.copy()

    # 1. Remove duplicates FIRST - otherwise every other error is counted twice
    n = len(po)
    po = po.drop_duplicates()
    log.append({"action": "FIX", "step": "remove exact duplicate rows (double bookings)",
                "rows_affected": n - len(po)})
    n = len(po)
    po = po.drop_duplicates(subset="po_id", keep="first")
    log.append({"action": "FIX", "step": "remove remaining duplicate po_id",
                "rows_affected": n - len(po)})

    # 2. One date format for everything
    n_german = int((~po["order_date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")).sum())
    po["order_date"] = parse_mixed_dates(po["order_date"])
    po["promised_date"] = parse_mixed_dates(po["promised_date"])
    log.append({"action": "FIX", "step": "convert German dates to ISO format",
                "rows_affected": n_german})

    # 3. Move orders from duplicate suppliers to the master supplier (mail forwarding)
    remapped = po["supplier_id"].map(id_map)
    n_remap = int((remapped.notna() & (remapped != po["supplier_id"])).sum())
    po["supplier_id"] = remapped.fillna(po["supplier_id"])
    log.append({"action": "FIX", "step": "re-assign orders from duplicate to master supplier",
                "rows_affected": n_remap})

    # 4. Prices typed in cents: we know the right value -> divide by 100
    median_price = po.groupby("material")["unit_price"].transform("median")
    cents = po["unit_price"] > 5 * median_price
    po.loc[cents, "unit_price"] = (po.loc[cents, "unit_price"] / 100).round(2)
    log.append({"action": "FIX", "step": "fix prices entered in cents (divide by 100)",
                "rows_affected": int(cents.sum())})

    # 5. Things we CAN'T fix -> quarantine for a human to check
    bad_qty = po["quantity"] <= 0
    unknown_sup = ~po["supplier_id"].isin(valid_ids)
    to_quarantine = bad_qty | unknown_sup

    quarantine = po[to_quarantine].copy()
    quarantine["reason"] = ""
    quarantine.loc[bad_qty[to_quarantine], "reason"] += "quantity <= 0; "
    quarantine.loc[unknown_sup[to_quarantine], "reason"] += "unknown supplier; "
    po = po[~to_quarantine]

    log.append({"action": "QUARANTINE", "step": "orders with quantity <= 0",
                "rows_affected": int(bad_qty.sum())})
    log.append({"action": "QUARANTINE", "step": "orders with unknown supplier",
                "rows_affected": int(unknown_sup.sum())})

    return po.reset_index(drop=True), quarantine.reset_index(drop=True), log


def clean_deliveries(dl: pd.DataFrame, clean_po: pd.DataFrame):
    """Keep deliveries of valid orders; flag (don't guess) missing dates."""
    log = []
    dl = dl.copy()

    # 1. Deliveries of quarantined orders are set aside too
    n = len(dl)
    dl = dl[dl["po_id"].isin(clean_po["po_id"])]
    log.append({"action": "QUARANTINE", "step": "deliveries belonging to quarantined orders",
                "rows_affected": n - len(dl)})

    # 2. Missing delivery date: keep the row, add a flag column
    dl["delivery_date"] = pd.to_datetime(dl["delivery_date"], errors="coerce")
    dl["delivery_date_missing"] = dl["delivery_date"].isna()
    log.append({"action": "FLAG", "step": "missing delivery date (kept, not guessed)",
                "rows_affected": int(dl["delivery_date_missing"].sum())})

    return dl.reset_index(drop=True), log


# =====================================================================
# PART C - RUN: profile -> clean -> profile again -> compare -> save
# =====================================================================

if __name__ == "__main__":
    sup, po, dl = load_raw()

    # 1. BEFORE: profile the raw data
    before = profile(sup, po, dl)
    before.to_csv(REPORT_DIR / "dq_before.csv", index=False)

    # 2. CLEAN: suppliers first (we need the id_map for the orders)
    sup_c, id_map, log_sup = clean_suppliers(sup)
    po_c, quarantine, log_po = clean_purchase_orders(po, id_map, sup_c["supplier_id"])
    dl_c, log_dl = clean_deliveries(dl, po_c)

    cleaning_log = pd.DataFrame(log_sup + log_po + log_dl)
    cleaning_log.to_csv(REPORT_DIR / "cleaning_log.csv", index=False)
    quarantine.to_csv(REPORT_DIR / "quarantine_orders.csv", index=False)

    # 3. Save the clean data (dates written as ISO text)
    for col in ["order_date", "promised_date"]:
        po_c[col] = po_c[col].dt.strftime("%Y-%m-%d")
    dl_c["delivery_date"] = dl_c["delivery_date"].dt.strftime("%Y-%m-%d")
    sup_c.to_csv(CLEAN_DIR / "suppliers.csv", index=False)
    po_c.to_csv(CLEAN_DIR / "purchase_orders.csv", index=False)
    dl_c.to_csv(CLEAN_DIR / "deliveries.csv", index=False)

    # 4. AFTER: run the SAME checks on the clean data
    after = profile(sup_c, po_c, dl_c.drop(columns="delivery_date_missing"))
    after.to_csv(REPORT_DIR / "dq_after.csv", index=False)

    # 5. Compare before vs after
    comparison = before.merge(after, on=["table", "dimension", "check"],
                              how="left", suffixes=("_before", "_after"))
    comparison["issues_after"] = comparison["issues_after"].fillna(0).astype(int)
    comparison = comparison[["table", "dimension", "check", "issues_before", "issues_after"]]
    comparison.to_csv(REPORT_DIR / "dq_comparison.csv", index=False)

    # 6. Print the story
    print("=== CLEANING LOG ===")
    print(cleaning_log.to_string(index=False))
    print("\n=== DATA QUALITY: BEFORE vs AFTER ===")
    print(comparison.to_string(index=False))
    print(f"\nIssues before: {comparison['issues_before'].sum()}  ->  "
          f"after: {comparison['issues_after'].sum()}")
    print(f"Rows: suppliers {len(sup)} -> {len(sup_c)}, "
          f"orders {len(po)} -> {len(po_c)} (+{len(quarantine)} quarantined), "
          f"deliveries {len(dl)} -> {len(dl_c)}")