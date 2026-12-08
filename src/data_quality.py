"""Step 2 - Data quality: profile the raw data (find problems) and clean it."""
from pathlib import Path
import re
import pandas as pd

RAW_DIR = Path("data/raw")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)


def load_raw():
    """Read the three messy CSV files."""
    sup = pd.read_csv(RAW_DIR / "suppliers.csv")
    po = pd.read_csv(RAW_DIR / "purchase_orders.csv")
    dl = pd.read_csv(RAW_DIR / "deliveries.csv")
    return sup, po, dl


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

if __name__ == "__main__":
    sup, po, dl = load_raw()

    # 1. Profile the raw data and save the "before" report
    before = profile(sup, po, dl)
    before.to_csv(REPORT_DIR / "dq_before.csv", index=False)

    print("=== DATA QUALITY REPORT: RAW DATA ===")
    print(before.to_string(index=False))
    print(f"\nTotal issues found: {before['issues'].sum()}")
    print("\nIssues per dimension:")
    print(before.groupby("dimension")["issues"].sum().sort_values(ascending=False))