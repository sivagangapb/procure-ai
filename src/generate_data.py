"""Step 1 - Generate realistic, deliberately messy purchasing data for ProcureAI."""
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

# Reproducibility: same seed -> same data every run
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
fake = Faker("de_DE")
Faker.seed(SEED)

# Folder where the messy data will be saved
RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# --- Business setup: regions, materials and their typical prices ---

# Where our suppliers are located (same 3 regions as in the Bosch job ad)
REGIONS = {
    "Europe": ["Germany", "Italy", "Poland", "Czech Republic"],
    "Asia": ["China", "India", "Vietnam"],
    "North America": ["USA", "Mexico", "Canada"],
}

# How many days a delivery normally takes from each region
BASE_LEAD_DAYS = {"Europe": 10, "Asia": 35, "North America": 20}

# What we buy: material -> (category, normal price per piece in EUR)
MATERIALS = {
    "Control board": ("Electronics", 42.0),
    "Temperature sensor": ("Electronics", 6.5),
    "Display unit": ("Electronics", 18.0),
    "Heat exchanger": ("Metal Parts", 120.0),
    "Burner plate": ("Metal Parts", 35.0),
    "Mounting bracket": ("Metal Parts", 2.2),
    "Housing cover": ("Plastics", 9.0),
    "Pipe fitting": ("Plastics", 1.4),
    "Carton box": ("Packaging", 0.8),
}

# Heating products sell more in autumn/winter -> more orders in those months
# (1 = January, 12 = December; higher number = more orders that month)
MONTH_WEIGHT = {1: 1.3, 2: 1.2, 3: 1.0, 4: 0.8, 5: 0.7, 6: 0.6,
                7: 0.6, 8: 0.8, 9: 1.1, 10: 1.4, 11: 1.5, 12: 1.3}

# --- Suppliers ---

def make_suppliers(n: int = 50) -> pd.DataFrame:
    """Create n clean suppliers."""
    rows = []
    for i in range(1, n + 1):
        region = random.choice(list(REGIONS))           # pick a random region
        rows.append({
            "supplier_id": f"S{i:03d}",                  # S001, S002, ...
            "supplier_name": fake.company(),             # fake German company name
            "country": random.choice(REGIONS[region]),   # a country inside that region
            "region": region,
            # Hidden "truth": how reliable this supplier is (0.85 = 85% on time).
            # Used only to simulate deliveries - NOT saved to the CSV later.
            "_reliability": float(np.clip(np.random.normal(0.85, 0.08), 0.55, 0.99)),
        })
    return pd.DataFrame(rows)


def add_supplier_mess(sup: pd.DataFrame) -> pd.DataFrame:
    """Add classic master-data problems: duplicate suppliers and missing countries."""
    # Pick 6 suppliers and copy them
    dups = sup.sample(6, random_state=SEED).copy()

    # Ways the same name gets typed differently in real systems
    variants = [
        lambda s: s.upper(),                                               # "MÜLLER GMBH"
        lambda s: s + " ",                                                 # extra space at the end
        lambda s: s.replace("ü", "ue").replace("ö", "oe").replace("ä", "ae"),  # umlauts written out
        lambda s: s.replace("GmbH", "G.m.b.H."),                           # different spelling
    ]
    dups["supplier_name"] = [random.choice(variants)(name) for name in dups["supplier_name"]]

    # Give the copies NEW IDs -> the system thinks they are different companies
    dups["supplier_id"] = [f"S{100 + i}" for i in range(len(dups))]
    sup = pd.concat([sup, dups], ignore_index=True)

    # Remove the country for 3 suppliers (missing values)
    sup.loc[sup.sample(3, random_state=1).index, "country"] = None
    return sup


# --- Purchase orders ---

def random_order_date(start=date(2024, 1, 1), end=date(2026, 11, 30)) -> date:
    """Pick a random date, but pick winter days more often (heating season)."""
    while True:
        d = start + timedelta(days=random.randint(0, (end - start).days))
        # Keep the day with a probability that depends on its month weight
        if random.random() < MONTH_WEIGHT[d.month] / 1.5:
            return d


def make_purchase_orders(sup: pd.DataFrame, n: int = 5000) -> pd.DataFrame:
    """Create n clean purchase orders (POs)."""
    rows = []
    for i in range(1, n + 1):
        s = sup.sample(1).iloc[0]                      # pick a random supplier
        material = random.choice(list(MATERIALS))      # pick a random material
        _, base_price = MATERIALS[material]
        order_date = random_order_date()
        rows.append({
            "po_id": f"PO{i:05d}",                                    # PO00001, PO00002, ...
            "supplier_id": s.supplier_id,
            "material": material,
            "quantity": int(np.random.lognormal(mean=5, sigma=0.8)),  # mostly ~150, sometimes big
            "unit_price": round(base_price * np.random.uniform(0.85, 1.15), 2),  # +/- 15% price
            "order_date": order_date,
            "promised_date": order_date + timedelta(days=BASE_LEAD_DAYS[s.region]),
        })
    return pd.DataFrame(rows)


def add_po_mess(po: pd.DataFrame, dup_ids: list[str]) -> pd.DataFrame:
    """Add realistic errors to the purchase orders."""
    po = po.copy()
    po["order_date"] = po["order_date"].astype(str)        # dates as text, like in a CSV export
    po["promised_date"] = po["promised_date"].astype(str)

    # 1. Mixed date formats: 8% written the German way (03.11.2025 instead of 2025-11-03)
    idx = po.sample(frac=0.08, random_state=2).index
    po.loc[idx, "order_date"] = pd.to_datetime(po.loc[idx, "order_date"]).dt.strftime("%d.%m.%Y")

    # 2. Invalid quantities: 40 orders with a negative quantity
    po.loc[po.sample(40, random_state=3).index, "quantity"] *= -1

    # 3. Wrong unit: 30 prices typed in cents instead of euros (x100)
    po.loc[po.sample(30, random_state=4).index, "unit_price"] *= 100

    # 4. 150 orders booked on the DUPLICATE supplier IDs (S100-S105)
    po.loc[po.sample(150, random_state=5).index, "supplier_id"] = np.random.choice(dup_ids, 150)

    # 5. 20 orders pointing to a supplier that doesn't exist
    po.loc[po.sample(20, random_state=6).index, "supplier_id"] = "S999"

    # 6. Double bookings: 25 orders appear twice
    po = pd.concat([po, po.sample(25, random_state=7)], ignore_index=True)
    return po

# --- Deliveries ---

def make_deliveries(po: pd.DataFrame, sup: pd.DataFrame) -> pd.DataFrame:
    """Simulate when each order actually arrived."""
    rel = sup.set_index("supplier_id")["_reliability"]   # lookup: supplier -> reliability
    reg = sup.set_index("supplier_id")["region"]         # lookup: supplier -> region
    rows = []
    for _, r in po.iterrows():
        promised = pd.to_datetime(r.promised_date)

        # Chance of being late
        p_late = 1 - rel.get(r.supplier_id, 0.8)         # unreliable supplier -> higher chance
        if reg.get(r.supplier_id) == "Asia":
            p_late += 0.08                               # long shipping route
        if promised.month in (10, 11, 12, 1):
            p_late += 0.07                               # peak season, everyone orders

        # Late: a few days, sometimes much more. On time: 0-2 days early.
        if random.random() < p_late:
            delay = int(np.random.exponential(6)) + 1
        else:
            delay = -random.randint(0, 2)
        delivered = promised + timedelta(days=delay)

        # 5% partial deliveries (only 80% of the quantity arrived)
        qty = r.quantity if random.random() > 0.05 else int(abs(r.quantity) * 0.8)

        rows.append({"po_id": r.po_id, "delivery_date": delivered.date(), "delivered_qty": qty})

    dl = pd.DataFrame(rows)
    # 3% of delivery dates are missing
    dl.loc[dl.sample(frac=0.03, random_state=8).index, "delivery_date"] = None
    return dl


# --- Run everything and save the raw (messy) files ---

if __name__ == "__main__":
    # 1. Create the clean "truth"
    suppliers = make_suppliers()
    po = make_purchase_orders(suppliers)
    deliveries = make_deliveries(po, suppliers)   # simulated from the CORRECT data

    # 2. Add the mess
    messy_suppliers = add_supplier_mess(suppliers)
    dup_ids = messy_suppliers.loc[
        messy_suppliers["supplier_id"].str[1:].astype(int) >= 100, "supplier_id"
    ].tolist()                                     # -> S100 ... S105
    messy_po = add_po_mess(po, dup_ids)

    # 3. Save - the hidden reliability score is dropped, it never leaves the script
    messy_suppliers.drop(columns="_reliability").to_csv(RAW_DIR / "suppliers.csv", index=False)
    messy_po.to_csv(RAW_DIR / "purchase_orders.csv", index=False)
    deliveries.to_csv(RAW_DIR / "deliveries.csv", index=False)

    print(f"suppliers: {len(messy_suppliers)} rows")
    print(f"purchase_orders: {len(messy_po)} rows")
    print(f"deliveries: {len(deliveries)} rows")
    print("Saved to data/raw/")