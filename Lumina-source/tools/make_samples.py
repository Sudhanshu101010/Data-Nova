"""Generate the demo datasets that ship with Lumina.

Run:  python tools/make_samples.py
"""

from __future__ import annotations

import csv
import datetime as dt
import math
import random
from pathlib import Path

SAMPLES = Path(__file__).resolve().parent.parent / "samples"

PRODUCTS = {
    "Wireless Mouse": ("Accessories", 34.0, 0.42),
    "Mechanical Keyboard": ("Accessories", 89.0, 0.38),
    "USB-C Hub": ("Accessories", 54.0, 0.35),
    "27\" 4K Monitor": ("Displays", 379.0, 0.22),
    "34\" Ultrawide Monitor": ("Displays", 649.0, 0.18),
    "Portable Projector": ("Displays", 429.0, 0.16),
    "Noise-Cancelling Headphones": ("Audio", 219.0, 0.31),
    "Studio Earbuds": ("Audio", 129.0, 0.29),
    "Bluetooth Speaker": ("Audio", 79.0, 0.33),
    "Laptop Stand": ("Desk", 49.0, 0.44),
    "Ergonomic Chair": ("Desk", 349.0, 0.27),
    "Standing Desk": ("Desk", 599.0, 0.24),
}

# Relative demand per product (drives the "best seller" story).
POPULARITY = {
    "Wireless Mouse": 1.00,
    "Mechanical Keyboard": 0.78,
    "USB-C Hub": 0.86,
    "27\" 4K Monitor": 0.52,
    "34\" Ultrawide Monitor": 0.24,
    "Portable Projector": 0.18,
    "Noise-Cancelling Headphones": 0.63,
    "Studio Earbuds": 0.55,
    "Bluetooth Speaker": 0.47,
    "Laptop Stand": 0.71,
    "Ergonomic Chair": 0.33,
    "Standing Desk": 0.21,
}

REGION_MULT = {
    "North America": 1.35,
    "Europe": 1.15,
    "Asia Pacific": 0.95,
    "Latin America": 0.55,
    "Middle East & Africa": 0.40,
}

CHANNEL_MULT = {"Online Store": 1.30, "Retail Partner": 0.85, "Direct Sales": 0.62}
SEGMENT_MULT = {"Consumer": 1.00, "Small Business": 0.55, "Enterprise": 0.34}
SEGMENT_UNITS = {"Consumer": (1, 2), "Small Business": (2, 6), "Enterprise": (4, 14)}


def seasonal(month: int) -> float:
    # Q4 holiday lift, slow summer.
    return {1: 0.92, 2: 0.88, 3: 1.00, 4: 0.97, 5: 0.99, 6: 1.02,
            7: 0.93, 8: 0.95, 9: 1.06, 10: 1.12, 11: 1.34, 12: 1.41}[month]


def build_retail(rows: int = 6400, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    start = dt.date(2024, 7, 1)
    total_days = 545  # ~18 months of history
    products = list(PRODUCTS)
    weights = [POPULARITY[p] for p in products]
    out: list[dict] = []
    order_no = 100000

    for _ in range(rows):
        # Growth over time: later dates are slightly more likely.
        t = rng.random() ** 0.82
        day = start + dt.timedelta(days=int(t * total_days))
        product = rng.choices(products, weights=weights, k=1)[0]
        category, price, margin = PRODUCTS[product]
        region = rng.choices(list(REGION_MULT), weights=[m ** 1.7 for m in REGION_MULT.values()], k=1)[0]
        channel = rng.choices(list(CHANNEL_MULT), weights=[m ** 1.5 for m in CHANNEL_MULT.values()], k=1)[0]
        segment = rng.choices(list(SEGMENT_MULT), weights=[m ** 1.3 for m in SEGMENT_MULT.values()], k=1)[0]

        lo, hi = SEGMENT_UNITS[segment]
        units = rng.randint(lo, hi)
        if segment == "Enterprise":
            units = int(units * 1.2)

        qty_factor = seasonal(day.month) * REGION_MULT[region] * CHANNEL_MULT[channel]
        units = max(1, int(round(units * (0.75 + 0.35 * qty_factor) * rng.uniform(0.85, 1.15))))

        discount = rng.choices([0, 0.05, 0.1, 0.15, 0.2, 0.3], weights=[42, 18, 16, 12, 8, 4], k=1)[0]
        if segment == "Enterprise":
            discount = min(0.35, discount + 0.05)
        unit_price = round(price * rng.uniform(0.97, 1.03), 2)
        revenue = round(units * unit_price * (1 - discount), 2)
        unit_cost = round(price * (1 - margin), 2)
        cost = round(units * unit_cost, 2)
        profit = round(revenue - cost, 2)
        satisfaction = min(5.0, max(1.0, round(rng.gauss(4.1 + (margin - 0.3), 0.55), 1)))

        out.append({
            "order_id": f"ORD-{order_no}",
            "order_date": day.isoformat(),
            "product": product,
            "category": category,
            "region": region,
            "channel": channel,
            "customer_segment": segment,
            "units": units,
            "unit_price": unit_price,
            "discount_pct": round(discount * 100, 1),
            "revenue": revenue,
            "cost": cost,
            "profit": profit,
            "satisfaction": satisfaction,
        })
        order_no += 1

    out.sort(key=lambda r: r["order_date"])
    return out


def build_saas(seed: int = 11) -> list[dict]:
    rng = random.Random(seed)
    plans = {"Starter": (29, 0.09), "Growth": (99, 0.055), "Scale": (299, 0.032), "Enterprise": (899, 0.014)}
    regions = ["North America", "Europe", "Asia Pacific", "LATAM"]
    rows = []
    for m in range(24):
        month = dt.date(2023, 1, 1) + dt.timedelta(days=31 * m)
        month = dt.date(month.year, month.month, 1)
        for plan, (price, churn) in plans.items():
            for region in regions:
                base = {"Starter": 420, "Growth": 240, "Scale": 90, "Enterprise": 26}[plan]
                base *= {"North America": 1.4, "Europe": 1.1, "Asia Pacific": 0.9, "LATAM": 0.6}[region]
                growth = 1 + 0.028 * m
                signups = max(0, int(rng.gauss(base * growth, base * 0.12)))
                accounts = max(1, int(signups * rng.uniform(9, 26) * (1 + 0.05 * m)))
                churned = max(0, int(accounts * churn * rng.uniform(0.7, 1.3)))
                mrr = round(accounts * price * rng.uniform(0.97, 1.03), 2)
                tickets = max(0, int(accounts * rng.uniform(0.08, 0.18)))
                nps = min(85, max(5, round(rng.gauss(41 + m * 0.7 + (8 if plan in ("Scale", "Enterprise") else 0), 6))))
                rows.append({
                    "month": month.isoformat(),
                    "plan": plan,
                    "region": region,
                    "new_signups": signups,
                    "active_accounts": accounts,
                    "churned_accounts": churned,
                    "mrr": mrr,
                    "support_tickets": tickets,
                    "nps": nps,
                })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path.relative_to(SAMPLES.parent)} ({len(rows)} rows)")


if __name__ == "__main__":
    write_csv(SAMPLES / "retail_sales.csv", build_retail())
    write_csv(SAMPLES / "saas_growth.csv", build_saas())
