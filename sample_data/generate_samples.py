"""Generate realistic sample datasets and a demo project for DATAMIND AI."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_retail_sales(seed: int = 42, n: int = 600) -> pd.DataFrame:
    """Generate a realistic retail sales dataset with intentional quality nuances."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n, freq="12h")
    regions = rng.choice(["North", "South", "East", "West", " north "], size=n, p=[0.26, 0.24, 0.24, 0.22, 0.04])
    categories = rng.choice(["Electronics", "Home & Office", "Apparel", "Accessories"], size=n, p=[0.35, 0.25, 0.22, 0.18])
    channels = rng.choice(["Online", "Retail Store", "Partner"], size=n, p=[0.55, 0.32, 0.13])

    base_price = np.where(categories == "Electronics", 320.0, np.where(categories == "Home & Office", 145.0, np.where(categories == "Apparel", 65.0, 35.0)))
    units = rng.integers(1, 10, size=n)
    discount = np.round(rng.uniform(0.0, 0.25, size=n), 2)
    unit_price = np.round(base_price * rng.normal(1.0, 0.12, size=n), 2)
    revenue = np.round(units * unit_price * (1 - discount), 2)
    cost = np.round(revenue * rng.uniform(0.52, 0.72, size=n), 2)
    profit = np.round(revenue - cost, 2)
    satisfaction = np.round(np.clip(rng.normal(4.1, 0.65, size=n) - discount * 0.5, 1.0, 5.0), 1)

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{10000 + i}" for i in range(n)],
            "order_date": dates.strftime("%Y-%m-%d"),
            "region": regions,
            "category": categories,
            "channel": channels,
            "units_sold": units,
            "unit_price": unit_price,
            "discount_rate": discount,
            "revenue": revenue,
            "profit": profit,
            "customer_rating": satisfaction,
        }
    )

    # Inject realistic missing values and 5 duplicate rows for Data Quality demo
    miss_idx = rng.choice(n, size=18, replace=False)
    df.loc[miss_idx[:10], "customer_rating"] = np.nan
    df.loc[miss_idx[10:], "discount_rate"] = np.nan
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)
    return df


def generate_customer_churn(seed: int = 42, n: int = 500) -> pd.DataFrame:
    """Generate a SaaS customer churn dataset for classification & statistical testing."""
    rng = np.random.default_rng(seed)
    plan = rng.choice(["Starter", "Pro", "Enterprise"], size=n, p=[0.45, 0.38, 0.17])
    tenure_months = rng.integers(1, 60, size=n)
    monthly_spend = np.where(plan == "Starter", 29.0, np.where(plan == "Pro", 99.0, 299.0)) + rng.normal(0, 8, size=n)
    monthly_spend = np.round(np.clip(monthly_spend, 15.0, 450.0), 2)
    support_tickets = rng.poisson(lam=np.where(plan == "Starter", 2.5, 1.4), size=n)
    weekly_active_hrs = np.round(np.clip(rng.normal(8.5, 3.8, size=n), 0.2, 30.0), 1)

    logit = -1.2 + 0.35 * support_tickets - 0.04 * tenure_months - 0.12 * weekly_active_hrs
    prob = 1.0 / (1.0 + np.exp(-logit))
    churned = np.where(rng.random(n) < prob, "Yes", "No")

    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{2000 + i}" for i in range(n)],
            "plan_tier": plan,
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend,
            "support_tickets": support_tickets,
            "weekly_active_hrs": weekly_active_hrs,
            "churned": churned,
        }
    )


def ensure_sample_files(sample_dir: Path) -> None:
    """Write sample CSV datasets to disk if not already present."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    retail_path = sample_dir / "retail_sales.csv"
    churn_path = sample_dir / "customer_churn.csv"
    if not retail_path.exists():
        generate_retail_sales().to_csv(retail_path, index=False)
    if not churn_path.exists():
        generate_customer_churn().to_csv(churn_path, index=False)


if __name__ == "__main__":
    ensure_sample_files(Path(__file__).parent)
