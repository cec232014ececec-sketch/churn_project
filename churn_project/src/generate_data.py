"""Generate a synthetic telecom-style customer dataset with realistic churn drivers.

Swap this out for a real dataset (e.g. the IBM/Kaggle Telco Customer Churn CSV)
by placing it at data/churn.csv with a binary `Churn` column (Yes/No or 1/0).
"""
import numpy as np
import pandas as pd
from pathlib import Path

def generate(n=7000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "customer_id": [f"C{100000+i}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "senior_citizen": rng.binomial(1, 0.16, n),
        "partner": rng.choice(["Yes", "No"], n),
        "dependents": rng.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        "tenure_months": rng.integers(0, 73, n),
        "contract": rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24]),
        "internet_service": rng.choice(["DSL", "Fiber optic", "None"], n, p=[0.34, 0.44, 0.22]),
        "tech_support": rng.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        "online_security": rng.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        "payment_method": rng.choice(
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n, p=[0.34, 0.23, 0.22, 0.21]),
        "paperless_billing": rng.choice(["Yes", "No"], n, p=[0.6, 0.4]),
        "support_tickets_90d": rng.poisson(1.2, n),
    })
    base = np.where(df.internet_service == "Fiber optic", 70, np.where(df.internet_service == "DSL", 50, 22))
    df["monthly_charges"] = np.round(base + rng.normal(0, 8, n), 2).clip(18, 120)
    df["total_charges"] = np.round(df.monthly_charges * df.tenure_months + rng.normal(0, 20, n), 2).clip(0)

    # Latent churn logit built from plausible business drivers
    z = (-1.0
         + 1.4 * (df.contract == "Month-to-month")
         - 1.2 * (df.contract == "Two year")
         - 0.04 * df.tenure_months
         + 0.6 * (df.internet_service == "Fiber optic")
         + 0.5 * (df.payment_method == "Electronic check")
         - 0.5 * (df.tech_support == "Yes")
         - 0.4 * (df.online_security == "Yes")
         + 0.012 * (df.monthly_charges - 60)
         + 0.25 * df.support_tickets_90d
         + 0.3 * df.senior_citizen
         + 0.2 * (df.paperless_billing == "Yes"))
    p = 1 / (1 + np.exp(-z))
    df["Churn"] = np.where(rng.random(n) < p, "Yes", "No")

    # Inject a little missingness to exercise the imputers
    mask = rng.random(n) < 0.01
    df.loc[mask, "total_charges"] = np.nan
    return df

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "churn.csv"
    df = generate()
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out}  |  churn rate: {(df.Churn == 'Yes').mean():.1%}")
