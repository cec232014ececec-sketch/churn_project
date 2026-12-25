"""Score customers: python src/predict.py [input.csv] [output.csv]"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def score(df: pd.DataFrame) -> pd.DataFrame:
    art = joblib.load(ROOT / "models" / "churn_model.joblib")
    X = df.drop(columns=["Churn", "customer_id"], errors="ignore")
    proba = art["pipeline"].predict_proba(X)[:, 1]
    out = df.copy()
    out["churn_probability"] = proba.round(4)
    out["churn_flag"] = (proba >= art["threshold"]).astype(int)
    out["risk_tier"] = pd.cut(proba, [-1, 0.3, 0.6, 1.1], labels=["Low", "Medium", "High"])
    return out.sort_values("churn_probability", ascending=False)


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "churn.csv"
    dst = sys.argv[2] if len(sys.argv) > 2 else ROOT / "reports" / "scored_customers.csv"
    scored = score(pd.read_csv(src))
    scored.to_csv(dst, index=False)
    print(scored[["customer_id", "churn_probability", "risk_tier"]].head(10).to_string(index=False))
    print(f"\nScored {len(scored):,} customers -> {dst}")
