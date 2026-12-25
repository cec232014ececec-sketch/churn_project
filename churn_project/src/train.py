"""Train, compare and evaluate churn models; save the best pipeline + report artifacts."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             average_precision_score, classification_report, f1_score,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def load_data():
    df = pd.read_csv(ROOT / "data" / "churn.csv")
    y = df["Churn"].map({"Yes": 1, "No": 0, 1: 1, 0: 0}).astype(int)
    X = df.drop(columns=["Churn", "customer_id"], errors="ignore")
    return X, y


def build_preprocessor(X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def best_threshold(y_true, proba):
    """Pick the probability cutoff that maximises F1 (swap for a cost-based rule in production)."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[np.argmax(f1[:-1])])


def main():
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Train {X_tr.shape} | Test {X_te.shape} | churn rate {y.mean():.1%}")

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=-1, random_state=SEED),
        "gradient_boosting": GradientBoostingClassifier(random_state=SEED),
    }
    pipes = {name: Pipeline([("prep", build_preprocessor(X)), ("model", m)]) for name, m in candidates.items()}

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_scores = {}
    for name, pipe in pipes.items():
        s = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_scores[name] = (s.mean(), s.std())
        print(f"CV ROC-AUC  {name:20s} {s.mean():.4f} +/- {s.std():.4f}")

    best_name = max(cv_scores, key=lambda k: cv_scores[k][0])
    print(f"\nBest model: {best_name}")

    # Choose the decision threshold on a validation slice of the TRAIN set (never the test set)
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=SEED)
    thr_model = Pipeline([("prep", build_preprocessor(X)), ("model", candidates[best_name].__class__(**candidates[best_name].get_params()))])
    thr_model.fit(X_fit, y_fit)
    thr = best_threshold(y_val, thr_model.predict_proba(X_val)[:, 1])

    best = pipes[best_name].fit(X_tr, y_tr)
    proba = best.predict_proba(X_te)[:, 1]
    pred = (proba >= thr).astype(int)
    metrics = {
        "best_model": best_name,
        "threshold": round(thr, 4),
        "test_roc_auc": round(roc_auc_score(y_te, proba), 4),
        "test_pr_auc": round(average_precision_score(y_te, proba), 4),
        "test_f1": round(f1_score(y_te, pred), 4),
        "cv_roc_auc": {k: [round(v[0], 4), round(v[1], 4)] for k, v in cv_scores.items()},
    }
    print(json.dumps(metrics, indent=2))
    print("\n", classification_report(y_te, pred, target_names=["Stay", "Churn"]))

    joblib.dump({"pipeline": best, "threshold": thr}, ROOT / "models" / "churn_model.joblib")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    RocCurveDisplay.from_predictions(y_te, proba, ax=ax[0]); ax[0].set_title("ROC curve")
    PrecisionRecallDisplay.from_predictions(y_te, proba, ax=ax[1]); ax[1].set_title("Precision-Recall curve")
    ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=["Stay", "Churn"], ax=ax[2], colorbar=False)
    ax[2].set_title(f"Confusion matrix (threshold={thr:.2f})")
    plt.tight_layout(); plt.savefig(ROOT / "reports" / "evaluation.png", dpi=130); plt.close()

    # Permutation importance on raw input columns (model-agnostic, business-readable)
    imp = permutation_importance(best, X_te, y_te, scoring="roc_auc", n_repeats=8, random_state=SEED, n_jobs=-1)
    imp_s = pd.Series(imp.importances_mean, index=X.columns).sort_values()
    imp_s.tail(12).plot.barh(figsize=(7, 5), color="#4C78A8")
    plt.title("Top drivers of churn (permutation importance, drop in AUC)")
    plt.tight_layout(); plt.savefig(ROOT / "reports" / "feature_importance.png", dpi=130); plt.close()
    imp_s.sort_values(ascending=False).to_csv(ROOT / "reports" / "feature_importance.csv", header=["delta_auc"])
    print("Top drivers:\n", imp_s.sort_values(ascending=False).head(6).round(4))

    # Lift by risk decile
    d = pd.DataFrame({"y": y_te.values, "p": proba})
    d["decile"] = pd.qcut(d.p.rank(method="first", ascending=False), 10, labels=range(1, 11))
    lift = d.groupby("decile", observed=True).agg(customers=("y", "size"), churners=("y", "sum"), churn_rate=("y", "mean"))
    lift["lift"] = lift.churn_rate / y_te.mean()
    lift.round(3).to_csv(ROOT / "reports" / "lift_by_decile.csv")
    print("\nLift by risk decile (1 = highest risk):\n", lift.round(2))


if __name__ == "__main__":
    main()
