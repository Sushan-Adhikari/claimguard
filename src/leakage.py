"""Is the original 0.94 accuracy real?

The 2024 project trained a claim-level random forest on a random split of claims. The fraud
label belongs to the *provider*, and so do many of the features (PRV_* totals). With a random
split, claims from one provider land on both sides, so the model can recognise the provider
instead of learning what fraud looks like. This script measures that by changing only the split.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).parent))
from data import load_claims  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 0


def claim_features(df: pd.DataFrame) -> pd.DataFrame:
    """Claim, patient and provider-total features in the style of the original notebook."""
    chronic = [c for c in df if c.startswith("ChronicCond_")]
    base = ["InscClaimAmtReimbursed", "DeductibleAmtPaid", "RenalDiseaseIndicator", *chronic,
            "IPAnnualReimbursementAmt", "IPAnnualDeductibleAmt", "OPAnnualReimbursementAmt",
            "OPAnnualDeductibleAmt", "ClaimDays", "AdmitDays", "Age"]
    x = df[base].copy()
    g = df.groupby("Provider")
    for c in ["InscClaimAmtReimbursed", "DeductibleAmtPaid", "IPAnnualReimbursementAmt",
              "OPAnnualReimbursementAmt", "ClaimDays", "AdmitDays", "RenalDiseaseIndicator", "Age"]:
        x[f"PRV_{c}"] = g[c].transform("sum")
    x["PRV_Claims"] = g["ClaimID"].transform("size")
    return x


def score(y, p):
    return {"accuracy": accuracy_score(y, p >= 0.5), "f1": f1_score(y, p >= 0.5, zero_division=0),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}


def main():
    df = load_claims()
    x, y, groups = claim_features(df), df["Fraud"].to_numpy(), pd.factorize(df["Provider"])[0]
    models = {
        "Always say not fraud": lambda: DummyClassifier(strategy="most_frequent"),
        "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "Decision tree": lambda: DecisionTreeClassifier(random_state=SEED),
        "Random forest": lambda: RandomForestClassifier(60, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
    }
    splits = {
        "random": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y)),
        "by_provider": list(GroupKFold(5, shuffle=True, random_state=SEED).split(x, y, groups)),
    }
    out = {"claims": len(df), "providers": int(df.Provider.nunique()), "claim_fraud_rate": float(y.mean()), "models": {}}
    tr, te = splits["random"][0]
    out["test_claims_with_provider_in_training"] = float(np.isin(groups[te], groups[tr]).mean())
    for name, make in models.items():
        out["models"][name] = {}
        for kind, folds in splits.items():
            rows = []
            for a, b in folds:
                m = make().fit(x.iloc[a], y[a])
                rows.append(score(y[b], m.predict_proba(x.iloc[b])[:, 1]))
            r = pd.DataFrame(rows)
            out["models"][name][kind] = {k: {"mean": float(r[k].mean()), "sd": float(r[k].std())} for k in r}
            print(f"{name:22s} {kind:12s} " + "  ".join(f"{k} {r[k].mean():.3f}±{r[k].std():.3f}" for k in r), flush=True)
    (ROOT / "results/leakage.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
