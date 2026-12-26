"""Compare models on whole held-out providers, then fit and export the chosen one.

A fifth of the providers is set aside first and scored once at the end. Model choice uses
repeated cross-validation on the rest, with the rule fixed in advance: take the simplest model
whose average precision is within one standard error of the best.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from data import load_claims  # noqa: E402
from features import FEATURES, LOGGED, provider_table, transform  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 0
BUDGETS = [0.02, 0.05, 0.10, 0.20]


class BiggestBillers:
    """The rule an auditor could apply with a spreadsheet: check the largest totals first."""

    def fit(self, x, y):
        return self

    def predict_proba(self, x):
        s = x["total_paid"].to_numpy()
        return np.column_stack([-s, s])


# simplest first
MODELS = {
    "Biggest billers first": BiggestBillers,
    "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / 0.3, max_iter=2000)),
    "Random forest": lambda: RandomForestClassifier(400, min_samples_leaf=5, max_features=0.4, n_jobs=-1, random_state=SEED),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=8, l2_regularization=5, random_state=SEED),
}


def at_budget(y, s, frac):
    k = max(1, round(frac * len(y)))
    top = np.argsort(-s, kind="stable")[:k]
    return {"checked": k, "precision": float(y[top].mean()), "recall": float(y[top].sum() / y.sum())}


def bootstrap(y, s, fn, n=2000):
    rng, out = np.random.default_rng(SEED), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].any():
            out.append(fn(y[i], s[i]))
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


def main():
    path = ROOT / "data/providers.csv"
    if "--rebuild" in sys.argv or not path.exists():
        provider_table(load_claims()).to_csv(path, float_format="%.6g")
    # always train from the saved table, so a rebuild and a rerun see identical numbers
    fit(pd.read_csv(path, index_col="Provider"))


def fit(table):
    x, y = transform(table), table["Fraud"].to_numpy()
    xa, xb, ya, yb = train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(xa, ya))
    res = {"providers": len(y), "fraud_rate": float(y.mean()), "train": len(ya), "test": len(yb), "cv": {}, "test_results": {}}
    for name, make in MODELS.items():
        ap, auc = [], []
        for tr, va in cv:
            p = make().fit(xa.iloc[tr], ya[tr]).predict_proba(xa.iloc[va])[:, 1]
            ap.append(average_precision_score(ya[va], p))
            auc.append(roc_auc_score(ya[va], p))
        # folds within a repeat share training data, so the error is taken over the 5 repeats
        rep = np.array(ap).reshape(5, 5).mean(1)
        res["cv"][name] = {"pr_auc": float(np.mean(ap)), "pr_auc_fold_sd": float(np.std(ap, ddof=1)),
                           "pr_auc_se": float(np.std(ap, ddof=1) / np.sqrt(5)), "pr_auc_repeat_sd": float(rep.std(ddof=1)), "roc_auc": float(np.mean(auc))}
        print(f"{name:22s} PR-AUC {np.mean(ap):.3f} (fold sd {np.std(ap, ddof=1):.3f})  ROC-AUC {np.mean(auc):.3f}", flush=True)
    best = max(res["cv"].values(), key=lambda r: r["pr_auc"])
    floor = best["pr_auc"] - best["pr_auc_se"]
    chosen = next(n for n, r in res["cv"].items() if r["pr_auc"] >= floor)
    res["chosen"] = chosen
    print("chosen:", chosen)

    fitted = {}
    for name, make in MODELS.items():
        m = fitted[name] = make().fit(xa, ya)
        p = m.predict_proba(xb)[:, 1]
        r = {"pr_auc": float(average_precision_score(yb, p)), "pr_auc_ci": bootstrap(yb, p, average_precision_score),
             "roc_auc": float(roc_auc_score(yb, p)), "roc_auc_ci": bootstrap(yb, p, roc_auc_score),
             "budgets": {str(b): at_budget(yb, p, b) for b in BUDGETS}}
        if name != "Biggest billers first":
            r["brier"] = float(brier_score_loss(yb, p))
            t, q = calibration_curve(yb, p, n_bins=8, strategy="quantile")
            r["calibration"] = {"predicted": q.tolist(), "observed": t.tolist()}
        res["test_results"][name] = r
        print(f"TEST {name:22s} PR-AUC {r['pr_auc']:.3f} {np.round(r['pr_auc_ci'], 3)}  5%: {r['budgets']['0.05']}")
    # paired bootstrap on the same providers: does each model beat the spreadsheet rule?
    rule = fitted["Biggest billers first"].predict_proba(xb)[:, 1]
    res["minus_rule_ci"] = {}
    for name in list(MODELS)[1:]:
        p, rng, diff = fitted[name].predict_proba(xb)[:, 1], np.random.default_rng(SEED), []
        for _ in range(2000):
            i = rng.integers(0, len(yb), len(yb))
            diff.append(average_precision_score(yb[i], p[i]) - average_precision_score(yb[i], rule[i]))
        res["minus_rule_ci"][name] = [float(v) for v in np.percentile(diff, [2.5, 97.5])]
        print(f"{name} minus rule, 95% CI", np.round(res["minus_rule_ci"][name], 3))
    (ROOT / "results/provider_model.json").write_text(json.dumps(res, indent=1))
    return res, fitted, (xa, xb, ya, yb)


if __name__ == "__main__":
    main()
