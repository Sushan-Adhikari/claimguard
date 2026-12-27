import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from explain import ROOT, best_split, explain  # noqa: E402
from features import FEATURES, provider_table, transform  # noqa: E402
from train import at_budget  # noqa: E402


def claims():
    base = {"ChronicCond_A": 1, "ClmDiagnosisCode_1": "x", "ClmDiagnosisCode_2": None, "ClmProcedureCode_1": None, "DOD": pd.NaT,
            "ClaimDays": 0, "AdmitDays": 0.0, "Age": 70.0, "State": 1}
    rows = [("P1", 1, "B1", 100, 0, "D1"), ("P1", 1, "B1", 300, 1, "D1"), ("P2", 0, "B2", 50, 0, None)]
    return pd.DataFrame([{**base, "Provider": p, "Fraud": f, "BeneID": b, "InscClaimAmtReimbursed": a, "Inpatient": i,
                          "AttendingPhysician": d, "AdmitDays": 4.0 * i} for p, f, b, a, i, d in rows])


def test_provider_table():
    t = provider_table(claims())
    assert list(t.columns) == [*FEATURES, "Fraud"]
    p = t.loc["P1"]
    assert (p.claims, p.patients, p.claims_per_patient, p.total_paid, p.max_paid) == (2, 1, 2, 400, 300)
    assert p.mean_admit_days == 4  # averaged over hospital stays only
    assert t.loc["P2", "physicians"] == 1  # a missing physician must not cause a division by zero
    assert np.isfinite(transform(t)).all().all()


def test_label_is_not_a_feature():
    assert "Fraud" not in FEATURES and "Fraud" not in transform(provider_table(claims()))


def test_at_budget():
    r = at_budget(np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.1, 0.2]), 0.5)
    assert r == {"checked": 2, "precision": 0.5, "recall": 0.5}


def test_best_split():
    r = best_split(np.array([4.0, 1.0, 3.0, 2.0]), np.array([1, 0, 1, 0]))
    assert (r["gini"], r["threshold"], r["below"], r["above"]) == (0, 2.5, [0, 2], [2, 2])


def test_explanation_matches_the_data():
    held = [p["id"] for p in json.loads((ROOT / "web/data/app.json").read_text())["providers"]]
    new = explain(pd.read_csv(ROOT / "data/providers.csv", index_col="Provider"), held)
    assert new == json.loads((ROOT / "web/data/how.json").read_text())
