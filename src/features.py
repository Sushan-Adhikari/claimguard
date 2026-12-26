"""One row per provider, because the fraud label is given per provider."""
import numpy as np
import pandas as pd

# name -> (short label, sentence used in the app)
FEATURES = {
    "claims": "Claims filed",
    "patients": "Different patients",
    "claims_per_patient": "Claims per patient",
    "inpatient_share": "Share of claims that are hospital stays",
    "total_paid": "Total paid out ($)",
    "mean_paid": "Average paid per claim ($)",
    "max_paid": "Largest single claim ($)",
    "mean_inpatient_paid": "Average paid per hospital stay ($)",
    "mean_claim_days": "Average claim length (days)",
    "mean_admit_days": "Average hospital stay (days)",
    "physicians": "Different attending physicians",
    "claims_per_physician": "Claims per attending physician",
    "mean_diagnoses": "Diagnosis codes per claim",
    "procedure_share": "Share of claims with a procedure",
    "mean_age": "Average patient age",
    "mean_chronic": "Chronic conditions per patient",
    "deceased_share": "Share of claims for patients who died in 2009",
    "states": "States patients live in",
}
LOGGED = ["claims", "patients", "total_paid", "mean_paid", "max_paid", "mean_inpatient_paid", "physicians",
          "claims_per_physician", "states"]


def provider_table(df: pd.DataFrame) -> pd.DataFrame:
    chronic = [c for c in df if c.startswith("ChronicCond_")]
    diag = [c for c in df if c.startswith("ClmDiagnosisCode_")]
    proc = [c for c in df if c.startswith("ClmProcedureCode_")]
    d = df.assign(_diag=df[diag].notna().sum(axis=1), _proc=df[proc].notna().any(axis=1), _chronic=df[chronic].sum(axis=1),
                  _dead=df["DOD"].notna(), _inp_paid=df["InscClaimAmtReimbursed"].where(df["Inpatient"] == 1))
    # admission length only means something for hospital stays
    d["_stay"] = d["AdmitDays"].where(d["Inpatient"] == 1)
    g = d.groupby("Provider")
    t = pd.DataFrame({
        "claims": g.size(),
        "patients": g["BeneID"].nunique(),
        "inpatient_share": g["Inpatient"].mean(),
        "total_paid": g["InscClaimAmtReimbursed"].sum(),
        "mean_paid": g["InscClaimAmtReimbursed"].mean(),
        "max_paid": g["InscClaimAmtReimbursed"].max(),
        "mean_inpatient_paid": g["_inp_paid"].mean().fillna(0),
        "mean_claim_days": g["ClaimDays"].mean(),
        "mean_admit_days": g["_stay"].mean().fillna(0),
        "physicians": g["AttendingPhysician"].nunique().clip(lower=1),
        "mean_diagnoses": g["_diag"].mean(),
        "procedure_share": g["_proc"].mean(),
        "mean_age": g["Age"].mean(),
        "mean_chronic": g["_chronic"].mean(),
        "deceased_share": g["_dead"].mean(),
        "states": g["State"].nunique(),
    })
    t["claims_per_patient"] = t["claims"] / t["patients"]
    t["claims_per_physician"] = t["claims"] / t["physicians"]
    t = t[list(FEATURES)].astype(float)
    t["Fraud"] = g["Fraud"].first()
    return t


def transform(x: pd.DataFrame) -> pd.DataFrame:
    x = x[list(FEATURES)].copy()
    x[LOGGED] = np.log1p(x[LOGGED])
    return x
