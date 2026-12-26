"""Loading and light cleaning of the public healthcare provider fraud data."""
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/train_claims.csv"
URL = "https://huggingface.co/datasets/hwolff/healthcare-provider-fraud/resolve/main/Train_ProviderWithPatientDetailsdata.csv"
SHA256 = "6bbb72dba51f03ea78fcfe270187793e12cda3a287dc01dfddc90db95ca99690"
PHYSICIANS = ["AttendingPhysician", "OperatingPhysician", "OtherPhysician"]


def download():
    RAW.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, RAW)
    digest = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{RAW} has an unexpected checksum: {digest}")


def load_claims() -> pd.DataFrame:
    if not RAW.exists():
        download()
    dates = ["ClaimStartDt", "ClaimEndDt", "AdmissionDt", "DischargeDt", "DOB"]
    df = pd.read_csv(RAW, low_memory=False, parse_dates=dates)
    df["Fraud"] = (df["PotentialFraud"] == "Yes").astype(int)
    df["Inpatient"] = df["AdmissionDt"].notna().astype(int)
    df["ClaimDays"] = (df["ClaimEndDt"] - df["ClaimStartDt"]).dt.days
    df["AdmitDays"] = (df["DischargeDt"] - df["AdmissionDt"]).dt.days.fillna(0)
    # Age on the day of the claim. The file's own Age column uses the date of death when there is one.
    df["Age"] = (df["ClaimStartDt"] - df["DOB"]).dt.days / 365.25
    df["DeductibleAmtPaid"] = df["DeductibleAmtPaid"].fillna(0)
    df["RenalDiseaseIndicator"] = (df["RenalDiseaseIndicator"].astype(str).isin(["1", "Y"])).astype(int)
    for c in [c for c in df if c.startswith("ChronicCond_")]:
        df[c] = (df[c] == 1).astype(int)
    return df
