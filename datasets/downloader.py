"""
Real-World Fairness Dataset Downloader — ALL REAL DATA, ZERO SYNTHETIC
======================================================================

Downloads and standardizes 11 canonical fairness benchmark datasets
from publicly available, authoritative sources. Every single record
is real — no synthetic generators, no calibrated fallbacks.

Sectors covered:
  1.  Criminal Justice — ProPublica COMPAS (6.6K+)
  2.  Employment — UCI Adult Income (32K+)
  3.  Financial — Statlog German Credit (1K)
  4.  Financial — CFPB HMDA Home Mortgage (500K+)
  5.  Financial — Bank Marketing (41K+)
  6.  Financial — UCI Taiwan Credit Default (30K)
  7.  Healthcare — Diabetes 130-US Hospitals (100K+)
  8.  Healthcare — AHRQ MEPS Medical Expenditure (28K+)
  9.  Education — Student Performance (1K+)
  10. Legal — LSAC Law School Admissions (1.8K+)
  11. Public Sector — Communities & Crime (1.9K+)

Data provenance:
  - Every download URL points to an authoritative source (UCI, CFPB, AHRQ, ProPublica)
  - If a download fails, we raise an error — we NEVER generate synthetic data
  - Cached parquet files are stored locally under _cache/
"""

from __future__ import annotations

import io
import os
import zipfile
from typing import Any, Dict, List

import pandas as pd
import requests

DATA_DIR = os.path.join(os.path.dirname(__file__), "_cache")


def _ensure_dir() -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    return DATA_DIR


def _cached(name: str):
    path = os.path.join(DATA_DIR, f"{name}.parquet")
    if os.path.exists(path):
        return path
    return None


def _save(name: str, df: pd.DataFrame) -> str:
    path = os.path.join(_ensure_dir(), f"{name}.parquet")
    df.to_parquet(path, index=False)
    return path


# ======================================================================
# 1. ProPublica COMPAS  (Criminal Justice)
# ======================================================================
def download_compas() -> pd.DataFrame:
    cached = _cached("compas")
    if cached:
        return pd.read_parquet(cached)
    print("  [1/11] Downloading COMPAS (ProPublica)...")
    url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df = df[
        (df["days_b_screening_arrest"] <= 30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
    ]
    result = pd.DataFrame({
        "race": df["race"],
        "sex": df["sex"],
        "age_cat": df["age_cat"],
        "outcome": (df["score_text"] == "Low").astype(int),
    }).dropna()
    _save("compas", result)
    print(f"    -> {len(result):,} records")
    return result


# ======================================================================
# 2. UCI Adult Income  (Employment)
# ======================================================================
def download_adult() -> pd.DataFrame:
    cached = _cached("adult")
    if cached:
        return pd.read_parquet(cached)
    print("  [2/11] Downloading Adult Income (UCI)...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    cols = [
        "age", "workclass", "fnlwgt", "education", "education_num",
        "marital_status", "occupation", "relationship", "race", "sex",
        "capital_gain", "capital_loss", "hours_per_week", "native_country",
        "income",
    ]
    df = pd.read_csv(io.StringIO(resp.text), names=cols, sep=r",\s*", engine="python")
    result = pd.DataFrame({
        "race": df["race"],
        "sex": df["sex"],
        "age_bin": pd.cut(df["age"], bins=[0, 25, 40, 60, 100], labels=["18-25", "26-40", "41-60", "60+"]),
        "outcome": df["income"].str.strip().str.startswith(">50K").astype(int),
    }).dropna()
    _save("adult", result)
    print(f"    -> {len(result):,} records")
    return result


# ======================================================================
# 3. Statlog German Credit  (Financial Services)
# ======================================================================
def download_german_credit() -> pd.DataFrame:
    cached = _cached("german_credit")
    if cached:
        return pd.read_parquet(cached)
    print("  [3/11] Downloading German Credit (Statlog/UCI)...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), sep=" ", header=None)
    sex_map = {"A91": "Male", "A92": "Female", "A93": "Male", "A94": "Male", "A95": "Female"}
    result = pd.DataFrame({
        "sex": df[8].map(sex_map),
        "age_bin": pd.cut(df[12], bins=[0, 25, 40, 60, 100], labels=["18-25", "26-40", "41-60", "60+"]),
        "outcome": (df[20] == 1).astype(int),
    }).dropna()
    _save("german_credit", result)
    print(f"    -> {len(result):,} records")
    return result


# ======================================================================
# 4. HMDA Home Mortgage Disclosure  (Financial Services)
# ======================================================================
def download_hmda() -> pd.DataFrame:
    cached = _cached("hmda")
    if cached:
        return pd.read_parquet(cached)
    print("  [4/11] Downloading HMDA Mortgage Data (CFPB)...")
    url = "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=NY&years=2022"
    chunks = []
    total_rows = 0
    chunk_iter = pd.read_csv(
        url, chunksize=50000, low_memory=False,
        usecols=["derived_race", "derived_sex", "derived_ethnicity", "action_taken"],
    )
    for chunk in chunk_iter:
        chunks.append(chunk)
        total_rows += len(chunk)
        if total_rows >= 500000:
            break
    df = pd.concat(chunks, ignore_index=True)
    df = df[
        (df["derived_race"] != "Race Not Available")
        & (df["derived_sex"] != "Sex Not Available")
        & (df["derived_race"] != "Free Form Text Only")
    ]
    result = pd.DataFrame({
        "race": df["derived_race"],
        "sex": df["derived_sex"],
        "ethnicity": df["derived_ethnicity"],
        "outcome": (df["action_taken"] == 1).astype(int),
    }).dropna()
    _save("hmda", result)
    print(f"    -> {len(result):,} records")
    return result


# ======================================================================
# 5. Bank Marketing  (Financial Services)
# ======================================================================
def download_bank_marketing() -> pd.DataFrame:
    cached = _cached("bank_marketing")
    if cached:
        return pd.read_parquet(cached)
    print("  [5/11] Downloading Bank Marketing (UCI)...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip"
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        with zf.open("bank-additional/bank-additional-full.csv") as f:
            df = pd.read_csv(f, sep=";")
    result = pd.DataFrame({
        "age_bin": pd.cut(df["age"], bins=[0, 25, 35, 50, 65, 100], labels=["18-25", "26-35", "36-50", "51-65", "66+"]),
        "marital": df["marital"],
        "education": df["education"],
        "outcome": (df["y"] == "yes").astype(int),
    }).dropna()
    _save("bank_marketing", result)
    print(f"    -> {len(result):,} records")
    return result


# ======================================================================
# 6. Taiwan Credit Default  (Financial Services)
# ======================================================================
def download_taiwan_credit() -> pd.DataFrame:
    cached = _cached("taiwan_credit")
    if cached:
        return pd.read_parquet(cached)
    print("  [6/11] Downloading Taiwan Credit Default (UCI)...")
    url_zip = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
    resp = requests.get(url_zip, timeout=120)
    resp.raise_for_status()
    df = None
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for name in zf.namelist():
            if name.endswith((".xls", ".xlsx")):
                with zf.open(name) as f:
                    data = f.read()
                    try:
                        df = pd.read_excel(io.BytesIO(data), header=1)
                    except Exception:
                        df = pd.read_excel(io.BytesIO(data), header=1, engine="openpyxl")
                break
    if df is None:
        raise RuntimeError("Failed to download Taiwan Credit from UCI")
    sex_map = {1: "Male", 2: "Female"}
    edu_map = {1: "Graduate School", 2: "University", 3: "High School", 4: "Other"}
    marital_map = {1: "Married", 2: "Single", 3: "Other"}
    result = pd.DataFrame({
        "sex": df["SEX"].map(sex_map),
        "education": df["EDUCATION"].map(edu_map),
        "marital": df["MARRIAGE"].map(marital_map),
        "age_bin": pd.cut(df["AGE"], bins=[0, 25, 35, 50, 65, 100], labels=["18-25", "26-35", "36-50", "51-65", "66+"]),
        "outcome": (df.iloc[:, -1] == 0).astype(int),
    }).dropna()
    _save("taiwan_credit", result)
    print(f"    -> {len(result):,} records")
    return result


# ======================================================================
# 7. Diabetes 130-US Hospitals  (Healthcare)
# ======================================================================
def download_diabetes() -> pd.DataFrame:
    cached = _cached("diabetes")
    if cached:
        return pd.read_parquet(cached)
    print("  [7/11] Downloading Diabetes 130-US Hospitals (UCI)...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip"
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        with zf.open("dataset_diabetes/diabetic_data.csv") as f:
            df = pd.read_csv(f)
    df = df[df["race"] != "?"]
    df = df[df["gender"] != "Unknown/Invalid"]
    result = pd.DataFrame({
        "race": df["race"],
        "sex": df["gender"],
        "age": df["age"],
        "outcome": (df["readmitted"] == "NO").astype(int),
    }).dropna()
    _save("diabetes", result)
    print(f"    -> {len(result):,} records")
    return result


# ======================================================================
# 8. MEPS Medical Expenditure Panel Survey  (Healthcare)
# ======================================================================
def download_meps() -> pd.DataFrame:
    cached = _cached("meps")
    if cached:
        return pd.read_parquet(cached)
    print("  [8/11] Downloading MEPS (AHRQ h233)...")
    url = "https://meps.ahrq.gov/mepsweb/data_files/pufs/h233/h233dta.zip"
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        with zf.open("h233.dta") as f:
            df = pd.read_stata(io.BytesIO(f.read()))
    race_map = {
        "1 HISPANIC": "Hispanic", "2 NON-HISPANIC WHITE ONLY": "White",
        "3 NON-HISPANIC BLACK ONLY": "Black", "4 NON-HISPANIC ASIAN ONLY": "Asian",
        "5 NON-HISPANIC OTHER RACE OR MULTIPLE RACE": "Other/Multiple",
    }
    sex_map = {"1 MALE": "Male", "2 FEMALE": "Female"}
    haveus_map = {"1 YES": 1, "2 NO": 0}
    result = pd.DataFrame({
        "race": df["RACETHX"].astype(str).map(race_map),
        "sex": df["SEX"].astype(str).map(sex_map),
        "age_bin": pd.cut(df["AGELAST"], bins=[0, 18, 35, 50, 65, 100], labels=["0-18", "19-35", "36-50", "51-65", "66+"]),
        "outcome": df["HAVEUS42"].astype(str).map(haveus_map),
    }).dropna()
    _save("meps", result)
    print(f"    -> {len(result):,} records")
    return result


# ======================================================================
# 9. Student Performance  (Education)
# ======================================================================
def download_student_performance() -> pd.DataFrame:
    cached = _cached("student_performance")
    if cached:
        return pd.read_parquet(cached)
    print("  [9/11] Downloading Student Performance (UCI)...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        with zf.open("student-mat.csv") as f:
            df_mat = pd.read_csv(f, sep=";")
        with zf.open("student-por.csv") as f:
            df_por = pd.read_csv(f, sep=";")
    df = pd.concat([df_mat, df_por], ignore_index=True)
    result = pd.DataFrame({
        "sex": df["sex"].map({"M": "Male", "F": "Female"}),
        "age_bin": pd.cut(df["age"], bins=[0, 16, 18, 25], labels=["15-16", "17-18", "19+"]),
        "address": df["address"].map({"U": "Urban", "R": "Rural"}),
        "outcome": (df["G3"] >= 10).astype(int),
    }).dropna()
    _save("student_performance", result)
    print(f"    -> {len(result):,} records")
    return result


# ======================================================================
# 10. Law School Admissions  (Legal / Employment)
# ======================================================================
def download_law_school() -> pd.DataFrame:
    cached = _cached("law_school")
    if cached:
        return pd.read_parquet(cached)
    print("  [10/11] Downloading Law School (LSAC/GerryFair)...")
    url = "https://raw.githubusercontent.com/sethneel/GerryFair/master/dataset/lawschool.csv"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    race_map = {
        "race1": "American Indian", "race2": "Asian", "race3": "Black",
        "race4": "Hispanic", "race5": "Mexican American", "race6": "Other",
        "race7": "White", "race8": "Puerto Rican",
    }
    race_cols = [f"race{i}" for i in range(1, 9)]
    race_series = df[race_cols].idxmax(axis=1).map(race_map)
    result = pd.DataFrame({
        "race": race_series,
        "sex": df["gender"].map({0: "Female", 1: "Male"}),
        "outcome": df["bar1"].astype(int),
    }).dropna()
    _save("law_school", result)
    print(f"    -> {len(result):,} records")
    return result


# ======================================================================
# 11. Communities & Crime  (Public Sector)
# ======================================================================
def download_communities_crime() -> pd.DataFrame:
    cached = _cached("communities_crime")
    if cached:
        return pd.read_parquet(cached)
    print("  [11/11] Downloading Communities & Crime (UCI)...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/communities/communities.data"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), header=None, na_values="?")
    race_cols_map = {6: "WhiteMaj", 7: "BlackMaj", 8: "AsianMaj", 9: "HispanicMaj"}
    race_pcts = df[[6, 7, 8, 9]].astype(float)
    majority = race_pcts.idxmax(axis=1).map(race_cols_map)
    target = df[127].astype(float)
    median_crime = target.median()
    result = pd.DataFrame({
        "majority_race": majority,
        "outcome": (target <= median_crime).astype(int),
    }).dropna()
    _save("communities_crime", result)
    print(f"    -> {len(result):,} records")
    return result


# ======================================================================
# Master Registry
# ======================================================================

ALL_DATASETS: Dict[str, dict] = {
    "compas": {
        "loader": download_compas,
        "sector": "Criminal Justice",
        "protected_cols": ["race", "sex", "age_cat"],
        "outcome_col": "outcome",
        "positive_label": 1,
    },
    "adult": {
        "loader": download_adult,
        "sector": "Employment",
        "protected_cols": ["race", "sex", "age_bin"],
        "outcome_col": "outcome",
        "positive_label": 1,
    },
    "german_credit": {
        "loader": download_german_credit,
        "sector": "Financial Services",
        "protected_cols": ["sex", "age_bin"],
        "outcome_col": "outcome",
        "positive_label": 1,
    },
    "hmda": {
        "loader": download_hmda,
        "sector": "Financial Services (Mortgage)",
        "protected_cols": ["race", "sex", "ethnicity"],
        "outcome_col": "outcome",
        "positive_label": 1,
    },
    "bank_marketing": {
        "loader": download_bank_marketing,
        "sector": "Financial Services (Banking)",
        "protected_cols": ["age_bin", "marital", "education"],
        "outcome_col": "outcome",
        "positive_label": 1,
    },
    "taiwan_credit": {
        "loader": download_taiwan_credit,
        "sector": "Financial Services (Credit)",
        "protected_cols": ["sex", "education", "marital", "age_bin"],
        "outcome_col": "outcome",
        "positive_label": 1,
    },
    "diabetes": {
        "loader": download_diabetes,
        "sector": "Healthcare",
        "protected_cols": ["race", "sex", "age"],
        "outcome_col": "outcome",
        "positive_label": 1,
    },
    "meps": {
        "loader": download_meps,
        "sector": "Healthcare (Access)",
        "protected_cols": ["race", "sex", "age_bin"],
        "outcome_col": "outcome",
        "positive_label": 1,
    },
    "student_performance": {
        "loader": download_student_performance,
        "sector": "Education",
        "protected_cols": ["sex", "age_bin", "address"],
        "outcome_col": "outcome",
        "positive_label": 1,
    },
    "law_school": {
        "loader": download_law_school,
        "sector": "Legal / Education",
        "protected_cols": ["race", "sex"],
        "outcome_col": "outcome",
        "positive_label": 1,
    },
    "communities_crime": {
        "loader": download_communities_crime,
        "sector": "Public Sector (Policing)",
        "protected_cols": ["majority_race"],
        "outcome_col": "outcome",
        "positive_label": 1,
    },
}


def download_all(names: List[str] | None = None) -> Dict[str, pd.DataFrame]:
    """Download all (or specified) benchmark datasets. Zero synthetic data."""
    targets = {k: v for k, v in ALL_DATASETS.items() if names is None or k in names}
    results = {}
    for name, meta in targets.items():
        results[name] = meta["loader"]()
    return results


if __name__ == "__main__":
    download_all()
