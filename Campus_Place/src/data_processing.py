import pandas as pd
import numpy as np
import re


TARGET_NAMES = (
    "placementstatus",
    "placedornot",
    "placementresult",
    "placementoutcome",
    "placementdecision",
    "placement",
    "placed",
    "status",
    "outcome",
    "result",
)
ID_NAMES = ("student_id", "roll_no", "name", "email", "sl_no", "serial_no", "id")
OUTCOME_NAMES = ("salary", "salary_lpa", "package", "salarypackage")


def normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def find_target_column(df: pd.DataFrame) -> str | None:
    preferred = {re.sub(r"[^a-z0-9]", "", name) for name in TARGET_NAMES}
    for column in df.columns:
        compact_name = re.sub(r"[^a-z0-9]", "", str(column).lower())
        if compact_name in preferred:
            return column
    return None


def normalize_text(value):
    if pd.isna(value):
        return np.nan
    return str(value).strip().title()


def clean_data(df: pd.DataFrame, target_column: str | None = None) -> tuple[pd.DataFrame, dict]:
    clean = df.copy()
    clean.columns = [normalize_column_name(c) for c in clean.columns]
    original_rows = len(clean)

    clean = clean.drop_duplicates()
    duplicates_removed = original_rows - len(clean)

    target = normalize_column_name(target_column) if target_column else find_target_column(clean)
    if target and target not in clean.columns:
        raise ValueError(f"Selected placement target column was not found: {target_column}")
    if target:
        clean[target] = clean[target].apply(normalize_text)
        clean[target] = clean[target].replace(
            {"Yes": "Placed", "Y": "Placed", "1": "Placed", "True": "Placed",
             "No": "Not Placed", "N": "Not Placed", "0": "Not Placed", "False": "Not Placed"}
        )

    numeric_rules = {}
    for col in ("cgpa", "internships", "skill_count", "salary_lpa"):
        if col in clean.columns:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")
            missing_before = int(clean[col].isna().sum())
            median = clean[col].median()
            if pd.notna(median):
                clean[col] = clean[col].fillna(median)
            numeric_rules[col] = {"missing_imputed": missing_before, "median": median}

    for col in ("branch", "skills"):
        if col in clean.columns:
            clean[col] = clean[col].apply(normalize_text)
            clean[col] = clean[col].fillna("Unknown")

    clean = clean.dropna(how="all")

    if "cgpa" in clean:
        clean = clean[(clean["cgpa"].isna()) | (clean["cgpa"].between(0, 10))]

    report = {
        "original_rows": original_rows,
        "rows": len(clean),
        "duplicates_removed": duplicates_removed,
        "numeric_rules": numeric_rules,
        "target": target,
        "missing_values": int(clean.isna().sum().sum()),
    }
    return clean, report


def prepare_model_data(df: pd.DataFrame):
    target = find_target_column(df)
    if not target:
        raise ValueError("A placement target column is required: placement_status, placed, or status.")

    excluded = set(ID_NAMES) | set(OUTCOME_NAMES) | {target}
    features = [
        c for c in df.columns
        if c not in excluded
    ]
    # Deduplicate while preserving order.
    features = list(dict.fromkeys(features))
    if not features:
        raise ValueError("No usable model features were found.")

    y = df[target].astype(str)
    y_valid = y.isin(["Placed", "Not Placed"])
    X = df.loc[y_valid, features].copy()
    y = y.loc[y_valid]
    if y.nunique() < 2:
        raise ValueError("The target must contain at least two classes: Placed and Not Placed.")
    return X, y
