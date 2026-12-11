import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "placement_model.joblib"


def train_model(X: pd.DataFrame, y: pd.Series) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]

    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))

    preprocessor = ColumnTransformer(transformers)
    model = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    report = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, pos_label="Placed", zero_division=0)),
        "recall": float(recall_score(y_test, predictions, pos_label="Placed", zero_division=0)),
        "f1": float(f1_score(y_test, predictions, pos_label="Placed", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=["Not Placed", "Placed"]).tolist(),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "features": list(X.columns),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    (MODEL_PATH.with_suffix(".json")).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def predict(input_row: dict):
    if not MODEL_PATH.exists():
        return None
    model = joblib.load(MODEL_PATH)
    frame = pd.DataFrame([input_row])
    return str(model.predict(frame)[0])
