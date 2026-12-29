"""Leakage-safe preprocessing and model definitions."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

ID_COLUMNS = {"CustomerID", "InsurancePolicyNumber", "VehicleID", "IncidentAddress"}
DATE_COLUMNS = {"DateOfPolicyCoverage", "DateOfIncident", "DOE"}
TARGET_COLUMN = "ReportedFraud"


def prepare_features(frame):
    """Create stable numeric features and remove identifiers/raw date strings."""
    data = frame.copy()
    for column in ("DateOfPolicyCoverage", "DateOfIncident", "DOE"):
        if column in data.columns:
            data[column] = __import__("pandas").to_datetime(data[column], errors="coerce")
    if {"DateOfPolicyCoverage", "DateOfIncident"}.issubset(data.columns):
        data["PolicyAgeAtIncidentDays"] = (
            data["DateOfIncident"] - data["DateOfPolicyCoverage"]
        ).dt.days.clip(lower=0)
    if {"DOE", "DateOfIncident"}.issubset(data.columns):
        data["CustomerTenureAtIncidentDays"] = (data["DateOfIncident"] - data["DOE"]).dt.days.clip(lower=0)
    drop = [column for column in ID_COLUMNS | DATE_COLUMNS | {TARGET_COLUMN} if column in data.columns]
    return data.drop(columns=drop)


def build_preprocessor(features):
    numeric = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in features.columns if column not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ], remainder="drop")


def build_models(features):
    preprocessor = build_preprocessor(features)
    return {
        "Logistic Regression": Pipeline([
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear", random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("preprocess", build_preprocessor(features)),
            ("model", RandomForestClassifier(
                n_estimators=350, min_samples_leaf=2, max_features="sqrt",
                class_weight="balanced_subsample", n_jobs=-1, random_state=42
            )),
        ]),
        "Extra Trees": Pipeline([
            ("preprocess", build_preprocessor(features)),
            ("model", ExtraTreesClassifier(
                n_estimators=350, min_samples_leaf=2, max_features="sqrt",
                class_weight="balanced", n_jobs=-1, random_state=42
            )),
        ]),
    }
