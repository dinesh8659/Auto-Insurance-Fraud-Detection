"""Load and validate the multi-table auto insurance claims data."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

MISSING_MARKERS = ["-1", "-5", "?", "???", "MISSEDDATA", "MISSINGVALUE", "MISSINGVAL", "N/A", "NULL", ""]


def _read_csv(path: Path) -> pd.DataFrame:
    # Parse sentinel values as missing during CSV ingestion. Doing this at read
    # time also catches numeric -1/-5 values that pandas would otherwise infer
    # as integers and that a later string-only replace would miss.
    frame = pd.read_csv(
        path,
        dtype={"CustomerID": "string"},
        na_values=MISSING_MARKERS,
        keep_default_na=True,
    )
    frame.columns = [str(column).strip() for column in frame.columns]
    frame = frame.replace(MISSING_MARKERS, np.nan)
    for column in frame.select_dtypes(include="object").columns:
        frame[column] = frame[column].map(lambda value: value.strip() if isinstance(value, str) else value)
    return frame


def _find_file(directory: Path, expected_name: str) -> Path:
    if not directory.exists():
        raise FileNotFoundError(f"Data directory does not exist: {directory}")
    matches = [p for p in directory.iterdir() if p.is_file() and p.name.lower() == expected_name.lower()]
    if not matches:
        raise FileNotFoundError(f"Missing {expected_name} in {directory}. See the README for the expected data layout.")
    return matches[0]


def _vehicle_wide(vehicle: pd.DataFrame) -> pd.DataFrame:
    required = {"CustomerID", "VehicleAttribute", "VehicleAttributeDetails"}
    missing = required.difference(vehicle.columns)
    if missing:
        raise ValueError(f"Vehicle data is missing columns: {sorted(missing)}")
    wide = vehicle.pivot_table(
        index="CustomerID", columns="VehicleAttribute", values="VehicleAttributeDetails",
        aggfunc="first", dropna=False
    ).reset_index()
    wide.columns.name = None
    wide.columns = [str(column) for column in wide.columns]
    return wide


def merge_claim_tables(tables: Iterable[pd.DataFrame], include_target: bool = True) -> pd.DataFrame:
    """Merge demographics, policy, claim, vehicle and optionally target tables by CustomerID."""
    tables = list(tables)
    expected = 5 if include_target else 4
    if len(tables) != expected:
        raise ValueError(f"Expected {expected} tables, received {len(tables)}")
    demographics, policy, claim, vehicle = tables[:4]
    target = tables[4] if include_target else None
    for label, frame in zip(("demographics", "policy", "claim"), (demographics, policy, claim)):
        if "CustomerID" not in frame.columns:
            raise ValueError(f"{label} table must contain CustomerID")
    merged = demographics.merge(policy, on="CustomerID", how="inner", validate="one_to_one")
    merged = merged.merge(claim, on="CustomerID", how="inner", validate="one_to_one")
    merged = merged.merge(_vehicle_wide(vehicle), on="CustomerID", how="left", validate="one_to_one")
    if include_target:
        if target is None or not {"CustomerID", "ReportedFraud"}.issubset(target.columns):
            raise ValueError("Target table must contain CustomerID and ReportedFraud")
        merged = merged.merge(target[["CustomerID", "ReportedFraud"]], on="CustomerID", how="inner", validate="one_to_one")
    if merged.empty:
        raise ValueError("The source tables produced no joined claims. Check CustomerID values.")
    return merged


def load_training_data(data_dir: str | Path) -> pd.DataFrame:
    directory = Path(data_dir)
    names = ["Train_Demographics.csv", "Train_Policy.csv", "Train_Claim.csv", "Train_Vehicle.csv", "Traindata_with_Target.csv"]
    return merge_claim_tables([_read_csv(_find_file(directory, name)) for name in names], include_target=True)


def load_unlabelled_data(data_dir: str | Path) -> pd.DataFrame:
    """Load and merge the four unlabelled test tables."""
    directory = Path(data_dir)
    names = ["Test_Demographics.csv", "Test_Policy.csv", "Test_Claim.csv", "Test_Vehicle.csv"]
    return merge_claim_tables([_read_csv(_find_file(directory, name)) for name in names], include_target=False)


def normalise_target(target: pd.Series) -> pd.Series:
    mapping = {"Y": 1, "YES": 1, "TRUE": 1, "1": 1, "N": 0, "NO": 0, "FALSE": 0, "0": 0}
    values = target.astype("string").str.strip().str.upper().map(mapping)
    if values.isna().any():
        unknown = sorted(target[values.isna()].astype(str).unique().tolist())
        raise ValueError(f"Unrecognised target values: {unknown}")
    return values.astype("int8")
