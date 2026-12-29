"""Score unseen claims using a trained model artifact."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .data import MISSING_MARKERS, load_unlabelled_data
from .modeling import prepare_features


def _score_frame(bundle: dict, claims: pd.DataFrame) -> pd.DataFrame:
    if claims.empty:
        raise ValueError("No claims were supplied for scoring.")
    ids = claims["CustomerID"].copy() if "CustomerID" in claims.columns else pd.Series(range(len(claims)), name="row_id")
    features = prepare_features(claims)
    features = features.reindex(columns=bundle["feature_columns"])
    probabilities = bundle["model"].predict_proba(features)[:, 1]
    threshold = float(bundle.get("threshold", 0.5))
    return pd.DataFrame({
        "CustomerID": ids,
        "fraud_probability": probabilities,
        "fraud_flag": (probabilities >= threshold).astype(int),
    })


def _save_predictions(result: pd.DataFrame, output_csv: str) -> pd.DataFrame:
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def score_claims(model_path: str, input_csv: str, output_csv: str):
    """Score a single, already-merged claim-level CSV."""
    bundle = joblib.load(model_path)
    claims = pd.read_csv(
        input_csv,
        dtype={"CustomerID": "string"},
        na_values=MISSING_MARKERS,
        keep_default_na=True,
    )
    return _save_predictions(_score_frame(bundle, claims), output_csv)


def score_claim_tables(model_path: str, data_dir: str, output_csv: str):
    """Load the four raw test tables, merge them, and score each claim."""
    bundle = joblib.load(model_path)
    claims = load_unlabelled_data(data_dir)
    return _save_predictions(_score_frame(bundle, claims), output_csv)


def main():
    parser = argparse.ArgumentParser(description="Score unseen auto-insurance claims")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Path to one merged claim-level CSV")
    source.add_argument("--data-dir", help="Folder containing the four unlabelled Test_*.csv source tables")
    parser.add_argument("--model", default="artifacts/auto_fraud_model.joblib")
    parser.add_argument("--output", default="reports/generated/fraud_predictions.csv")
    args = parser.parse_args()

    if args.data_dir:
        result = score_claim_tables(args.model, args.data_dir, args.output)
    else:
        result = score_claims(args.model, args.input, args.output)
    print(f"Scored {len(result):,} claims. Output: {args.output}")
    print(result.head().to_string(index=False))


if __name__ == "__main__":
    main()
