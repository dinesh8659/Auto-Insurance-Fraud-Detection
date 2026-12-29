"""Score unseen claims using a trained model artifact."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .data import load_unlabelled_data
from .modeling import prepare_features


def score_claims(model_path: str, input_csv: str, output_csv: str):
    bundle = joblib.load(model_path)
    claims = pd.read_csv(input_csv, dtype={"CustomerID": "string"})
    ids = claims["CustomerID"].copy() if "CustomerID" in claims.columns else pd.Series(range(len(claims)), name="row_id")
    features = prepare_features(claims)
    features = features.reindex(columns=bundle["feature_columns"])
    probabilities = bundle["model"].predict_proba(features)[:, 1]
    threshold = float(bundle.get("threshold", 0.5))
    result = pd.DataFrame({"CustomerID": ids, "fraud_probability": probabilities,
                           "fraud_flag": (probabilities >= threshold).astype(int)})
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description="Score merged unseen claim records")
    parser.add_argument("--model", default="artifacts/auto_fraud_model.joblib")
    parser.add_argument("--input", required=True, help="Merged claim-level CSV with the same source fields as training")
    parser.add_argument("--output", default="reports/generated/fraud_predictions.csv")
    args = parser.parse_args()
    result = score_claims(args.model, args.input, args.output)
    print(f"Scored {len(result):,} claims. Output: {args.output}")
    print(result.head().to_string(index=False))


if __name__ == "__main__":
    main()
