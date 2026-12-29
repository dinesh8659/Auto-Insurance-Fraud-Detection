"""Train, compare and evaluate auto-insurance fraud models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from .data import load_training_data, normalise_target
from .modeling import build_models, prepare_features


def run_training(data_dir: str, output_dir: str = "artifacts", report_dir: str = "reports/generated"):
    output = Path(output_dir); reports = Path(report_dir)
    output.mkdir(parents=True, exist_ok=True); reports.mkdir(parents=True, exist_ok=True)
    raw = load_training_data(data_dir)
    y = normalise_target(raw["ReportedFraud"])
    X = prepare_features(raw)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    models = build_models(X_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    fitted = {}
    for name, pipeline in models.items():
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv,
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1", "recall": "recall"},
            n_jobs=1, return_train_score=False,
        )
        fitted[name] = (pipeline, scores)
        rows.append({"model": name, "cv_pr_auc_mean": scores["test_pr_auc"].mean(),
                     "cv_pr_auc_std": scores["test_pr_auc"].std(), "cv_roc_auc_mean": scores["test_roc_auc"].mean(),
                     "cv_f1_mean": scores["test_f1"].mean(), "cv_recall_mean": scores["test_recall"].mean()})
    comparison = pd.DataFrame(rows).sort_values("cv_pr_auc_mean", ascending=False)
    comparison.to_csv(reports / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name][0]
    best_model.fit(X_train, y_train)
    probabilities = best_model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "selected_model": best_name,
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "fraud_rate": float(y.mean()), "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_fraud": float(precision_score(y_test, predictions, zero_division=0)),
        "recall_fraud": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_fraud": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "decision_threshold": 0.5,
        "note": "Holdout metrics from a stratified split. Review threshold and business costs before operational use.",
    }
    (reports / "holdout_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (reports / "classification_report.txt").write_text(classification_report(y_test, predictions, target_names=["Not fraud", "Fraud"], zero_division=0), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(confusion_matrix(y_test, predictions), annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not fraud", "Fraud"], yticklabels=["Not fraud", "Fraud"], ax=ax)
    ax.set(title=f"{best_name} — holdout confusion matrix", xlabel="Predicted", ylabel="Actual")
    fig.tight_layout(); fig.savefig(reports / "confusion_matrix.png", dpi=160); plt.close(fig)
    joblib.dump({"model": best_model, "feature_columns": X.columns.tolist(), "threshold": 0.5, "model_name": best_name}, output / "auto_fraud_model.joblib")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model: {output / 'auto_fraud_model.joblib'}")
    print(f"Saved reports: {reports.resolve()}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train auto-insurance claim fraud models")
    parser.add_argument("--data-dir", default="data/raw/train", help="Folder containing the five training CSV files")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--report-dir", default="reports/generated")
    args = parser.parse_args()
    run_training(args.data_dir, args.output_dir, args.report_dir)


if __name__ == "__main__":
    main()
