# Auto Insurance Fraud Detection

## Project overview

I built this project to explore how machine learning can help an insurance company identify motor claims that may need closer investigation.

The dataset contains information spread across customer demographics, insurance policies, claims and vehicles. I brought these sources together, explored how fraud-labelled claims differed from non-fraud claims, and developed a reusable machine-learning workflow to estimate fraud risk.

My focus was not just to achieve a high accuracy score. I wanted to understand the data, make sensible modelling decisions, compare different algorithms and evaluate the trade-off between detecting fraudulent claims and incorrectly flagging genuine customers.

**This is a decision-support project:** a high-risk prediction indicates that a claim may deserve further review. It does not prove fraud or replace an investigator.

## The problem I worked on

Insurance fraud can increase claim costs and investigation workload. At the same time, genuine claims should not be unnecessarily delayed because a model raises a false alarm.

I approached this as an imbalanced binary-classification problem using the historical `ReportedFraud` label:

- `Y` — fraud-labelled claim
- `N` — non-fraud-labelled claim

The original training data contains **28,836 labelled records**: 7,785 fraud-labelled claims and 21,051 non-fraud claims. After combining the source tables, the original notebook reports 42 columns. A separate 8,912-row test set is also part of the original dataset.

## How I approached the analysis

### 1. I understood and combined the data

The information was distributed across separate tables. I examined the available fields and combined customer demographics, policy details, claim information and vehicle attributes using `CustomerID`.

The vehicle data was stored in an attribute/value format, so I pivoted it into a claim-level structure before joining it with the other tables. I also added checks around the joins to catch duplicate keys rather than silently creating extra records.

### 2. I explored the data before modelling

I inspected data types, missing values, distributions and the relationship between the target label and the available variables.

Some of the areas I explored included:

- Incident type, collision type and incident severity.
- Claim amounts, injuries, witnesses and number of vehicles.
- Policy characteristics such as deductible, premium and coverage.
- Customer demographics and profile information.
- Vehicle make, model and year.
- Incident location and authorities contacted.

This helped me understand the dataset and identify variables worth examining during feature preparation. I treated patterns as associations in the data, not as proof that a particular characteristic causes fraud.

### 3. I cleaned the data and prepared features

The source files contain inconsistent missing-value markers, including values such as `?`, `???`, `-1` and `-5`. I updated the data-loading process to recognise these as missing values before modelling.

I then prepared the features by:

- Excluding record identifiers and raw address fields from model inputs.
- Deriving policy age at the incident from available date fields.
- Imputing missing numerical values using the median.
- Imputing missing categorical values using the most frequent category.
- Scaling numerical features.
- One-hot encoding categorical features and allowing for categories not seen during training.

I placed preprocessing inside the scikit-learn pipeline so that imputation, scaling and encoding are learned from the training data rather than from the validation or holdout data. This helps prevent data leakage.

### 4. I compared machine-learning models

I set up three classification approaches:

| Model | Why I included it |
|---|---|
| Logistic Regression | A baseline that is relatively straightforward to interpret. |
| Random Forest | To capture non-linear patterns and interactions between variables. |
| Extra Trees | To compare another tree-ensemble approach with more randomised splits. |

I used stratified five-fold cross-validation to compare the models while maintaining the fraud/non-fraud class balance across folds. I used PR-AUC (average precision) for model selection because accuracy alone can hide poor performance on the fraud class.

### 5. I evaluated the model from a business perspective

I created a stratified 70/30 training and holdout split. The holdout data is kept separate from model fitting and preprocessing.

The evaluation includes:

- **Precision:** Of the claims flagged, how many were fraud-labelled?
- **Recall:** Of the fraud-labelled claims, how many did the model identify?
- **F1-score:** How well did precision and recall balance?
- **PR-AUC and ROC-AUC:** How well did the model rank claims across different thresholds?
- **Confusion matrix:** How many false alarms and missed fraud cases occurred?
- **Accuracy:** Included as context, rather than the only measure of success.

The pipeline currently uses 0.50 as the reference classification threshold. In an insurance setting, I would choose the operating threshold based on investigation capacity and the relative cost of missed fraud versus unnecessary investigations.

## What I observed in the original analysis

In my exploratory notebook, I examined how the fraud label varied across incident severity, selected hobby categories, policy characteristics, customer information and claim-related variables. The notebook's decision-tree feature-importance output ranked incident-severity categories highly, alongside selected hobby categories and several policy/claim variables.

These findings helped me understand which parts of the dataset showed potentially useful patterns. They are dataset-specific associations, not causal explanations and not evidence against any individual policyholder.

The original notebook also reports a KNN result of approximately **93.9% accuracy and 88.2% fraud-class F1-score** on its split. I retain this as a historical notebook result only. It was produced by the original notebook workflow, not by the newer reusable pipeline described above, so the figures should not be treated as a direct comparison with newly generated pipeline metrics.

**Reproducibility note:** I have not claimed fresh model metrics from the new pipeline because the source CSV files are not included in this public repository. The pipeline and tests are in place; the training and holdout reports can be generated when the original dataset is supplied locally.

## What I built in the repository

I organised the work into reusable Python modules rather than keeping all functionality in one notebook:

- `data.py` — loads, cleans and combines the source tables.
- `modeling.py` — prepares features and builds preprocessing/model pipelines.
- `train.py` — runs cross-validation, selects a model and evaluates the holdout set.
- `predict.py` — applies a saved model to unseen claims, either from a merged CSV or the raw test tables.
- `tests/` — checks important data-cleaning and feature-preparation behaviour.
- GitHub Actions — runs the automated test workflow when changes are pushed.

Training generates a saved model and reports such as model comparison metrics, holdout metrics, a classification report and a confusion-matrix plot. Generated model files and reports are not committed by default.

## Repository structure

```text
Auto-Insurance-Fraud-Detection/
├── auto_fraud_detection_project.ipynb
├── data/
│   └── raw/
│       ├── train/
│       └── test/
├── src/
│   └── auto_fraud/
│       ├── data.py
│       ├── modeling.py
│       ├── train.py
│       └── predict.py
├── tests/
├── reports/generated/
├── artifacts/
├── docs/
│   └── analysis_approach.md
├── requirements.txt
└── .github/workflows/ci.yml
```

## Run my project

I used Python, Pandas and scikit-learn to build the analysis and modelling workflow.

```bash
git clone https://github.com/dinesh8659/Auto-Insurance-Fraud-Detection.git
cd Auto-Insurance-Fraud-Detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate

pip install -r requirements.txt
```

Place the original training CSV files in `data/raw/train/`:

```text
Train_Demographics.csv
Train_Policy.csv
Train_Claim.csv
Train_Vehicle.csv
Traindata_with_Target.csv
```

Run training and evaluation:

```bash
PYTHONPATH=src python -m auto_fraud.train --data-dir data/raw/train
```

To score a merged unseen-claims CSV:

```bash
PYTHONPATH=src python -m auto_fraud.predict \\
  --model artifacts/auto_fraud_model.joblib \\
  --input data/processed/unseen_claims.csv \\
  --output reports/generated/fraud_predictions.csv
```

To run the tests:

```bash
pytest -q
```

## What I would improve next

If I continued this project towards a real insurance workflow, I would add temporal validation using later claims, probability calibration, threshold selection based on investigation costs, model explanations, fairness checks and monitoring for changes in claim patterns. Any operational use would need human review and appropriate governance.

## Tools and technologies

**Python · Pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Joblib · Pytest · GitHub Actions**

## About me

**Dinesh Vardhan Koppisetti**  
[GitHub](https://github.com/dinesh8659) · [LinkedIn](https://www.linkedin.com/in/dinesh-vardhan-818123209/)
