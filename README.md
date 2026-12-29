# Auto Insurance Fraud Detection

A reproducible machine-learning project that analyses historical auto-insurance claims and identifies claims that may require additional fraud review. The project combines customer, policy, incident, vehicle and claim information, compares classification models, and evaluates fraud detection with metrics that matter for an imbalanced business problem.

> **Project status:** The original Google Colab notebook is retained as a historical analysis record. A reusable Python pipeline, tests and automated checks have been added. The source CSV files are not included in this repository, so the new pipeline's results must be generated locally after placing the authorised dataset in the expected folders. The metrics displayed in the old notebook are historical notebook outputs, not results from the new pipeline.

## 1. Business problem

Insurance fraud creates avoidable claim costs, increases investigation workload and can delay genuine customers. Reviewing every claim manually is expensive, while relying only on simple rules can miss patterns spread across multiple data sources.

**The problem addressed:** use historical claim information to estimate whether a new claim is potentially fraudulent, so an insurer can prioritise cases for human investigation.

The model is a decision-support tool. A high-risk prediction is a reason to review a claim, not proof that a customer committed fraud.

## 2. What the project brings together

The original dataset is split across five training tables:

| Source | Example information |
|---|---|
| Demographics | Age, gender, education, occupation, hobbies, financial indicators |
| Policy | Policy duration, coverage, deductible, premium, umbrella limit, relationship |
| Claim | Incident type, collision type, severity, authorities contacted, location, witnesses, injuries and claim amounts |
| Vehicle | Vehicle make, model, year and vehicle identifier |
| Target | ReportedFraud label (Y/N) |

The original notebook reports **28,836 labelled training records**, merged into **42 columns** before feature selection. The target distribution is **21,051 non-fraud claims and 7,785 fraud claims** (approximately 73% / 27%). It also works with a separate 8,912-row test set.

The raw CSV files are deliberately not committed here. Use the files supplied with your dataset or competition, and do not upload private customer data to a public repository.

## 3. Analysis approach — end to end

### Step 1 — Understand the business question and target
- Define `ReportedFraud` as the binary outcome: Y = fraud-labelled, N = non-fraud-labelled.
- Separate claim-level evidence from customer, policy and vehicle context.
- Treat the task as imbalanced binary classification rather than optimising accuracy alone.

### Step 2 — Combine the source tables
- Join demographics, policy and claim records using `CustomerID`.
- Pivot the vehicle attribute/value rows into one row per customer.
- Join the target only for labelled training data.
- Validate one-to-one joins to catch duplicate keys instead of silently multiplying claim records.

### Step 3 — Data quality and exploratory analysis
The original notebook inspected missing values, data types, descriptive statistics and relationships between the target and claim/customer attributes. It explored patterns across:
- incident type, collision type and incident severity;
- incident city/state and authorities contacted;
- customer profile and policy characteristics;
- vehicle details, number of vehicles and claim amounts.

The source files use several non-standard missing-value markers (for example `?`, `???`, `-1`, `-5`, and text placeholders). The new loader normalises these markers before modelling.

### Step 4 — Feature preparation
The new pipeline:
- removes record identifiers and raw address fields that should not act as model signals;
- derives policy age at incident from policy and incident dates when both are available;
- imputes numeric values with the training-fold median;
- imputes categorical values with the training-fold most frequent value;
- scales numeric variables and one-hot encodes categorical variables;
- handles categories not seen during training.

All preprocessing is fitted inside the scikit-learn pipeline. This prevents the validation/test data from being used to learn imputation values, category levels or scaling parameters.

### Step 5 — Compare models fairly
The new workflow compares:
- **Logistic Regression** — interpretable baseline for understanding linear relationships;
- **Random Forest** — captures non-linear patterns and feature interactions;
- **Extra Trees** — a second tree-ensemble benchmark.

It uses stratified five-fold cross-validation on the training partition. The model is selected using mean **PR-AUC (average precision)**, which is informative when the positive class is less common. Class weights are used to account for imbalance without creating synthetic examples before the validation split.

### Step 6 — Evaluate on an untouched holdout set
A stratified 70/30 split is created before fitting the model pipeline. The selected model is evaluated once on the holdout partition using:
- precision — how many flagged claims are actually fraud-labelled;
- recall — how many fraud-labelled claims are detected;
- F1-score — balance between precision and recall;
- PR-AUC and ROC-AUC — ranking quality across thresholds;
- confusion matrix — false positives and missed fraud cases;
- accuracy — included for context, not used as the only success measure.

The default classification threshold is 0.50. In a real insurer, the threshold should be chosen with investigators using the cost of missed fraud, the cost of unnecessary investigation and available review capacity.

### Step 7 — Save the model and reports
Training produces:
- `artifacts/auto_fraud_model.joblib` — fitted preprocessing and model;
- `reports/generated/model_comparison.csv` — cross-validation comparison;
- `reports/generated/holdout_metrics.json` — holdout metrics;
- `reports/generated/classification_report.txt` — class-level precision/recall/F1;
- `reports/generated/confusion_matrix.png` — holdout confusion matrix.

These generated files are excluded from Git by default.

## 4. What the original analysis suggested

The original notebook explored fraud-label differences across incident severity, hobbies, incident timing, policy deductible/premium, customer loyalty, financial indicators and claim amounts. Its decision-tree feature-importance output ranked severity categories highly, followed by selected hobby categories and several policy/claim variables.

These are **exploratory associations**, not causal explanations. They may reflect patterns in this particular dataset and should not be used as standalone rules or as evidence against an individual policyholder.

The original notebook also recorded a KNN result of about **93.9% accuracy and 88.2% fraud-class F1** on its 30% split. Treat this as a historical baseline only: the notebook contains repeated, manually executed preprocessing steps and does not package a single reusable fit/transform workflow. Its ROC-AUC calculation also uses hard class predictions in at least one section, rather than probability scores. The new pipeline regenerates metrics using consistent cross-validation and an untouched holdout set; do not compare the two numbers as if they were produced under identical evaluation conditions.

## 5. Repository structure

```text
Auto-Insurance-Fraud-Detection/
├── auto_fraud_detection_project.ipynb   # Original exploratory notebook
├── data/
│   └── raw/
│       ├── train/                       # Add the five labelled source CSVs
│       └── test/                        # Add the four unlabelled source CSVs
├── src/
│   └── auto_fraud/
│       ├── data.py                      # Loading, cleaning and table joins
│       ├── modeling.py                  # Feature engineering and pipelines
│       ├── train.py                     # CV, model selection and holdout evaluation
│       └── predict.py                   # Score merged claims or four raw test tables
├── tests/                               # Data and feature-engineering tests
├── reports/generated/                   # Generated metrics and plots
├── artifacts/                            # Saved model
├── requirements.txt
└── .github/workflows/ci.yml              # Automated tests
```

## 6. Run the project

### Requirements
- Python 3.10 or newer
- The original auto-insurance training CSV files

### Install

```bash
git clone https://github.com/dinesh8659/Auto-Insurance-Fraud-Detection.git
cd Auto-Insurance-Fraud-Detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Add the training data

Place these five files in `data/raw/train/`:

```text
Train_Demographics.csv
Train_Policy.csv
Train_Claim.csv
Train_Vehicle.csv
Traindata_with_Target.csv
```

### Train and evaluate

```bash
python -m auto_fraud.train --data-dir data/raw/train
```

If running from the repository root without installing the package, use:

```bash
PYTHONPATH=src python -m auto_fraud.train --data-dir data/raw/train
```

### Score a merged, unseen claims CSV

The input must contain the same source feature columns used for training, with one claim per row. Keep `CustomerID` if you want it copied into the output.

```bash
PYTHONPATH=src python -m auto_fraud.predict \
  --model artifacts/auto_fraud_model.joblib \
  --input data/processed/unseen_claims.csv \
  --output reports/generated/fraud_predictions.csv
```

The output includes `fraud_probability` and `fraud_flag`. A flag is a model recommendation for review, not a final fraud decision.

### Run tests

```bash
pytest -q
```

## 7. Key business interpretation

A fraud model should help an insurer answer three operational questions:

1. **Which claims should be reviewed first?** Rank claims by estimated fraud probability.
2. **What is the trade-off?** Higher recall can catch more suspicious claims but may send more genuine claims to investigation.
3. **Can the decision be explained and challenged?** Review claim evidence, model limitations and relevant business rules before taking action.

The next production steps would include threshold selection with investigation-cost data, calibration, explainability (for example SHAP), monitoring for drift, fairness checks, audit logging and human review.

## 8. Limitations

- The source dataset is not included in this repository; results are reproducible only when the matching source CSVs are supplied.
- Historical fraud labels may contain investigation or reporting bias.
- Model associations are not causal explanations.
- A random holdout split does not establish performance on future time periods; temporal validation is recommended before deployment.
- Sensitive characteristics such as age, gender, hobbies, occupation and location require legal, fairness and governance review before operational use.
- The model is a portfolio demonstration and is not approved for real claim decisions.

## 9. Technology stack

**Python · Pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Joblib · Pytest · GitHub Actions**

## 10. Author

**Dinesh Vardhan Koppisetti**  
[GitHub](https://github.com/dinesh8659) · [LinkedIn](https://www.linkedin.com/in/dinesh-vardhan-818123209/)
