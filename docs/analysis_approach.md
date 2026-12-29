# Analysis approach and modelling decisions

## Business framing

The target is the historical `ReportedFraud` label. The system estimates risk from claim, policy, vehicle and customer context. It does not determine intent, establish wrongdoing or replace a claims investigator.

## Questions explored

- Does fraud-label frequency vary by incident type or severity?
- Are claim amount, injuries, witnesses, number of vehicles or authority involvement associated with the target?
- Do policy deductible, annual premium, umbrella limit or customer tenure add useful predictive signal?
- Do vehicle age, make and model improve discrimination?
- How does the model trade false negatives against false positives?

The original notebook includes plots and descriptive comparisons for several of these dimensions. Re-run them on the supplied data before treating any pattern as a current finding.

## Data preparation decisions

1. **Join keys:** `CustomerID` connects the source tables. Joins are validated as one-to-one to expose duplicate keys.
2. **Vehicle data:** attribute/value rows are pivoted to one record per customer. The first value is retained if duplicate attribute rows exist; duplicates should be reviewed if they occur.
3. **Missing values:** source-specific placeholder strings are converted to missing values.
4. **Identifiers:** customer/policy/vehicle IDs are excluded as predictive features. Raw incident addresses are also excluded.
5. **Dates:** policy age at incident and customer tenure at incident are derived where date fields exist. Raw date strings are removed.
6. **Categoricals:** one-hot encoding is fitted on training folds and ignores unseen categories at inference.
7. **Numerics:** median imputation and standardisation are fitted inside each training fold.

## Why these models?

- Logistic Regression is a baseline that provides a relatively simple comparison.
- Random Forest models non-linear relationships and interactions while allowing class weighting.
- Extra Trees provides another ensemble benchmark with more randomised split selection.

The workflow uses stratified cross-validation and chooses the model by mean average precision / PR-AUC. This focuses model selection on the positive fraud class instead of relying on overall accuracy.

## Evaluation

The final holdout is not used to fit imputers, encoders, scalers or models. Report precision, recall, F1, PR-AUC, ROC-AUC and the confusion matrix. Keep the 0.50 threshold as a reference only; operational thresholds should reflect investigation capacity and the relative costs of missed fraud and false alarms.

## Historical notebook findings — use with care

The source notebook records 28,836 labelled claims: 7,785 fraud-labelled and 21,051 non-fraud-labelled. Its exploratory tree-importance output places incident-severity categories near the top, with selected hobbies and policy/claim attributes also appearing. These are dataset-specific associations and may be unstable. They are not causal explanations and must not become rules for treating an individual customer unfairly.

The notebook's KNN section reports approximately 93.9% accuracy and 88.2% fraud F1 on its holdout split. This is preserved as historical context only. The new pipeline is designed to provide a consistent, leakage-safe evaluation; fresh metrics must be generated from the actual source data before reporting a final result.

## Risks and next steps

- Test on a later time period to measure temporal generalisation.
- Calibrate probabilities and choose a threshold with business cost data.
- Add SHAP or another explanation method, and review explanations with claims specialists.
- Audit performance across relevant customer groups and investigate proxy effects.
- Monitor drift, false-positive rates, investigation outcomes and model performance.
- Keep a human investigator responsible for claim decisions.
