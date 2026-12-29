# My analysis approach

## What I wanted to investigate

I approached this project as a motor-insurance fraud classification problem. My aim was to use the available customer, policy, vehicle and claim information to estimate which claims may deserve further investigation.

The target in the labelled data is `ReportedFraud` (`Y` or `N`). I treated the prediction as a risk signal for review, not as a final decision about a policyholder.

## Questions behind my analysis

As I explored the dataset, I focused on questions such as:

- Does the fraud-label distribution vary across incident types or severity levels?
- How do claim amounts, injuries, witnesses and number of vehicles relate to the target?
- Do policy deductible, annual premium, coverage or customer tenure contain useful predictive information?
- Do vehicle characteristics add information to the claim-level data?
- How should I balance missed fraud cases against genuine claims incorrectly flagged for investigation?

These questions guided my exploratory analysis and model evaluation. Any relationship I observed is specific to this dataset and does not establish causation.

## How I prepared the data

1. **Connected the source tables.** I used `CustomerID` to combine demographics, policy and claim information. I pivoted the vehicle attribute/value records into a wider customer-level structure and used join validation to catch duplicate keys.
2. **Standardised missing values.** I handled source placeholders such as `?`, `???`, `-1`, `-5` and text markers as missing values.
3. **Removed unsuitable inputs.** I excluded identifiers and raw address fields from the model features to avoid allowing record identity or overly specific location fields to drive predictions.
4. **Created date-based information.** Where the relevant dates were available, I derived policy age at the time of the incident.
5. **Built preprocessing into the model pipeline.** I used median imputation and scaling for numerical features, and most-frequent imputation and one-hot encoding for categorical features. These transformations are fitted within the training folds.

## Why I compared these models

- **Logistic Regression:** I used it as a simpler baseline.
- **Random Forest:** I included it to model non-linear relationships and interactions.
- **Extra Trees:** I used it as another tree-ensemble comparison.

I used stratified five-fold cross-validation so that the class distribution remained broadly consistent across folds. I selected the model using mean PR-AUC / average precision because the fraud class is smaller than the non-fraud class and I did not want accuracy alone to determine the best model.

## How I evaluated performance

I separated a stratified holdout set from the training data and kept it out of preprocessing and model fitting. I report precision, recall, F1-score, PR-AUC, ROC-AUC and the confusion matrix, with accuracy as an additional reference.

I left 0.50 as the default threshold in the reusable pipeline. For a real claims team, I would work with investigators to select a threshold based on available review capacity and the business impact of false positives and false negatives.

## What the exploratory work showed

The original notebook records 28,836 labelled claims: 7,785 fraud-labelled and 21,051 non-fraud-labelled. Its exploratory analysis and decision-tree feature-importance output highlighted incident-severity categories, selected hobby categories and several policy/claim attributes.

I treat these as exploratory patterns rather than explanations of why fraud occurs. They need to be rechecked on the actual source data and assessed for stability and fairness before they could inform any operational process.

The original notebook reports approximately 93.9% accuracy and 88.2% fraud-class F1 for KNN. I preserve that as a historical notebook result, not as a result from the newer reusable pipeline. Fresh pipeline metrics require the original source CSVs, which are not stored in this public repository.

## Limitations and what I would do next

- Validate on a later time period to test whether performance generalises to future claims.
- Calibrate predicted probabilities and select a threshold using investigation-cost information.
- Add model explanations and review them with claims specialists.
- Check performance across relevant groups and investigate possible proxy effects.
- Monitor data drift, false-positive rates and investigation outcomes.
- Keep a human investigator responsible for decisions about claims.
