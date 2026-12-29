import pandas as pd

from auto_fraud.modeling import prepare_features


def test_prepare_features_engineers_policy_age_and_drops_identifiers():
    frame = pd.DataFrame({
        "CustomerID": ["A"], "InsurancePolicyNumber": [10],
        "DateOfPolicyCoverage": ["2020-01-01"], "DateOfIncident": ["2020-02-01"],
        "InsuredAge": [35], "ReportedFraud": ["Y"],
    })
    result = prepare_features(frame)
    assert "CustomerID" not in result.columns
    assert "ReportedFraud" not in result.columns
    assert result.loc[0, "PolicyAgeAtIncidentDays"] == 31
