import pandas as pd
import pytest

from auto_fraud.data import merge_claim_tables, normalise_target


def test_normalise_target_maps_labels():
    result = normalise_target(pd.Series(["N", "Y", "n", "y"]))
    assert result.tolist() == [0, 1, 0, 1]


def test_normalise_target_rejects_unknown_labels():
    with pytest.raises(ValueError):
        normalise_target(pd.Series(["maybe"]))


def test_merge_claim_tables_pivots_vehicle_attributes():
    demographics = pd.DataFrame({"CustomerID": ["A"], "age": [35]})
    policy = pd.DataFrame({"CustomerID": ["A"], "premium": [900]})
    claim = pd.DataFrame({"CustomerID": ["A"], "claim": [1000]})
    vehicle = pd.DataFrame({"CustomerID": ["A", "A"], "VehicleAttribute": ["VehicleMake", "VehicleYOM"], "VehicleAttributeDetails": ["Toyota", "2012"]})
    target = pd.DataFrame({"CustomerID": ["A"], "ReportedFraud": ["N"]})
    result = merge_claim_tables([demographics, policy, claim, vehicle, target])
    assert result.loc[0, "VehicleMake"] == "Toyota"
    assert result.loc[0, "VehicleYOM"] == "2012"
    assert result.loc[0, "ReportedFraud"] == "N"
