import pandas as pd
import pytest

from auto_fraud.data import _read_csv, merge_claim_tables, normalise_target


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


def test_read_csv_converts_numeric_missing_markers(tmp_path):
    source = tmp_path / "claims.csv"
    source.write_text("CustomerID,ClaimAmount,IncidentType\nA,-1,Collision\nB,-5,???\n", encoding="utf-8")
    result = _read_csv(source)
    assert result["ClaimAmount"].isna().tolist() == [True, True]
    assert result["IncidentType"].isna().tolist() == [False, True]
