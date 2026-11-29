
from pathlib import Path
import json
import pandas as pd
import pytest

from feature_pipeline import run_general, run_industrial


def test_validation_rejects_missing_column():
    from feature_pipeline import validate_general_inputs

    df = pd.DataFrame({
        "sample_id": ["S001"],
        "mean_radius": [14.0],
        "mean_texture": [20.0],
        "mean_perimeter": [90.0],
        "mean_area": [600.0],
        "lab_site": ["NORTH"],
    })

    metadata = {"sites": [{"lab_site": "NORTH", "region": "Region_1"}]}

    with pytest.raises(ValueError, match="Missing required columns"):
        validate_general_inputs(df, metadata)


def test_validation_rejects_non_numeric_column():
    from feature_pipeline import validate_general_inputs

    df = pd.DataFrame({
        "sample_id": ["S001"],
        "mean_radius": ["fourteen"],
        "mean_texture": [20.0],
        "mean_perimeter": [90.0],
        "mean_area": [600.0],
        "lab_site": ["NORTH"],
        "instrument": ["INST_A"],
    })

    metadata = {"sites": [{"lab_site": "NORTH", "region": "Region_1"}]}

    with pytest.raises(TypeError, match="must contain numeric values"):
        validate_general_inputs(df, metadata)


def test_validation_rejects_invalid_metadata():
    from feature_pipeline import validate_general_inputs

    df = pd.DataFrame({
        "sample_id": ["S001"],
        "mean_radius": [14.0],
        "mean_texture": [20.0],
        "mean_perimeter": [90.0],
        "mean_area": [600.0],
        "lab_site": ["NORTH"],
        "instrument": ["INST_A"],
    })

    metadata = {"sites": "invalid"}

    with pytest.raises(TypeError, match="must be a list"):
        validate_general_inputs(df, metadata)


def test_general_outputs_exist(tmp_path):
    root = Path(__file__).resolve().parent.parent

    run_general(
        root / "data/general_measurements_PUBLIC_DERIVED.csv",
        root / "data/site_metadata_SYNTHETIC.json",
        tmp_path,
    )

    expected_files = [
        "general_train_features.csv",
        "general_test_features.csv",
        "general_quality_report.csv",
        "general_feature_schema.json",
    ]

    for filename in expected_files:
        assert (tmp_path / filename).exists()

    train_df = pd.read_csv(tmp_path / "general_train_features.csv")
    test_df = pd.read_csv(tmp_path / "general_test_features.csv")

    assert list(train_df.columns) == list(test_df.columns)
    assert not train_df.isna().any().any()
    assert not test_df.isna().any().any()

    assert len(train_df) == 143
    assert len(test_df) == 36

    with open(tmp_path / "general_feature_schema.json", "r") as file:
        schema = json.load(file)

    assert schema["training_records"] == 143
    assert schema["testing_records"] == 36
    assert schema["records_excluded"] == 1


def test_industrial_outputs_exist(tmp_path):
    root = Path(__file__).resolve().parent.parent

    run_industrial(
        root / "data/well_log_SYNTHETIC.las",
        root / "data/scada_SYNTHETIC.csv",
        tmp_path,
    )

    assert (tmp_path / "industrial_features.csv").exists()
    assert (tmp_path / "industrial_quality_report.csv").exists()

    features = pd.read_csv(tmp_path / "industrial_features.csv")
    quality = pd.read_csv(tmp_path / "industrial_quality_report.csv")

    assert len(features) == 17
    assert features["depth_match"].sum() == 17
    assert not features["temperature_difference_c"].isna().any()

    assert "missing_value" in quality["issue_type"].values
    assert "unmatched_depth" in quality["issue_type"].values
