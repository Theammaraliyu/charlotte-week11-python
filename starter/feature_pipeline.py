
"""
Week 11 Class 5 Independent Capstone
Data Wrangling and Feature Engineering
"""

from pathlib import Path
import json
import lasio

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# ============================================================
# PART A: GENERAL DATA PREPARATION
# ============================================================

# Required columns in the general measurements dataset

REQUIRED_COLUMNS = [
    "sample_id",
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area",
    "lab_site",
    "instrument"
]

# Numerical measurement columns

NUMERIC_COLUMNS = [
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area"
]

# Categorical columns

CATEGORICAL_COLUMNS = [
    "lab_site",
    "instrument"
]


# ------------------------------------------------------------
# TASK 1: LOAD GENERAL DATASETS
# ------------------------------------------------------------

def load_general_inputs(
    input_csv: Path,
    metadata_json: Path
):
    """Load the general measurements CSV and site metadata JSON."""

    # Load CSV using Pandas
    df = pd.read_csv(input_csv)

    # Load JSON metadata
    with open(metadata_json, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return df, metadata


# ------------------------------------------------------------
# TASK 2: VALIDATE GENERAL DATASETS
# ------------------------------------------------------------

def validate_general_inputs(
    df: pd.DataFrame,
    metadata: dict
):
    """Validate required columns, data types and metadata structure."""

    # Check required columns
    missing_columns = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Check numerical columns
    for column in NUMERIC_COLUMNS:

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(
                f"{column} must contain numeric values"
            )

    # Check categorical columns
    for column in CATEGORICAL_COLUMNS:

        if not (
            pd.api.types.is_object_dtype(df[column])
            or pd.api.types.is_string_dtype(df[column])
        ):
            raise TypeError(
                f"{column} must contain string values"
            )

    # Validate JSON metadata structure
    if not isinstance(metadata, dict) or "sites" not in metadata:
        raise ValueError("Invalid site metadata structure")

    if not isinstance(metadata["sites"], list):
        raise TypeError("Metadata 'sites' must be a list")

    for site in metadata["sites"]:

        if not isinstance(site, dict):
            raise TypeError("Each site entry must be a dictionary")

        if not {"lab_site", "region"}.issubset(site):
            raise ValueError(
                "Site metadata requires lab_site and region"
            )

    print("Schema validation successful!")
    print(f"Records: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Metadata sites: {len(metadata['sites'])}")


# ------------------------------------------------------------
# TASK 3: GENERAL DATA PIPELINE
# ------------------------------------------------------------


# ------------------------------------------------------------
# TASK 3: GENERAL DATA QUALITY AUDIT
# ------------------------------------------------------------

def audit_general_quality(df: pd.DataFrame):
    """
    Identify missing values, invalid mean_area values
    and numerical outlier candidates.

    Plausible extreme values are flagged, not deleted.
    """

    # Create a copy to preserve the original dataset
    audited_df = df.copy()

    # Count missing values in each record
    audited_df["missing_value_count"] = (
        audited_df[REQUIRED_COLUMNS].isna().sum(axis=1)
    )

    # Flag records containing missing values
    audited_df["has_missing_values"] = (
        audited_df["missing_value_count"] > 0
    )

    # Identify invalid nonpositive mean_area
    audited_df["invalid_mean_area"] = (
        audited_df["mean_area"].notna()
        & (audited_df["mean_area"] <= 0)
    )

    # Initialise an overall outlier flag
    audited_df["outlier_candidate"] = False

    # Store IQR boundaries for documentation
    iqr_bounds = {}

    # Detect outlier candidates in numerical columns
    for column in NUMERIC_COLUMNS:

        q1 = audited_df[column].quantile(0.25)
        q3 = audited_df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        iqr_bounds[column] = {
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound)
        }

        # Flag values outside the IQR boundaries
        flag_column = f"{column}_outlier"

        audited_df[flag_column] = (
            (audited_df[column] < lower_bound)
            | (audited_df[column] > upper_bound)
        ).fillna(False)

        # Update the overall outlier flag
        audited_df["outlier_candidate"] = (
            audited_df["outlier_candidate"]
            | audited_df[flag_column]
        )

    # Create a record-level quality report
    quality_columns = [
        "sample_id",
        "missing_value_count",
        "has_missing_values",
        "invalid_mean_area",
        "outlier_candidate"
    ]

    quality_report = audited_df[
        quality_columns
        + [f"{column}_outlier" for column in NUMERIC_COLUMNS]
    ].copy()

    # Print quality audit summary
    print("\nGENERAL DATA QUALITY AUDIT")
    print("--------------------------")

    print(
        "Records containing missing values:",
        int(audited_df["has_missing_values"].sum())
    )

    print(
        "Invalid mean_area records:",
        int(audited_df["invalid_mean_area"].sum())
    )

    print(
        "Records with outlier candidates:",
        int(audited_df["outlier_candidate"].sum())
    )

    print(
        "Total missing cells:",
        int(audited_df[REQUIRED_COLUMNS].isna().sum().sum())
    )

    print("\nIQR BOUNDARIES:")
    for column, bounds in iqr_bounds.items():
        print(column, bounds)

    return audited_df, quality_report, iqr_bounds

def merge_site_metadata(df, metadata):
    """Merge site information into the general dataset."""

    site_df = pd.DataFrame(metadata["sites"])

    merged_df = df.merge(
        site_df,
        on="lab_site",
        how="left",
        indicator=True
    )

    merged_df["metadata_match"] = (
        merged_df["_merge"] == "both"
    )

    unmatched = merged_df[
        merged_df["metadata_match"] == False
    ]

    print("\nSITE METADATA MERGE")
    print("-------------------")
    print("Matched records:", int(merged_df["metadata_match"].sum()))
    print("Unmatched records:", len(unmatched))

    merged_df = merged_df.drop(columns=["_merge"])

    return merged_df, unmatched

def engineer_general_features(df):
    """Create additional numerical features."""

    featured_df = df.copy()

    # Avoid division by zero
    valid_radius = featured_df["mean_radius"] > 0
    valid_perimeter = featured_df["mean_perimeter"] > 0

    featured_df["area_per_radius_sq"] = np.nan
    featured_df["texture_perimeter_ratio"] = np.nan

    featured_df.loc[valid_radius, "area_per_radius_sq"] = (
        featured_df.loc[valid_radius, "mean_area"]
        / (featured_df.loc[valid_radius, "mean_radius"] ** 2)
    )

    featured_df.loc[valid_perimeter, "texture_perimeter_ratio"] = (
        featured_df.loc[valid_perimeter, "mean_texture"]
        / featured_df.loc[valid_perimeter, "mean_perimeter"]
    )

    print("\nFEATURE ENGINEERING")
    print("-------------------")
    print("New features created:")
    print("- area_per_radius_sq")
    print("- texture_perimeter_ratio")

    return featured_df

def prepare_general_model_data(df):
    """Exclude invalid nonpositive area records."""

    model_df = df.copy()

    initial_count = len(model_df)

    model_df = model_df[
        model_df["mean_area"].isna()
        | (model_df["mean_area"] > 0)
    ].copy()

    excluded_count = initial_count - len(model_df)

    print("\nMODELLING DATA PREPARATION")
    print("--------------------------")
    print("Original records:", initial_count)
    print("Excluded invalid records:", excluded_count)
    print("Remaining records:", len(model_df))

    return model_df

def split_general_data(df):
    """Split data into training and testing sets."""

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42
    )

    print("\nTRAIN-TEST SPLIT")
    print("----------------")
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))

    return train_df, test_df

def preprocess_general_data(train_df, test_df):
    """Fit preprocessing on training data and transform both datasets."""

    numeric_features = NUMERIC_COLUMNS + [
        "area_per_radius_sq",
        "texture_perimeter_ratio"
    ]

    categorical_features = CATEGORICAL_COLUMNS + ["region"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    train_features = preprocessor.fit_transform(
        train_df
    )

    test_features = preprocessor.transform(
        test_df
    )

    feature_names = preprocessor.get_feature_names_out()

    train_processed = pd.DataFrame(
        train_features,
        columns=feature_names,
        index=train_df.index
    )

    test_processed = pd.DataFrame(
        test_features,
        columns=feature_names,
        index=test_df.index
    )

    print("\nDATA PREPROCESSING")
    print("------------------")
    print("Training shape:", train_processed.shape)
    print("Testing shape:", test_processed.shape)
    print("Missing training values:", int(train_processed.isna().sum().sum()))
    print("Missing testing values:", int(test_processed.isna().sum().sum()))

    return train_processed, test_processed, preprocessor

def run_general(input_csv, metadata_json, out_dir):
    """Run the complete general data preparation pipeline."""

    out_dir.mkdir(parents=True, exist_ok=True)

    df, metadata = load_general_inputs(input_csv, metadata_json)

    validate_general_inputs(df, metadata)

    audited_df, quality_report, iqr_bounds = audit_general_quality(df)

    merged_df, unmatched = merge_site_metadata(df, metadata)

    featured_df = engineer_general_features(merged_df)

    model_df = prepare_general_model_data(featured_df)

    train_df, test_df = split_general_data(model_df)

    train_processed, test_processed, preprocessor = (
        preprocess_general_data(train_df, test_df)
    )


    # Automated data quality checks
    assert list(train_processed.columns) == list(test_processed.columns), (
        "Training and testing feature columns do not match"
    )

    assert not train_processed.isna().any().any(), (
        "Training data contains missing values after preprocessing"
    )

    assert not test_processed.isna().any().any(), (
        "Testing data contains missing values after preprocessing"
    )

    assert not (model_df["mean_area"].dropna() <= 0).any(), (
        "Nonpositive mean_area values found in modelling data"
    )

    print("General pipeline automated checks: PASSED")


    train_processed.to_csv(
        out_dir / "general_train_features.csv",
        index=False
    )

    test_processed.to_csv(
        out_dir / "general_test_features.csv",
        index=False
    )

    quality_report.to_csv(
        out_dir / "general_quality_report.csv",
        index=False
    )

    schema = {
        "source": "general_measurements_PUBLIC_DERIVED.csv",
        "metadata_source": "site_metadata_SYNTHETIC.json",

        "source_notes": {
            "general_dataset": (
                "Public-derived dataset based on the Wisconsin Diagnostic "
                "Breast Cancer dataset. Only four numeric measurement "
                "columns are used; diagnosis labels are excluded."
            ),
            "site_metadata": (
                "Synthetic metadata created for this training exercise."
            )
        },
        "split_configuration": {
            "test_size": 0.2,
            "random_state": 42,
            "method": "Reproducible 80/20 train-test split"
        },
        "preprocessing": {
            "numerical": {
                "imputation": "Median",
                "scaling": "StandardScaler"
            },
            "categorical": {
                "imputation": "Most frequent",
                "encoding": "OneHotEncoder",
                "unknown_categories": "Ignored"
            },
            "fitting_rule": (
                "Preprocessing is fitted on training data only "
                "and then applied to testing data."
            )
        },

        "records_original": len(df),
        "records_excluded": len(df) - len(model_df),
        "training_records": len(train_df),
        "testing_records": len(test_df),
        "feature_count": len(train_processed.columns),
        "features": train_processed.columns.tolist(),
        "metadata_merge_key": "lab_site",
        "unmatched_metadata_records": len(unmatched),
        "cleaning_decisions": [
            "Nonpositive mean_area records excluded from modelling",
            "Missing values retained for imputation",
            "Outlier candidates flagged but not automatically deleted",
            "Site metadata merged using lab_site",
            "Preprocessing fitted on training data only"
        ],
        "engineered_features": [
            "area_per_radius_sq",
            "texture_perimeter_ratio"
        ],
        "iqr_bounds": iqr_bounds
    }

    with open(
        out_dir / "general_feature_schema.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(schema, file, indent=4)

    print("\nGENERAL PIPELINE COMPLETED")
    print("-------------------------")
    print("Output directory:", out_dir)
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print("Processed features:", len(train_processed.columns))
    print("Four output files generated successfully.")


# ============================================================
# PART B: INDUSTRIAL DATA APPLICATION
# ============================================================

def run_industrial(las_path, scada_csv, out_dir):
    """Prepare and quality-check synthetic industrial sensor data."""

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load SCADA and LAS data
    scada = pd.read_csv(scada_csv)
    las = lasio.read(str(las_path))
    log_df = las.df().reset_index()

    # 2. Validate required SCADA columns
    required_scada = [
        "timestamp",
        "well_id",
        "depth_m",
        "pressure_psi",
        "temperature_f",
        "flow_bpd",
    ]

    missing_columns = [
        col for col in required_scada if col not in scada.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing SCADA columns: {missing_columns}")

    # 3. Validate LAS curves and units
    las_units = {
        curve.mnemonic: curve.unit
        for curve in las.curves
    }

    required_las = ["DEPT", "TEMP"]

    for curve in required_las:
        if curve not in log_df.columns:
            raise ValueError(f"Required LAS curve missing: {curve}")

    if las_units.get("DEPT", "").upper() != "M":
        raise ValueError("LAS depth must be measured in metres.")

    if las_units.get("TEMP", "").upper() != "DEGC":
        raise ValueError("LAS temperature must be in degrees Celsius.")

    # 4. Record source-quality information
    scada_missing = scada.isna().sum()

    quality_report = pd.DataFrame({
        "source": ["SCADA"] * len(scada_missing),
        "column": scada_missing.index,
        "missing_values": scada_missing.values,
    })

    # 5. Match SCADA depth to LAS depth
    log_subset = log_df[["DEPT", "TEMP"]].copy()

    merged = scada.merge(
        log_subset,
        left_on="depth_m",
        right_on="DEPT",
        how="left",
        indicator=True,
        validate="many_to_one",
    )

    merged["depth_match"] = merged["_merge"] == "both"

    # 6. Separate matched and unmatched records
    unmatched = merged[~merged["depth_match"]].copy()
    matched = merged[merged["depth_match"]].copy()

    # 7. Convert engineering units
    matched["pressure_kpa"] = (
        matched["pressure_psi"] * 6.894757293168361
    )

    matched["temperature_c"] = (
        matched["temperature_f"] - 32
    ) * 5 / 9

    # 8. Calculate temperature difference
    matched["temperature_difference_c"] = (
        matched["temperature_c"] - matched["TEMP"]
    )

    # 9. Sort records before time-series calculations
    matched["timestamp"] = pd.to_datetime(matched["timestamp"])

    matched = matched.sort_values(
        ["well_id", "timestamp"]
    ).copy()

    # 10. Calculate rolling pressure variance
    matched["rolling_pressure_variance_kpa2"] = (
        matched.groupby("well_id")["pressure_kpa"]
        .transform(
            lambda series: series.rolling(
                window=3,
                min_periods=2
            ).var()
        )
    )

    # 11. Calculate cumulative sampled flow
    matched["cumulative_sampled_flow_bpd"] = (
        matched.groupby("well_id")["flow_bpd"].cumsum()
    )

    # 12. Export industrial features
    industrial_features = matched.drop(
        columns=["_merge"]
    )

    industrial_features.to_csv(
        out_dir / "industrial_features.csv",
        index=False,
    )

        # 13. Build a complete industrial quality report
    quality_issues = []

    # Record missing values in SCADA
    for column in scada.columns:
        missing_rows = scada[scada[column].isna()]

        for index, row in missing_rows.iterrows():
            quality_issues.append({
                "issue_type": "missing_value",
                "timestamp": row["timestamp"],
                "well_id": row["well_id"],
                "depth_m": row["depth_m"],
                "column": column,
                "missing_values": 1,
                "quality_issue": f"Missing value in {column}",
            })

    # Record SCADA depths without an exact LAS match
    for _, row in unmatched.iterrows():
        quality_issues.append({
            "issue_type": "unmatched_depth",
            "timestamp": row["timestamp"],
            "well_id": row["well_id"],
            "depth_m": row["depth_m"],
            "column": "depth_m",
            "missing_values": 0,
            "quality_issue": "No exact LAS depth match",
        })

    quality_report = pd.DataFrame(
        quality_issues,
        columns=[
            "issue_type",
            "timestamp",
            "well_id",
            "depth_m",
            "column",
            "missing_values",
            "quality_issue",
        ],
    )

    quality_report.to_csv(
        out_dir / "industrial_quality_report.csv",
        index=False,
    )

    # 14. Automated checks
    assert len(matched) + len(unmatched) == len(scada)

    assert matched["depth_match"].all()

    assert not unmatched["depth_match"].any()

    assert (
        industrial_features["temperature_difference_c"].notna().all()
    )

    print("\nINDUSTRIAL PIPELINE COMPLETED")
    print("Original SCADA records:", len(scada))
    print("Matched records:", len(matched))
    print("Unmatched records:", len(unmatched))
    print("Industrial feature columns:", len(industrial_features.columns))
    print("Missing SCADA pressure values:", scada["pressure_psi"].isna().sum())
    print("Automated checks: PASSED")


# ============================================================
# MAIN EXECUTION
# ============================================================


if __name__ == "__main__":

    print("WEEK 11 CLASS 5 CAPSTONE")
    print("Starting both data pipelines...\n")

    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir.parent / "data"
    out_dir = base_dir.parent / "outputs"

    run_general(
        data_dir / "general_measurements_PUBLIC_DERIVED.csv",
        data_dir / "site_metadata_SYNTHETIC.json",
        out_dir
    )

    run_industrial(
        data_dir / "well_log_SYNTHETIC.las",
        data_dir / "scada_SYNTHETIC.csv",
        out_dir
    )

    print("\nALL CAPSTONE PIPELINES COMPLETED SUCCESSFULLY")