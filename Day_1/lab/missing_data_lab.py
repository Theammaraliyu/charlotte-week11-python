
"""Week 11 Class 1 — Missing Data & Imputation Lab."""

from pathlib import Path
import pandas as pd

DATA = Path(__file__).with_name("gapminder_instructional_missing.csv")
OUTPUT = Path(__file__).with_name("outputs")

REQUIRED = {
    "country", "continent", "year",
    "lifeExp", "pop", "gdpPercap"
}


def load_and_validate(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    missing_columns = REQUIRED - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df.duplicated(["country", "year"]).any():
        raise ValueError("Duplicate country/year combinations found.")

    if df["pop"].isna().any() or (df["pop"] <= 0).any():
        raise ValueError("Population must be present and positive.")

    return df


def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isna().sum().values,
        "missing_pct": (df.isna().mean() * 100).round(2).values
    })

    return report


def impute_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    # Preserve evidence of original missing numeric values.
    cleaned["lifeExp_was_missing"] = cleaned["lifeExp"].isna()
    cleaned["gdpPercap_was_missing"] = cleaned["gdpPercap"].isna()

    # Fill continent using observed records for the same country.
    country_continents = (
        cleaned.dropna(subset=["continent"])
        .groupby("country")["continent"]
        .agg(lambda x: x.mode().iloc[0])
    )

    missing_continent = cleaned["continent"].isna()
    cleaned.loc[missing_continent, "continent"] = (
        cleaned.loc[missing_continent, "country"].map(country_continents)
    )

    # Impute numeric values using continent medians.
    for column in ["lifeExp", "gdpPercap"]:
        global_median = cleaned[column].median()

        continent_medians = cleaned.groupby("continent")[column].median()

        missing = cleaned[column].isna()

        cleaned.loc[missing, column] = (
            cleaned.loc[missing, "continent"].map(continent_medians)
        )

        cleaned[column] = cleaned[column].fillna(global_median)

    return cleaned


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)

    source = load_and_validate(DATA)
    report = missingness_report(source)
    cleaned = impute_data(source)

    # Validate the completed dataset.
    assert len(cleaned) == len(source) == 96
    assert cleaned[["continent", "lifeExp", "gdpPercap"]].notna().all().all()
    assert cleaned.columns.tolist() == (
        source.columns.tolist()
        + ["lifeExp_was_missing", "gdpPercap_was_missing"]
    )

    # Confirm originally observed numeric values remain unchanged.
    for column in ["lifeExp", "gdpPercap"]:
        originally_present = source[column].notna()
        assert (
            cleaned.loc[originally_present, column].equals(
                source.loc[originally_present, column]
            )
        )

    report.to_csv(OUTPUT / "missingness_report.csv", index=False)
    cleaned.to_csv(OUTPUT / "imputed_gapminder.csv", index=False)

    print("Original records:", len(source))
    print("Completed records:", len(cleaned))
    print("\nOriginal missingness:")
    print(report.to_string(index=False))
    print("\nAll validation checks passed.")
    print("Outputs saved in:", OUTPUT)


if __name__ == "__main__":
    main()
