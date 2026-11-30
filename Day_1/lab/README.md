
# Week 11 Class 1 – Missing Data & Imputation

## Project Overview
This practical exercise focuses on detecting, analysing and treating missing data using Python and Pandas.

## Dataset
The exercise uses a public-derived Gapminder dataset containing 96 records with 17 deliberately introduced missing values.

## Missing Data Summary
- Continent: 3 missing values (3.12%)
- Life expectancy: 8 missing values (8.33%)
- GDP per capita: 6 missing values (6.25%)

## Imputation Decisions
- Missing continent labels were filled using observed records for the same country.
- Missing life expectancy values were filled using continent-level medians.
- Missing GDP per capita values were filled using continent-level medians.
- Global medians were used as fallback where necessary.
- Boolean flags preserve the original missingness of numeric variables.

## Validation
- Retained all 96 records.
- Checked duplicate country/year combinations.
- Checked positive population values.
- Confirmed no unresolved missing values in the target columns.
- Confirmed originally observed numeric values were unchanged.

## Limitation
Median imputation may reduce natural variation and hide uncertainty. The artificially introduced missing values do not represent the original data collection process.

## Outputs
- outputs/missingness_report.csv
- outputs/imputed_gapminder.csv

## Reflection: Preventing Imputation Leakage

When building a predictive model, I would split the dataset into training and testing sets before performing imputation. I would calculate the median values using only the training data and apply those same values to the validation and test datasets. This prevents information from the test data from influencing the training process and gives a more reliable evaluation of model performance.

## Additional Reflection

### 1. Missing Values
The source dataset contained 3 missing values in continent (3.12%), 8 in lifeExp (8.33%), and 6 in gdpPercap (6.25%), giving 17 missing values in total.

### 2. Country-Based Lookup
Using the country to fill missing continent values was reasonable because a country belongs to a specific continent. However, life expectancy changes over time, so using another observation from the same country could give an inaccurate value for a different year.

### 3. Limitations of Median Imputation
- It can reduce natural variation in the data because different missing values may receive the same median value.
- It may hide important differences between countries within the same continent.
