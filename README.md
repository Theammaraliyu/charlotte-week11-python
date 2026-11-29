# Week 11 Class 5 Capstone — Data Wrangling and Feature Engineering

## 1. Project Overview

This project implements a Python-based data preparation and feature engineering pipeline for general measurement data and industrial well-monitoring data.

The capstone has two compulsory parts:

- **Part A — General Data Preparation:** Data validation, quality auditing, metadata merging, feature engineering, reproducible splitting and preprocessing.
- **Part B — Industrial Data Application:** LAS and SCADA ingestion, depth matching, engineering-unit conversions and industrial feature generation.

The objective is to transform raw datasets into structured, quality-checked and machine-learning-ready features while documenting data-quality issues and processing decisions.

## 2. Environment and Requirements

### Development Environment

- Python 3.11.9
- Windows
- Virtual environment (`.venv`)
- Visual Studio Code
- Git Bash

### Required Libraries

- pandas
- NumPy
- scikit-learn
- lasio
- pytest

### Installation

From the `starter` directory, install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

### Run the Complete Pipeline

The following command executes both Part A and Part B and generates the required output files:

```bash
python feature_pipeline.py
```

### Run Automated Tests

```bash
python -m pytest -v
```

## 3. Data Provenance

### General Measurement Dataset

The general measurement CSV is derived from the scikit-learn `load_breast_cancer` dataset, originally associated with the Wisconsin Diagnostic Breast Cancer dataset from UCI.

The instructional dataset contains the first 180 source records and four numerical measurement columns:

- Mean radius
- Mean texture
- Mean perimeter
- Mean area

Diagnosis and outcome labels are excluded. Synthetic identifiers, laboratory sites and instrument categories were added. Some missing and implausible values were also introduced for data-quality exercises.

The site metadata JSON is entirely synthetic.

**