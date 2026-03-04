# Health Insurance Cost Analysis — USA

An end-to-end R pipeline for analysing and predicting U.S. health insurance charges. The script covers data cleaning, exploratory data analysis, statistical testing (ANOVA), linear regression, and two classification models — KNN and Random Forest — predicting whether a policyholder's cost falls in a **High** or **Low** category.

---

## Table of Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Pipeline Steps](#pipeline-steps)
- [Variables & Features](#variables--features)
- [Models](#models)
- [Output](#output)
- [Configuration](#configuration)

---

## Overview

This script processes a health insurance dataset and runs a full machine learning workflow:

1. Loads data from CSV or Excel
2. Cleans and encodes categorical variables
3. Derives a binary cost category from the median charge
4. Visualises relationships via correlation, scatter plots, boxplots, and trend lines
5. Tests smoking status as a cost driver with ANOVA
6. Fits an OLS linear regression to quantify predictor effects on charges
7. Trains and evaluates KNN and Random Forest classifiers on the cost category

---

## Requirements

| Package | Purpose |
|---|---|
| `tidyverse` | Data manipulation |
| `caret` | Train/test splitting and confusion matrix |
| `randomForest` | Random Forest classifier |
| `class` | K-Nearest Neighbours classifier |
| `corrplot` | Correlation matrix visualisation |
| `readxl` | Optional Excel file loading |

**R version 4.0 or higher** is recommended.

---

## Installation

The install line is commented out at the top of the script. Run it once in your R console before sourcing:

```r
install.packages(c("tidyverse", "caret", "randomForest", "class", "corrplot", "readxl"))
```

---

## Usage

1. Place `insurance.csv` (or `insurance.xlsx`) in your R working directory.
2. Set your working directory and source the script:

```r
setwd("/path/to/your/data")
source("health_insurance_cost.R")
```

> **CSV input (default):** The script reads `insurance.csv` by default. To use an Excel file instead, comment out the `read.csv` line and uncomment the `read_excel` line in Step 2.

All plots render to the active R graphics device. Model summaries and evaluation metrics print to the console.

---

## Pipeline Steps

| Step | Name | Description |
|---|---|---|
| 1 | Load Libraries | Loads all 6 required packages |
| 2 | Load Data | Reads `insurance.csv` (or `.xlsx`); prints `str()` and `summary()` |
| 3 | Check Missing Values | Runs `colSums(is.na())` to audit data quality |
| 4 | Data Cleaning | Converts `sex`, `smoker`, and `region` to factors; removes rows with `NA` via `na.omit()` |
| 5 | Create Cost Category | Derives `cost_category` (High / Low) by splitting `charges` at the dataset median |
| 6 | Correlation Matrix | Pearson correlation across `age`, `bmi`, `children`, `charges`; rendered as a circle corrplot |
| 7 | Scatter Plots | Age vs Charges and BMI vs Charges |
| 8 | Time Trend Analysis | Line plot of charges across age with visual trend |
| 9 | Boxplots | Charges grouped by smoking status and by sex |
| 10 | ANOVA | One-way ANOVA testing whether mean charges differ significantly by smoking status |
| 11 | Linear Regression | OLS regression of `charges` on all 6 predictors; outputs coefficients and R² |
| 12 | Train/Test Split | Stratified 70/30 split on `cost_category`; `set.seed(123)` |
| 13 | KNN Prep | Selects `age`, `bmi`, `children`; applies z-score scaling |
| 14 | KNN Model | KNN classifier with `k = 5` predicting High/Low cost |
| 15 | KNN Evaluation | Confusion matrix with accuracy, sensitivity, and specificity |
| 16 | Random Forest | 500-tree Random Forest on all 6 predictors including categorical variables |
| 17 | RF Evaluation | Confusion matrix with accuracy, sensitivity, and specificity |
| 18 | Variable Importance | `varImpPlot()` showing MeanDecreaseGini per feature |

---

## Variables & Features

| Variable | Type | Role |
|---|---|---|
| `age` | numeric | Predictor |
| `bmi` | numeric | Predictor |
| `children` | numeric | Predictor |
| `sex` | factor | Predictor |
| `smoker` | factor | Predictor (strongest driver) |
| `region` | factor | Predictor |
| `charges` | numeric | Regression target |
| `cost_category` | factor | Classification target (High / Low) |

### Notes

- `cost_category` is derived at runtime: charges above `median(charges)` → **High**, at or below → **Low**.
- KNN uses only the 3 numeric predictors (`age`, `bmi`, `children`) after z-score scaling.
- Random Forest uses all 6 predictors including the factor variables.

---

## Models

### Linear Regression

Predicts continuous `charges` from all 6 predictors. Outputs coefficients, standard errors, p-values, and adjusted R².

```r
lm(charges ~ age + bmi + children + smoker + sex + region,
   data = insurance)
```

### K-Nearest Neighbours

Classifies `cost_category` using 3 z-score-scaled numeric features.

```r
knn(train_x, test_x, train_y, k = 5)
```

### Random Forest

Classifies `cost_category` using all 6 predictors. Produces a variable importance plot via `varImpPlot()`.

```r
randomForest(cost_category ~ age + bmi + children + smoker + sex + region,
             data = train, ntree = 500)
```

---

## Output

| Output | Format | Description |
|---|---|---|
| `str()` / `summary()` | Console | Structure and descriptive statistics |
| Missing value check | Console | `colSums(is.na())` before and after cleaning |
| Correlation plot | Plot | Circle corrplot of 4 numeric variables |
| Age vs Charges | Plot | Scatter plot |
| BMI vs Charges | Plot | Scatter plot |
| Cost trend by age | Plot | Line plot of charges across age |
| Boxplot — Smoker | Plot | Charges distribution by smoking status |
| Boxplot — Sex | Plot | Charges distribution by gender |
| ANOVA summary | Console | F-statistic and p-value for smoking effect |
| Linear model summary | Console | Coefficients, R², p-values |
| KNN confusion matrix | Console | Accuracy, sensitivity, specificity |
| RF confusion matrix | Console | Accuracy, sensitivity, specificity |
| Variable importance | Plot | MeanDecreaseGini per feature |

---

## Configuration

| Parameter | Default | Location | Effect |
|---|---|---|---|
| Input file format | CSV | Step 2 | Swap `read.csv` / `read_excel` for Excel input |
| Train/test ratio | `0.7` | Step 12 | Proportion of data used for training |
| Random seed | `123` | Step 12 | Ensures reproducibility of the split |
| KNN neighbours | `5` | Step 14 | Number of neighbours in KNN |
| RF trees | `500` | Step 16 | Number of trees in the Random Forest |
| Cost threshold | `median(charges)` | Step 5 | Boundary for High/Low classification |
