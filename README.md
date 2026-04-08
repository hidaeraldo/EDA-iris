# Iris dataset — Exploratory Data Analysis (EDA)

This repo is a small, hands-on EDA walkthrough using the classic Iris dataset. It focuses on practical checks (shape, types, missing values, duplicates) and a few common analysis views (distributions, skewness, group comparisons, outliers, correlation).

## Dataset overview

The Iris dataset (R. A. Fisher, 1936) includes measurements for 150 flowers across three species:

- **Setosa**
- **Versicolor**
- **Virginica**

### Columns

- `sepal.length`: sepal length (cm)
- `sepal.width`: sepal width (cm)
- `petal.length`: petal length (cm)
- `petal.width`: petal width (cm)
- `variety`: species label (categorical)

## Project layout

```
EDA-iris/
├── exercise1.py                   # Basic EDA + data quality checks
├── exercise2.py                   # Plots + univariate/bivariate/multivariate analysis
├── iris.csv                       # Dataset (not modified)
├── iris_univariate_histograms.png # Feature distribution histograms
├── iris_skewness_analysis.png     # Histograms + mean/median/mode indicators
├── iris_bivariate_boxplots.png    # Feature-by-species boxplots
├── iris_outlier_analysis.png      # Outlier visualizations (IQR-based)
├── iris_correlation_matrix.png    # Correlation heatmap
└── README.md                      # This file
```

## What the scripts produce

### `exercise1.py`

Prints a quick, “sanity check” snapshot of the dataset:

1. **Shape**: `(150, 5)`
2. **Columns + dtypes**
3. **Summary stats**: mean/std/min/max/quartiles
4. **Info**: non-null counts + memory usage
5. **Head preview**
6. **Missing values**: per column and total
7. **Duplicates**: examples and counts
8. **Class balance**: counts and percentages by species

### `exercise2.py`

Generates the plots in this repo and prints a short statistical summary alongside them:

- **Univariate**: feature distributions + skewness context
- **Bivariate**: how each feature changes across species (boxplots + points)
- **Outliers**: IQR and Z-score checks (with a plot highlighting IQR outliers)
- **Correlation**: a heatmap and an interpreted summary of relationships

## Highlights from the analysis

- **Data quality**: no missing values and only a small number of outliers
- **Class balance**: 50 samples per species
- **Separation**: petal measurements separate species more clearly than sepal measurements
- **Correlation**: petal length and petal width are strongly correlated (useful to know for feature selection)

## If you want to extend it

- Try a simple classifier (e.g., logistic regression, k-NN, SVM) and compare decision boundaries
- Experiment with feature selection or PCA (especially due to high petal-feature correlation)
- Add cross-validation and a confusion matrix to connect EDA → modeling
