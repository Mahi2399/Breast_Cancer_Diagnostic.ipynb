<p align="center">
  <img src="images/banner.svg" alt="banner" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-0b1030?style=for-the-badge&logo=python&logoColor=00f0ff" />
  <img src="https://img.shields.io/badge/scikit--learn-0b1030?style=for-the-badge&logo=scikitlearn&logoColor=7b61ff" />
  <img src="https://img.shields.io/badge/XGBoost-0b1030?style=for-the-badge&logo=databricks&logoColor=ff2bd6" />
</p>

# Breast Cancer Diagnosis: Machine Learning Classification (corrected version)

The original notebook and its README are on the [main page](../README.md) of this repository. This folder holds the corrected notebook, [Breast_Cancer_Diagnostic_corrected.ipynb](Breast_Cancer_Diagnostic_corrected.ipynb), and its results.

This project predicts whether a breast tumour is **malignant or benign** from 30 cell-nucleus measurements in the Wisconsin Diagnostic Breast Cancer dataset. It compares seven classification algorithms and tests whether tuning improves them.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mahi2399/Breast_Cancer_Diagnostic.ipynb/blob/main/corrected-version/Breast_Cancer_Diagnostic_corrected.ipynb)

## Dataset

- **569 samples** (212 malignant, 357 benign) with 30 numeric features: ten nucleus measurements, each given as a mean, standard error and worst value
- Target: `diagnosis`, either M (malignant) or B (benign)
- No missing values after dropping the empty `Unnamed: 32` column and the `id` column

Source: [Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). The notebook reads `data.csv` if it is present, and otherwise loads the same data from scikit-learn.

## Method

1. **No data leakage:** scaling happens inside each training fold with a scikit-learn `Pipeline`
2. **Repeated cross-validation:** 5 folds repeated 5 times, giving 25 test scores per model
3. **Nested tuning:** all seven models are tuned, and `GridSearchCV` runs only on the training part of each fold
4. **Fair comparison:** models are compared fold by fold on the same test folds, with a corrected 95% confidence interval
5. **Threshold selection:** the cut-off is chosen to catch at least 98% of the cancers in the training data, then checked on the test fold

## Results (mean of 25 test folds)

| Model | Accuracy | Precision | Recall | Specificity | ROC-AUC |
|-------|---------:|----------:|-------:|------------:|--------:|
| Logistic Regression | 97.7% | 98.1% | 95.7% | 98.9% | 0.995 |
| SVM (RBF kernel) | 97.4% | 97.5% | 95.5% | 98.5% | 0.995 |
| XGBoost | 96.9% | 96.6% | 95.2% | 97.9% | 0.993 |
| K-Nearest Neighbours | 96.5% | 98.3% | 92.2% | 99.0% | 0.989 |
| Random Forest | 95.9% | 95.8% | 93.2% | 97.5% | 0.990 |
| Naive Bayes | 93.8% | 94.3% | 88.7% | 96.8% | 0.988 |
| Decision Tree | 92.5% | 89.3% | 90.9% | 93.4% | 0.922 |

Recall is the share of malignant cases caught. Specificity is the share of benign cases correctly identified.

**No clear winner between the top two.** On the same 25 test folds, logistic regression was ahead of SVM by 0.35 percentage points, with a 95% interval from -0.70 to 1.41. The interval includes zero, so these data do not show which is better. That is not proof that they are equal.

**We found no measurable gain from tuning.** Across all seven models, the change in mean accuracy ran from -0.2 to +0.7 percentage points, and every 95% interval includes zero. The intervals still allow a gain of about 0.6 points for SVM and up to 3.5 points for the decision tree, so a benefit is not ruled out.

**Lowering the threshold catches more cancers, at a cost** (logistic regression):

| | Default threshold | Lower threshold |
|---|---:|---:|
| Missed cancers (of 212) | 9.0 | 4.6 |
| False alarms (of 357) | 4.0 | 28.2 |
| Specificity | 98.9% | 92.1% |
| Accuracy | 97.7% | 94.2% |

The lower threshold narrowly missed its own target. It was set to catch 98% of cancers, but averaged 97.8% on the test folds, and only 10 of 25 folds reached 98%.

## Limits

The data come from one source and there is no external validation. These results describe a benchmark dataset and do not show that a model is ready for clinical use.

## Tools

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Google Colab

---
**Author:** Md. Ridwanul Kabir Mahi, BBA (MIS), BRAC University
