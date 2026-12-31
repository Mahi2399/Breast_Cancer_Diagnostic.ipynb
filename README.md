<p align="center">
  <img src="images/banner.svg" alt="banner" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-0b1030?style=for-the-badge&logo=python&logoColor=00f0ff" />
  <img src="https://img.shields.io/badge/scikit--learn-0b1030?style=for-the-badge&logo=scikitlearn&logoColor=7b61ff" />
  <img src="https://img.shields.io/badge/XGBoost-0b1030?style=for-the-badge&logo=databricks&logoColor=ff2bd6" />
</p>

# Breast Cancer Diagnosis: from raw data to explainable AI

This project predicts whether a breast tumour is **malignant or benign** from 30 cell-nucleus measurements in the Wisconsin Diagnostic Breast Cancer dataset. It compares seven models, tests whether tuning and SMOTE improve them, and explains what the models rely on with SHAP.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mahi2399/Breast_Cancer_Diagnostic.ipynb/blob/main/Breast_Cancer_Diagnostic.ipynb)

## Dataset

- **569 samples** (212 malignant, 357 benign) with 30 numeric measurements: radius, texture, perimeter, area, smoothness, concavity and others, each given as a mean, standard error and worst value
- Target: `diagnosis`, either M (malignant) or B (benign)
- No missing values, after dropping the empty `Unnamed: 32` column and the `id` column

Source: [Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). The notebook reads `data.csv` if it is present, and otherwise loads the same data from scikit-learn, so no upload is needed.

## Steps in the notebook

1. **Set up** the tools
2. **Load and check** the data
3. **Explore:** class balance and correlations
4. **Encode** the diagnosis (malignant = 1, benign = 0)
5. **Split, then scale:** 25 train/test splits, with scaling learned from the training part only
6. **Compare seven models:** accuracy, precision, recall, specificity, F1, AUC, confusion matrices and ROC curves
7. **Check the top two** models fold by fold
8. **Tune** all seven models with nested cross-validation
9. **SMOTE:** balance the classes in the training part only
10. **Tuning and SMOTE together** for the SVM
11. **Lower the threshold** to miss fewer cancers
12. **Explain** logistic regression and SVM with SHAP
13. **Conclusions**

## Results (mean of 25 test folds)

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|-------|---------:|----------:|-------:|------------:|---:|--------:|
| Logistic Regression | 97.7% | 98.1% | 95.7% | 98.9% | 0.969 | 0.995 |
| SVM (RBF kernel) | 97.4% | 97.5% | 95.5% | 98.5% | 0.964 | 0.995 |
| XGBoost | 96.9% | 96.6% | 95.2% | 97.9% | 0.958 | 0.993 |
| K-Nearest Neighbours | 96.5% | 98.3% | 92.2% | 99.0% | 0.951 | 0.989 |
| Random Forest | 95.9% | 95.8% | 93.2% | 97.5% | 0.944 | 0.990 |
| Naive Bayes | 93.4% | 92.6% | 89.6% | 95.6% | 0.909 | 0.988 |
| Decision Tree | 92.5% | 89.3% | 90.9% | 93.4% | 0.900 | 0.922 |

Recall is the share of cancers caught. Specificity is the share of benign samples correctly cleared.

- **No clear winner.** Logistic regression was ahead of SVM by 0.35 percentage points, with a 95% interval from -0.70 to 1.41. The interval includes zero, so these data do not show which is better.
- **Tuning gave no measurable improvement.** For all seven models, every 95% interval for the change includes zero.
- **SMOTE gave no clear improvement** for logistic regression or SVM. SVM recall rose by 1.08 points (-0.83 to 2.99), with more false alarms.
- **A lower threshold catches more cancers, at a price.** For logistic regression, missed cancers fell from 9.0 to 4.6 of 212, but false alarms rose from 4.0 to 28.2 of 357.
- **Both models lean most on size.** Radius, perimeter and area carry 47.5% of the SHAP total for logistic regression and 42.6% for SVM.

## Limits

The data come from one source, with no outside test set. SHAP shows what a model uses, not what causes cancer. These results do not show that a model is ready for clinical use.

## Other versions

- [original-version](original-version): the original notebook with one 80/20 split, unchanged
- [corrected-version](corrected-version): the corrected evaluation, without SMOTE and SHAP. Its naive Bayes scores differ slightly (93.8% accuracy), because it used unscaled data for that model

## Tools

Python · pandas · NumPy · scikit-learn · imbalanced-learn · XGBoost · SHAP · Matplotlib · Seaborn · Google Colab

---
**Author:** Md. Ridwanul Kabir Mahi, BBA (MIS), BRAC University
