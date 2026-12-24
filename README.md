<p align="center">
  <img src="images/banner.svg" alt="banner" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-0b1030?style=for-the-badge&logo=python&logoColor=00f0ff" />
  <img src="https://img.shields.io/badge/scikit--learn-0b1030?style=for-the-badge&logo=scikitlearn&logoColor=7b61ff" />
  <img src="https://img.shields.io/badge/XGBoost-0b1030?style=for-the-badge&logo=databricks&logoColor=ff2bd6" />
</p>

# Breast Cancer Diagnosis: Machine Learning Classification

This project predicts whether a breast tumour is **malignant or benign** from 30 cell-nucleus measurements in the Wisconsin Diagnostic Breast Cancer dataset. It compares seven classification algorithms and tunes the strongest ones.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mahi2399/Breast_Cancer_Diagnostic.ipynb/blob/main/Breast_Cancer_Diagnostic.ipynb)

> **Please read first:** this page shows the original version of the project, kept as a record. Its results come from one 80/20 split (114 test samples), and scaling was done before the split. A later check on 25 test folds found no clear winner between logistic regression and SVM, and no measurable gain from tuning. For the current results, see the **[corrected version](corrected-version/README.md)**.

## Dataset

- **569 patients** and 30 numeric features (radius, texture, perimeter, area, smoothness, concavity and others, each given as a mean, standard error and worst value)
- Target: `diagnosis`, either M (malignant) or B (benign)
- No missing values, after dropping the empty `Unnamed: 32` column and the `id` column

Source: [Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). Save it as `data.csv` next to the notebook before running it.

## Workflow

1. **Exploratory analysis:** class balance and a feature correlation heatmap
2. **Preprocessing:** label encoding (M → 1, B → 0) and feature scaling (z-score standardisation, with min-max normalisation shown for comparison)
3. **Train/test split:** 80/20 stratified split, with 455 training and 114 test samples
4. **Modelling:** seven classifiers compared on the same test set
5. **Hyperparameter tuning:** `GridSearchCV` with 5-fold cross-validation (81 parameter combinations) for Random Forest and XGBoost
6. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, ROC curves and confusion matrices

## Results (test set, 114 patients)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|---------:|----------:|-------:|---:|--------:|
| **SVM (RBF kernel)** | **97.4%** | **100%** | 92.9% | **0.963** | 0.995 |
| Logistic Regression | 96.5% | 97.5% | 92.9% | 0.951 | **0.996** |
| Random Forest | 96.5% | 100% | 90.5% | 0.950 | 0.994 |
| XGBoost | 96.5% | 100% | 90.5% | 0.950 | 0.994 |
| K-Nearest Neighbours | 94.7% | 97.4% | 88.1% | 0.925 | 0.980 |
| Decision Tree | 93.0% | 90.5% | 90.5% | 0.905 | 0.925 |
| Naive Bayes | 92.1% | 92.3% | 85.7% | 0.889 | 0.989 |

After grid-search tuning, **Random Forest** and **XGBoost** both improved to **97.4% accuracy**, the same as SVM.

**Interpretation:** SVM and the tuned ensemble models made **no false-positive malignant predictions** (precision 100%) and missed only 3 of 42 malignant cases. In a medical screening setting, recall on malignant cases matters most, because a missed cancer costs far more than a false alarm. Further work should therefore tune the decision threshold for recall, not just accuracy.

## Tools

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Seaborn · Google Colab

---
**Author:** Md. Ridwanul Kabir Mahi, BBA (MIS), BRAC University
