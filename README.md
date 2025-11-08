# 🔍 Logistic Regression Binary Classification (Synthetic Data)

## 📘 Project Overview
This project demonstrates the implementation and evaluation of a **Logistic Regression model** for a **binary classification** task using Python's `scikit-learn` library.  
The model is trained on a **synthetic dataset** generated specifically for classification.

---

## 🚀 Goal
The primary goal of this project is to:

- Generate a synthetic binary classification dataset.  
- Train a Logistic Regression model on the dataset.  
- Evaluate the model's performance using key classification metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`) and visualization tools (`Confusion Matrix`, `ROC Curve`).  
- Visualize the results to better understand model performance.

---

## 💻 Dependencies
The following Python libraries are required to run the notebook:

- `numpy`  
- `pandas`  
- `scikit-learn` (`sklearn`)  
- `matplotlib`  

These are imported in the first cell of the notebook:

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from matplotlib import style
style.use('dark_background')
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score, accuracy_score,
    ConfusionMatrixDisplay, classification_report, RocCurveDisplay
)
```

---

## 📁 Dataset
The dataset is **synthetically generated** using `sklearn.datasets.make_classification` to ensure a simple, separable binary classification problem for demonstration.

| Parameter | Value | Description |
|------------|--------|-------------|
| `n_samples` | 200 | Total number of data points |
| `n_features` | 2 | Total number of features (easy to plot) |
| `n_informative` | 2 | Number of features that contribute to the target |
| `n_redundant` | 0 | Number of redundant features |
| `n_classes` | 2 | Number of classes (binary: 0 and 1) |
| `random_state` | 42 | Seed for reproducibility |

The data is split into:
- **Training Data Shape:** (160, 2)
- **Testing Data Shape:** (40, 2)

---

## 📈 Model Training & Prediction
A `LogisticRegression` model from `sklearn.linear_model` is initialized and trained on the training data (`x_train`, `y_train`).

**Key Outputs:**  
- **Prediction Probabilities (`y_pred_prob`)** — Probability of each test sample belonging to class 0 or class 1.  
- **Predicted Classes (`y_pred`)** — Final class predictions (0 or 1) based on the default threshold (0.5).

**Sample Output:**

| Prob_class_0 | Prob_class_1 | Predicted_class |
|---------------|---------------|-----------------|
| 0.030 | 0.970 | 1 |
| 0.447 | 0.553 | 1 |
| 0.995 | 0.005 | 0 |
| 0.475 | 0.525 | 1 |
| ... | ... | ... |

---

## ✅ Model Evaluation

### 1. Classification Metrics
| Metric | Result |
|---------|---------|
| **Accuracy** | 0.800 (80%) |
| **Precision (macro)** | 0.803 |
| **Recall (macro)** | 0.797 |
| **F1-score (macro)** | 0.798 |

---

### 2. Confusion Matrix

```
[[14  5]
 [ 3 18]]
```
- **True Negatives (TN):** 14  
- **False Positives (FP):** 5  
- **False Negatives (FN):** 3  
- **True Positives (TP):** 18  

---

### 3. Classification Report

| Class | Precision | Recall | F1-Score | Support |
|--------|------------|---------|-----------|----------|
| 0 | 0.82 | 0.74 | 0.78 | 19 |
| 1 | 0.78 | 0.86 | 0.82 | 21 |
| **Accuracy** | | | **0.80** | 40 |
| **Macro avg** | 0.80 | 0.80 | 0.80 | 40 |
| **Weighted avg** | 0.80 | 0.80 | 0.80 | 40 |

---

### 4. ROC Curve
The **Receiver Operating Characteristic (ROC) Curve** plots the **True Positive Rate (TPR)** vs **False Positive Rate (FPR)** at various thresholds.  
A high **AUC (Area Under Curve)** indicates better classification performance.

```python
from sklearn.metrics import RocCurveDisplay
RocCurveDisplay.from_predictions(y_test, y_pred_prob)
plt.show()
```

---

## 💡 Conclusion
The Logistic Regression model achieved **80% accuracy** on the synthetic test set, with balanced Precision and Recall scores (~0.80).  
The confusion matrix shows slightly more **False Positives (5)** than **False Negatives (3)**, indicating a minor tendency to misclassify class 1 when the true label was 0.

Overall, the model demonstrates strong performance for this binary classification problem.

---

## 🔬 Next Steps
Would you like to explore how changing parameters like `random_state` or `test_size` affects the model’s accuracy?  
Try modifying them and re-run the notebook to observe changes in model behavior!

---

👩‍💻 **Author:** Sania Akter  
📅 *November 2025*  
📧 *saniaakter727@gmail.com*
