This project demonstrates the implementation and evaluation of a Logistic Regression model for a binary classification task using Python's scikit-learn library. The model is trained on a synthetic dataset generated specifically for classification.

🚀 Goal
The primary goal of this project is to:

Generate a synthetic binary classification dataset.

Train a Logistic Regression model on the dataset.

Evaluate the model's performance using key classification metrics (Accuracy, Precision, Recall, F1-Score) and visualization tools (Confusion Matrix, ROC Curve).

Visualize the results to better understand model performance.

💻 Dependencies
The following Python libraries are required to run the notebook:

numpy

pandas

scikit-learn (sklearn)

matplotlib

These are imported in the first cell of the notebook:

Python

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from matplotlib import style
style.use('dark_background')
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score, ConfusionMatrixDisplay, classification_report, RocCurveDisplay
📁 Dataset
The dataset is synthetically generated using sklearn.datasets.make_classification to ensure a simple, separable binary classification problem for demonstration.

Parameter	Value	Description
n_samples	200	Total number of data points.
n_features	2	Total number of features (easy to plot).
n_informative	2	Number of features that contribute to the target.
n_redundant	0	Number of redundant features.
n_classes	2	Number of classes (binary: 0 and 1).
random_state	42	Seed for reproducibility.

Export to Sheets

The data is split into Training (80%) and Testing (20%) sets.

Training Data Shape: (160, 2)

Testing Data Shape: (40, 2)

📈 Model Training & Prediction
A LogisticRegression model from sklearn.linear_model is initialized and trained on the training data (x_train, y_train).

Key Outputs:
Prediction Probabilities (y_pred_prob): The model outputs the probability of each test sample belonging to class 0 and class 1.

Predicted Classes (y_pred): The final class prediction (0 or 1) based on a default threshold (usually 0.5).

A sample of the predictions and probabilities:

Prob_class_0	Prob_class_1	Predicted_class
0.030204	0.969796	1
0.446606	0.553394	1
0.994901	0.005099	0
0.475474	0.524526	1
...	...	...

Export to Sheets

✅ Model Evaluation
The model's performance is assessed using various metrics and visualizations on the test set (x_test, y_test).

1. Classification Metrics
The following metrics were calculated:

Metric	Result
Accuracy	0.800 (80.00%)
Precision (macro)	0.803
Recall (macro)	0.797
F1-score (macro)	0.798

Export to Sheets

2. Confusion Matrix
The confusion matrix provides a detailed breakdown of correct and incorrect predictions:

( 
14
3
​
  
5
18
​
 )
True Negatives (TN): 14 (Correctly predicted Class 0)

False Positives (FP): 5 (Incorrectly predicted Class 1)

False Negatives (FN): 3 (Incorrectly predicted Class 0)

True Positives (TP): 18 (Correctly predicted Class 1)

3. Classification Report
Class	Precision	Recall	F1-Score	Support
0	0.82	0.74	0.78	19
1	0.78	0.86	0.82	21
accuracy			0.80	40
macro avg	0.80	0.80	0.80	40
weighted avg	0.80	0.80	0.80	40

Export to Sheets

4. ROC Curve
The Receiver Operating Characteristic (ROC) curve plots the True Positive Rate (TPR) against the False Positive Rate (FPR) at various threshold settings. The Area Under the Curve (AUC) is a measure of the model's ability to distinguish between classes.

The ROC Curve for this model is also displayed in the notebook. A high AUC (closer to 1.0) indicates a better performing model.

💡 Conclusion
The Logistic Regression model achieved an 80% accuracy on the synthetic test set, with balanced Precision and Recall scores (approximately 0.80) across both classes. The confusion matrix shows a slightly higher number of False Positives (5) than False Negatives (3), indicating the model was slightly more prone to incorrectly predicting Class 1 when the true class was Class 0. Overall, the model demonstrates good performance for this classification problem.

Would you like to explore the impact of changing the random_state or the test_size on the model's accuracy?
