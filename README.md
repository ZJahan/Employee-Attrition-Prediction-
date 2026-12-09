# Employee Attrition Prediction (CPU-only)

A small educational machine-learning project using the public IBM HR Analytics
Employee Attrition & Performance dataset. It runs on a normal CPU; no GPU,
CUDA, TensorFlow, or PyTorch is required.

## What it demonstrates

- Data loading, duplicate/constant-column removal, identifier removal, target encoding
- Missing-value imputation and categorical one-hot encoding
- Exploratory data analysis (attrition distribution, correlations, overtime)
- Linear Regression as an educational regression baseline
- Logistic Regression, Decision Tree, Random Forest, and RBF Support Vector Machine
- Stratified 5-fold cross-validation and model selection using ROC-AUC
- Test-set accuracy, precision, recall, F1, ROC-AUC, classification report
- Confusion matrix, ROC curve, model comparison chart and saved model

## 1. Get the dataset

Download the IBM HR Analytics Employee Attrition & Performance CSV from:

https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

You may need a Kaggle account. Extract the downloaded archive if necessary.
Place the CSV named:

`WA_Fn-UseC_-HR-Employee-Attrition.csv`

inside the `data` folder.

## 2. Run in Visual Studio Code (Windows)
1. Create a virtual environment:

   ```powershell
   py -m venv .venv
   ```
2. Install dependencies:

    ```powershell
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    ```
3. Run:

    ```powershell
    python main.py
    ```

## 3. Outputs

After a successful run:

- `outputs/attrition_distribution.png`
- `outputs/correlation_heatmap.png`
- `outputs/overtime_attrition.png` (if the column exists)
- `outputs/confusion_matrix.png`
- `outputs/roc_curve.png`
- `outputs/model_comparison.png`
- `outputs/model_comparison.csv`
- `outputs/selected_model_test_metrics.csv`
- `models/best_attrition_model.joblib`

## 4. Metric interpretation

Attrition is encoded as 1 (left) and 0 (stayed).

- **Accuracy:** fraction of all test records classified correctly.
- **Precision:** among employees predicted to leave, fraction who left.
- **Recall:** among employees who left, fraction identified by the model.
- **F1:** harmonic mean of precision and recall.
- **ROC-AUC:** ranking/discrimination performance across classification thresholds.

Accuracy alone can be misleading if the dataset has more stayers than leavers.
Review precision, recall, F1 and ROC-AUC together. The default classification
threshold is 0.5; operational threshold selection should consider the relative
costs of false positives and false negatives.

