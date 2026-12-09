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

inside the `data` folder. The expected path is:

`data/WA_Fn-UseC_-HR-Employee-Attrition.csv`

The dataset is not bundled in this ZIP.

## 2. Run in Visual Studio Code (Windows)

1. Install Python 3.10 or newer from https://www.python.org/downloads/
   During installation, tick **Add Python to PATH**.
2. Install Visual Studio Code from https://code.visualstudio.com/.
3. In VS Code, install the Microsoft **Python** extension.
4. Extract this ZIP to a normal folder, for example `Documents/Employee_Attrition_Project`.
5. In VS Code choose **File > Open Folder** and open that extracted folder.
6. Open **Terminal > New Terminal**.
7. Create a virtual environment:

   ```powershell
   py -m venv .venv
   ```

8. Activate it:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use Command Prompt terminal instead:

   ```bat
   .venv\Scripts\activate.bat
   ```

9. Select the environment in VS Code: press `Ctrl+Shift+P`, choose
   **Python: Select Interpreter**, and select the interpreter under `.venv`.
10. Install dependencies:

    ```powershell
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    ```

11. Download/place the CSV as described above.
12. Run:

    ```powershell
    python main.py
    ```

If `python` is not recognised, try `py main.py` after activating the environment.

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

## 5. Limitations, bias and responsible use

- The commonly distributed IBM HR dataset has around 1,470 rows and is small.
  It should be treated as a benchmark/teaching dataset, not a representative
  sample of all employers, countries, industries or workforces.
- Historical patterns may not generalise to current employees or other
  organisations. External validation is required before any real deployment.
- Features such as age, gender, marital status, education, income and department
  may encode protected or sensitive characteristics, historical inequalities,
  or proxies for them. Removing one sensitive feature does not necessarily
  remove proxy bias.
- Model performance can differ across demographic or job-related groups.
  This starter project does not perform a complete fairness audit.
- Correlation and predictive importance do not establish causation or explain
  why an employee leaves.
- Predictions are uncertain and may create false alarms or missed cases.
- Do not use this model to terminate, discipline, deny promotion to, or otherwise
  disadvantage an individual. It is for learning and carefully governed
  aggregate workforce research, not automated employment decisions.
- Employee data is sensitive. Obtain appropriate authorisation, minimise data,
  protect access, and follow applicable privacy and employment laws.

### Possible extensions

- Evaluate subgroup false-positive and false-negative rates with an appropriate
  fairness toolkit.
- Add calibration and threshold analysis.
- Tune hyperparameters using nested cross-validation.
- Test on a genuinely independent, authorised dataset.
- Monitor data drift and model performance over time.
- Add explainability while avoiding treating feature attribution as causality.

## Technical notes

All algorithms use scikit-learn and run on CPU. `n_jobs=1` is used for the
Random Forest and cross-validation to keep resource use predictable.
Linear Regression is included only as an educational baseline: a binary
outcome is better handled by a classification model such as Logistic Regression.
