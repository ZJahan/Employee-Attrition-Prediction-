"""
Employee Attrition Prediction - CPU-only ML project
Dataset: IBM HR Analytics Employee Attrition & Performance (CSV supplied by user)

Run from the project root:
    python main.py
"""

from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix, mean_absolute_error,
    mean_squared_error, r2_score, RocCurveDisplay
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
RANDOM_STATE = 42


def make_dirs():
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)


def load_and_clean_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"\nDataset not found:\n  {DATA_PATH}\n\n"
            "Download the IBM HR Analytics Employee Attrition CSV and place it "
            "inside the project's data folder. See README.md for instructions."
        )

    df = pd.read_csv(DATA_PATH)
    print(f"Original dataset shape: {df.shape}")

    # Remove exact duplicate rows and constant columns.
    df = df.drop_duplicates().copy()
    constant_cols = [
        c for c in df.columns if df[c].nunique(dropna=False) <= 1
    ]
    if constant_cols:
        df = df.drop(columns=constant_cols)

    # EmployeeNumber is an identifier, not a meaningful predictor.
    if "EmployeeNumber" in df.columns:
        df = df.drop(columns=["EmployeeNumber"])

    if "Attrition" not in df.columns:
        raise ValueError("The CSV must contain a column named 'Attrition'.")

    # Normalize the target safely.
    target = df["Attrition"].astype(str).str.strip().str.lower()
    mapping = {"yes": 1, "no": 0, "1": 1, "0": 0}
    df["Attrition"] = target.map(mapping)
    df = df.dropna(subset=["Attrition"]).copy()
    df["Attrition"] = df["Attrition"].astype(int)

    if df["Attrition"].nunique() != 2:
        raise ValueError("Attrition must contain both classes: Yes and No.")

    print(f"Cleaned dataset shape: {df.shape}")
    print("\nTarget distribution (0=Stayed, 1=Left):")
    print(df["Attrition"].value_counts())
    print("\nMissing values by column:")
    print(df.isna().sum().sort_values(ascending=False).head(15))
    return df


def run_eda(df):
    # Target distribution
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Attrition")
    plt.title("Employee Attrition Distribution")
    plt.xlabel("Attrition (0 = Stayed, 1 = Left)")
    plt.ylabel("Number of employees")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "attrition_distribution.png", dpi=160)
    plt.close()

    # Numeric correlation heatmap
    numeric = df.select_dtypes(include=np.number)
    plt.figure(figsize=(13, 9))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()

    # Optional overtime plot
    if "OverTime" in df.columns:
        plt.figure(figsize=(7, 5))
        sns.countplot(data=df, x="OverTime", hue="Attrition")
        plt.title("Attrition by Overtime")
        plt.xlabel("Overtime")
        plt.ylabel("Number of employees")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "overtime_attrition.png", dpi=160)
        plt.close()


def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features)
    ])
    return preprocessor


def evaluate_model(model, X_test, y_test, model_name):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    }

    print("\nTest-set metrics")
    for metric, value in metrics.items():
        if metric != "Model":
            print(f"{metric:10s}: {value:.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_test, predictions, target_names=["Stayed", "Left"], zero_division=0
    ))

    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Stayed", "Left"], yticklabels=["Stayed", "Left"]
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    RocCurveDisplay.from_estimator(model, X_test, y_test)
    plt.title(f"ROC Curve - {model_name}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=160)
    plt.close()

    return metrics


def main():
    make_dirs()
    print("=" * 62)
    print("EMPLOYEE ATTRITION PREDICTION (CPU-ONLY)")
    print("=" * 62)

    df = load_and_clean_data()
    run_eda(df)

    X = df.drop(columns="Attrition")
    y = df["Attrition"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor(X)

    # Linear Regression is included as an educational regression baseline.
    # It is not the preferred algorithm for a binary classification target.
    linear_baseline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", LinearRegression())
    ])
    linear_baseline.fit(X_train, y_train)
    linear_pred = np.clip(linear_baseline.predict(X_test), 0, 1)
    print("\nLinear Regression baseline (not a classifier)")
    print(f"MAE : {mean_absolute_error(y_test, linear_pred):.4f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, linear_pred)):.4f}")
    print(f"R2  : {r2_score(y_test, linear_pred):.4f}")

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=5, class_weight="balanced",
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_split=5,
            min_samples_leaf=2, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=1
        ),
        "Support Vector Machine": SVC(
            kernel="rbf", C=1.0, probability=True,
            class_weight="balanced", random_state=RANDOM_STATE
        )
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    best_name, best_score, best_pipeline = None, -np.inf, None

    print("\n5-fold stratified cross-validation (selection metric: ROC-AUC)")
    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessing", build_preprocessor(X)),
            ("model", estimator)
        ])
        scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv,
            scoring="roc_auc", n_jobs=1
        )
        mean_score = float(scores.mean())
        std_score = float(scores.std())
        cv_rows.append({
            "Model": name, "CV ROC-AUC mean": mean_score,
            "CV ROC-AUC std": std_score
        })
        print(f"{name:24s}: {mean_score:.4f} (+/- {std_score:.4f})")

        if mean_score > best_score:
            best_name, best_score, best_pipeline = name, mean_score, pipeline

    print(f"\nSelected model: {best_name} (CV ROC-AUC={best_score:.4f})")
    best_pipeline.fit(X_train, y_train)

    test_metrics = evaluate_model(best_pipeline, X_test, y_test, best_name)
    comparison = pd.DataFrame(cv_rows).sort_values(
        "CV ROC-AUC mean", ascending=False
    )
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame([test_metrics]).to_csv(
        OUTPUT_DIR / "selected_model_test_metrics.csv", index=False
    )

    plt.figure(figsize=(9, 5))
    sns.barplot(data=comparison, x="CV ROC-AUC mean", y="Model")
    plt.xlim(0, 1)
    plt.title("Model Comparison - 5-fold CV ROC-AUC")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=160)
    plt.close()

    model_path = MODEL_DIR / "best_attrition_model.joblib"
    joblib.dump(best_pipeline, model_path)

    print("\nSaved files:")
    print(f"  Model: {model_path.relative_to(ROOT)}")
    print(f"  Results and charts: {OUTPUT_DIR.relative_to(ROOT)}/")
    print("\nFinished. Review README.md for interpretation and limitations.")


if __name__ == "__main__":
    main()
