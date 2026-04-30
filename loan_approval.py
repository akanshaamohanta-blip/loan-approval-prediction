import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

# 1. Load Dataset

def load_data(filepath="loan.csv"):
    """
    Load the loan approval dataset.
    Download from: https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset
    Columns: Loan_ID, Gender, Married, Dependents, Education, Self_Employed,
             ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term,
             Credit_History, Property_Area, Loan_Status
    """
    df = pd.read_csv(filepath)
    print(f"[✓] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"    Target distribution:\n{df['Loan_Status'].value_counts()}\n")
    return df

# 2. Explore Data

def explore_data(df):
    """Print basic info and missing value counts."""
    print("── Dataset Info ──")
    print(df.dtypes)
    print(f"\n── Missing Values ──")
    print(df.isnull().sum())
    print()

# 3. Clean Data & Handle Missing Values

def clean_data(df):
    """
    - Drop Loan_ID (not a feature).
    - Fill categorical columns with mode.
    - Fill numerical columns with median.
    """
    df = df.drop(columns=["Loan_ID"], errors="ignore")

    categorical_cols = ["Gender", "Married", "Dependents", "Self_Employed", "Credit_History"]
    numerical_cols   = ["LoanAmount", "Loan_Amount_Term"]

    for col in categorical_cols:
        if col in df.columns:
            mode_val = df[col].mode()[0]
            n_missing = df[col].isnull().sum()
            df[col].fillna(mode_val, inplace=True)
            print(f"[✓] '{col}': filled {n_missing} missing with mode='{mode_val}'")

    for col in numerical_cols:
        if col in df.columns:
            median_val = df[col].median()
            n_missing = df[col].isnull().sum()
            df[col].fillna(median_val, inplace=True)
            print(f"[✓] '{col}': filled {n_missing} missing with median={median_val:.1f}")

    print()
    return df

# 4. Encode Categorical Features

def encode_features(df):
    """
    Label-encode all object (string) columns.
    Loan_Status: Y → 1, N → 0.
    """
    le = LabelEncoder()
    encoders = {}

    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"[✓] Encoded '{col}': {list(le.classes_)} → {list(le.transform(le.classes_))}")

    print()
    return df, encoders

# 5. Train / Test Split

def split_data(df):
    """Split into 80% train / 20% test."""
    X = df.drop(columns=["Loan_Status"])
    y = df["Loan_Status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"[✓] Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test

# 6. Scale Features

def scale_features(X_train, X_test):
    """Scale numerical features with StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    print("[✓] Features scaled.\n")
    return X_train_scaled, X_test_scaled, scaler

# 7. Train Models

def train_models(X_train, y_train):
    """Train Logistic Regression, Decision Tree, and Random Forest."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"[✓] Trained: {name}")

    print()
    return models

# 8. Evaluate Models

def evaluate_models(models, X_test, y_test):
    """Evaluate each model with Accuracy, Precision, Recall, F1, Confusion Matrix."""
    results = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        cm   = confusion_matrix(y_test, y_pred)

        results[name] = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

        print(f"\n{'═'*50}")
        print(f"  {name}")
        print(f"{'═'*50}")
        print(f"  Accuracy  : {acc:.4f}")
        print(f"  Precision : {prec:.4f}")
        print(f"  Recall    : {rec:.4f}")
        print(f"  F1 Score  : {f1:.4f}")
        print(f"\n  Confusion Matrix:\n{cm}")
        print(f"\n  Full Report:\n{classification_report(y_test, y_pred)}")

    return results

# 9. Plot Confusion Matrices

def plot_confusion_matrices(models, X_test, y_test):
    """Plot confusion matrix for each model side by side."""
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4))

    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Rejected", "Approved"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name, fontsize=11)

    plt.suptitle("Confusion Matrices – Loan Approval", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=150)
    plt.show()
    print("[✓] Confusion matrices saved as 'confusion_matrices.png'")

# 10. Predict a New Applicant

def predict_applicant(model, scaler, feature_names, applicant_data):
    """
    Predict loan approval for a single applicant.

    Args:
        applicant_data (dict): Feature values already label-encoded.
    """
    row = pd.DataFrame([applicant_data])[feature_names]
    row_scaled = scaler.transform(row)
    prediction = model.predict(row_scaled)[0]
    probability = model.predict_proba(row_scaled)[0]

    label = "Approved ✅" if prediction == 1 else "Rejected ❌"
    print(f"\n[Loan Decision] {label}")
    print(f"  P(Rejected) = {probability[0]:.2%}  |  P(Approved) = {probability[1]:.2%}")
    return label

# 11. Main

if __name__ == "__main__":
    # ── Step 1: Load
    df = load_data("loan.csv")

    # ── Step 2: Explore
    explore_data(df)

    # ── Step 3: Clean
    df = clean_data(df)

    # ── Step 4: Encode
    df, encoders = encode_features(df)

    # ── Step 5: Split
    X_train, X_test, y_train, y_test = split_data(df)
    feature_names = list(X_train.columns) if hasattr(X_train, "columns") else None

    # ── Step 6: Scale
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    # ── Step 7: Train
    models = train_models(X_train_sc, y_train)

    # ── Step 8: Evaluate
    results = evaluate_models(models, X_test_sc, y_test)

    # ── Step 9: Plot
    plot_confusion_matrices(models, X_test_sc, y_test)

    # ── Step 10: Demo prediction
    # All values must be already encoded as integers (same as LabelEncoder output)
    # Gender: Female=0, Male=1 | Married: No=0, Yes=1 | Education: Graduate=0, Not Graduate=1
    # Self_Employed: No=0, Yes=1 | Property_Area: Rural=0, Semiurban=1, Urban=2
    # Credit_History: 0=bad, 1=good | Loan_Status: N=0, Y=1
    sample_applicant = {
        "Gender": 1,                   # Male
        "Married": 1,                  # Yes
        "Dependents": 0,               # 0 dependents
        "Education": 0,                # Graduate
        "Self_Employed": 0,            # No
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 2000.0,
        "LoanAmount": 150.0,
        "Loan_Amount_Term": 360.0,
        "Credit_History": 1.0,         # Good credit
        "Property_Area": 1,            # Semiurban
    }

    best_model = models["Random Forest"]
    predict_applicant(best_model, scaler, list(sample_applicant.keys()), sample_applicant)
