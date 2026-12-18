"""Early Disease Detection (Healthcare — Classification).

Detect breast cancer (malignant vs benign) from cell features.
Model: Logistic Regression (a simple, interpretable ML model).
Libraries: scikit-learn, numpy.
Metrics: accuracy, precision, recall, F1-score, ROC-AUC.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve)


def main():
    # 1. Load data
    data = load_breast_cancer()
    X, y = data.data, data.target  # 0 = malignant, 1 = benign

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Classes: {data.target_names.tolist()}")
    print(f"Class balance: {np.bincount(y)} (malignant, benign)")

    # 2. Split + scale
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 3. Train models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    }

    print("\n" + "=" * 90)
    print(f"{'Model':<20} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>8}")
    print("=" * 90)

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)

        print(f"{name:<20} {acc:>9.4f} {prec:>10.4f} {rec:>8.4f} {f1:>8.4f} {auc:>8.4f}")

    print("=" * 90)
    print("\nMetrics legend:")
    print("  Accuracy  = % correctly classified")
    print("  Precision = % of predicted-positive that are truly positive")
    print("  Recall    = % of actual positives correctly found")
    print("  F1        = harmonic mean of precision & recall")
    print("  ROC-AUC   = ability to distinguish classes (1.0 = perfect)")


if __name__ == "__main__":
    main()
