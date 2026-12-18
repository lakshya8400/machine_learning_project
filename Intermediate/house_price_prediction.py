"""House Price Prediction (Regression).

Predict house prices from features (rooms, location, income, etc.).
Model: Linear Regression (+ comparison with Decision Tree).
Libraries: scikit-learn, pandas, numpy.
Metrics: MSE, RMSE, MAE.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error


def main():
    # 1. Load data
    data = fetch_california_housing(as_frame=True)
    X = data.data
    y = data.target  # median house value (in $100,000s)

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target: median house value (in $100,000s)")

    # 2. Train/test split + scaling
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 3. Train models
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
    }

    print("\n" + "=" * 60)
    print(f"{'Model':<20} {'MSE':>12} {'RMSE':>10} {'MAE':>10}")
    print("=" * 60)

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mse = mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, preds)

        print(f"{name:<20} {mse:>12.4f} {rmse:>10.4f} {mae:>10.4f}")

    print("=" * 60)
    print("\nNote: prices are in $100,000s (e.g. MAE 0.53 ≈ $53,000 error).")


if __name__ == "__main__":
    main()
