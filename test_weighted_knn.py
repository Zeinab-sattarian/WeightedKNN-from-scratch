# test_weighted_knn.py

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import argparse
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from weighted_knn_regressor import WeightedKNNRegressor

def run_test(k_values):

    np.random.seed(42)
    X = np.sort(5 * np.random.rand(100, 1), axis=0)
    y = np.sin(X).ravel() + 0.1 * np.random.randn(100)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    X_test = np.linspace(0, 5, 100).reshape(-1, 1)

    plt.figure(figsize=(10, 6))
    mse_records = []

    for k in k_values:
        model = WeightedKNNRegressor(k=k)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        plt.plot(X_test, predictions, label=f'k={k}')

        train_preds = model.predict(X_train)
        val_preds = model.predict(X_val)
        train_mse = mean_squared_error(y_train, train_preds)
        val_mse = mean_squared_error(y_val, val_preds)

        print(f"\n=== Results for k = {k} ===")
        print(f"Train Mean Squared Error (MSE): {train_mse:.4f}")
        print(f"Validation Mean Squared Error (MSE): {val_mse:.4f}")
        print("\nSample predictions on validation data:")
        for i in range(min(5, len(y_val))):
            print(f"  X = {X_val[i][0]:.3f} → Actual y = {y_val[i]:.3f}, Predicted y = {val_preds[i]:.3f}")
        print(f"\nValidation prediction details saved in val_predictions_k{k}.csv")

        mse_records.append({"k": k, "train_mse": train_mse, "val_mse": val_mse})

        # Save val predictions (actual vs predicted)
        df_val = pd.DataFrame({
            "X_val": X_val.flatten(),
            "actual_y_val": y_val,
            "predicted_y_val": val_preds
        })
        df_val.to_csv(f"val_predictions_k{k}.csv", index=False)

    plt.scatter(X_train, y_train, color='black', label='Training Data', alpha=0.5)
    plt.scatter(X_val, y_val, color='green', label='Validation Data', alpha=0.5)
    plt.title('Weighted KNN Regression - Multiple k Values')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("weighted_knn_regression.png")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Weighted KNN Regression test")
    parser.add_argument('--k', nargs='+', type=int, default=[1, 3, 5, 10, 20], help='List of k values')
    args = parser.parse_args()
    run_test(args.k)
