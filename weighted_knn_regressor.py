# weighted_knn_regressor.py

import numpy as np

class WeightedKNNRegressor:
    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def predict(self, X):
        X = np.array(X)
        predictions = []

        for x_test in X:
            distances = np.linalg.norm(self.X_train - x_test, axis=1)

            epsilon = 1e-5
            weights = 1 / (distances + epsilon)


            k_indices = np.argsort(distances)[:self.k]
            k_weights = weights[k_indices]
            k_targets = self.y_train[k_indices]


            weighted_sum = np.sum(k_weights * k_targets)
            sum_weights = np.sum(k_weights)
            prediction = weighted_sum / sum_weights

            predictions.append(prediction)

        return np.array(predictions)
