# ============================================================
# Advanced Scratch ML Models (Regression) with L2 regularization
# - LinearRegressionL2 (closed-form ridge + optional GD)
# - DecisionTreeL2 (regression tree, variance reduction, leaf L2)
# - RandomForestL2 (bootstrap + feature subsampling)
# - GradientBoostingL2 (stagewise boosting using DecisionTreeL2)
# ============================================================

import numpy as np
from copy import deepcopy

# ---------------------------
# Linear Regression with L2 (Ridge)
# ---------------------------
class LinearRegressionL2:
    def __init__(self, l2=1.0, fit_intercept=True, solver="closed_form"):
        """
        solver: "closed_form" or "gd"
        l2: regularization strength (lambda)
        """
        self.l2 = float(l2)
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.coef_ = None  # includes intercept when fit_intercept True

    def _add_intercept(self, X):
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if self.fit_intercept:
            Xb = self._add_intercept(X)
        else:
            Xb = X

        if self.solver == "closed_form":
            # Closed-form ridge: (X^T X + lambda*I)^-1 X^T y
            n_features = Xb.shape[1]
            I = np.eye(n_features)
            if self.fit_intercept:
                I[0, 0] = 0.0  # do not penalize intercept
            A = Xb.T @ Xb + self.l2 * I
            self.coef_ = np.linalg.pinv(A) @ (Xb.T @ y)
        else:
            # simple gradient descent fallback
            lr = 0.01
            epochs = 2000
            w = np.zeros(Xb.shape[1])
            for _ in range(epochs):
                preds = Xb @ w
                grad = (Xb.T @ (preds - y)) / len(y) + self.l2 * w
                if self.fit_intercept:
                    grad[0] -= self.l2 * w[0]  # avoid regularizing intercept
                w -= lr * grad
            self.coef_ = w

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if self.fit_intercept:
            Xb = self._add_intercept(X)
        else:
            Xb = X
        return Xb @ self.coef_

# ---------------------------
# Decision Tree Regressor (with L2 leaf penalty)
# ---------------------------
class DecisionTreeL2:
    def __init__(self, max_depth=5, min_samples_split=10, min_impurity_decrease=0.0, l2=0.0):
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_impurity_decrease = float(min_impurity_decrease)
        self.l2 = float(l2)
        self.tree_ = None

    class Node:
        def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
            self.feature = feature
            self.threshold = threshold
            self.left = left
            self.right = right
            self.value = value

    def _variance(self, y):
        if len(y) == 0:
            return 0.0
        return np.var(y)  # population variance

    def _leaf_value(self, y):
        # leaf prediction with L2 "shrinkage" on value (simple)
        if len(y) == 0:
            return 0.0
        mu = np.mean(y)
        # Shrink towards zero proportional to l2
        return mu / (1.0 + self.l2)

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        best_feature, best_threshold, best_score = None, None, np.inf
        current_var = self._variance(y)
        if n_samples < 2:
            return None, None

        # For efficiency, consider unique values or quantiles per feature
        for feature in range(n_features):
            col = X[:, feature]
            thresholds = np.unique(col)
            # if too many unique thresholds, sample quantiles
            if thresholds.size > 50:
                thresholds = np.percentile(col, np.linspace(0, 100, 51))
            for thr in thresholds:
                left_mask = col <= thr
                right_mask = ~left_mask
                if left_mask.sum() < self.min_samples_split or right_mask.sum() < self.min_samples_split:
                    continue
                left_var = self._variance(y[left_mask])
                right_var = self._variance(y[right_mask])
                # weighted variance
                score = (left_mask.sum() * left_var + right_mask.sum() * right_var) / n_samples
                # improvement (smaller is better)
                if score + self.min_impurity_decrease < best_score:
                    best_score = score
                    best_feature = feature
                    best_threshold = thr
        return best_feature, best_threshold

    def _build(self, X, y, depth):
        # stopping conditions
        if depth >= self.max_depth or len(y) < self.min_samples_split or np.all(y == y[0]):
            return DecisionTreeL2.Node(value=self._leaf_value(y))

        feature, threshold = self._best_split(X, y)
        if feature is None:
            return DecisionTreeL2.Node(value=self._leaf_value(y))

        left_idx = X[:, feature] <= threshold
        right_idx = ~left_idx

        left = self._build(X[left_idx], y[left_idx], depth + 1)
        right = self._build(X[right_idx], y[right_idx], depth + 1)
        return DecisionTreeL2.Node(feature=feature, threshold=threshold, left=left, right=right)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        self.tree_ = self._build(X, y, 0)

    def _predict_row(self, node, x):
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_row(node.left, x)
        return self._predict_row(node.right, x)

    def predict(self, X):
        X = np.asarray(X)
        return np.array([self._predict_row(self.tree_, xi) for xi in X])

# ---------------------------
# Random Forest (ensemble of DecisionTreeL2)
# ---------------------------
class RandomForestL2:
    def __init__(self, n_estimators=10, max_depth=5, min_samples_split=10,
                 max_features="sqrt", bootstrap=True, l2=0.0, random_state=None):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.max_features = max_features
        self.bootstrap = bool(bootstrap)
        self.l2 = float(l2)
        self.random_state = random_state
        self.trees = []
        self.feature_indices = []
        self._rng = np.random.default_rng(random_state)

    def _max_features_count(self, n_features):
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(self.max_features, float):
            return max(1, int(self.max_features * n_features))
        if isinstance(self.max_features, int):
            return self.max_features
        return n_features

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        n_samples, n_features = X.shape
        m = self._max_features_count(n_features)
        self.trees = []
        self.feature_indices = []

        for i in range(self.n_estimators):
            if self.bootstrap:
                idx = self._rng.integers(0, n_samples, size=n_samples)
            else:
                idx = np.arange(n_samples)

            feat_idx = self._rng.choice(n_features, size=m, replace=False)
            self.feature_indices.append(feat_idx)

            X_sample = X[idx][:, feat_idx]
            y_sample = y[idx]

            tree = DecisionTreeL2(max_depth=self.max_depth, min_samples_split=self.min_samples_split, l2=self.l2)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        X = np.asarray(X)
        preds = []
        for tree, feats in zip(self.trees, self.feature_indices):
            preds.append(tree.predict(X[:, feats]))
        preds = np.vstack(preds)  # (n_trees, n_samples)
        return preds.mean(axis=0)

# ---------------------------
# Gradient Boosting (stagewise, using small DecisionTreeL2 learners)
# ---------------------------
class GradientBoostingL2:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 min_samples_split=8, l2=0.0, random_state=None):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.l2 = float(l2)
        self.random_state = random_state
        self.trees = []
        self.initial_prediction = None
        self._rng = np.random.default_rng(random_state)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        n_samples = len(y)
        # init prediction
        self.initial_prediction = np.mean(y)
        pred = np.full(n_samples, self.initial_prediction, dtype=float)
        self.trees = []

        for m in range(self.n_estimators):
            residual = y - pred
            tree = DecisionTreeL2(max_depth=self.max_depth, min_samples_split=self.min_samples_split, l2=self.l2)
            tree.fit(X, residual)
            update = tree.predict(X)
            pred = pred + self.learning_rate * update
            self.trees.append(tree)

    def predict(self, X):
        X = np.asarray(X)
        pred = np.full(X.shape[0], self.initial_prediction, dtype=float)
        for tree in self.trees:
            pred = pred + self.learning_rate * tree.predict(X)
        return pred
