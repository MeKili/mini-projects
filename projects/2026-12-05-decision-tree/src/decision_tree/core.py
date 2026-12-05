from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    feature_idx: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None
    value: int | None = None
    samples: int = 0


class DecisionTreeClassifier:
    """Decision tree classifier using entropy-based information gain splitting."""

    def __init__(self, max_depth: int | None = None, min_samples_split: int = 2) -> None:
        """Initialize decision tree.

        Args:
            max_depth: Maximum depth of tree (None for unlimited)
            min_samples_split: Minimum samples required to split a node
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root: Node | None = None
        self.n_features: int = 0
        self.n_classes: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifier":
        """Build decision tree classifier.

        Args:
            X: Training features (n_samples, n_features)
            y: Training labels (n_samples,)

        Returns:
            self
        """
        X = np.asarray(X)
        y = np.asarray(y, dtype=int)

        self.n_features = X.shape[1]
        self.n_classes = len(np.unique(y))

        self.root = self._build_tree(X, y, depth=0)
        return self

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        n_samples = X.shape[0]

        node = Node(samples=n_samples)

        if (
            len(np.unique(y)) == 1
            or n_samples < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            node.value = int(np.bincount(y).argmax())
            return node

        best_gain = 0.0
        best_feature = 0
        best_threshold = 0.0

        parent_entropy = self._entropy(y)

        for feature_idx in range(X.shape[1]):
            feature_values = X[:, feature_idx]
            thresholds = np.unique(feature_values)

            for threshold in thresholds:
                left_mask = feature_values <= threshold
                right_mask = ~left_mask

                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue

                y_left = y[left_mask]
                y_right = y[right_mask]

                left_entropy = self._entropy(y_left)
                right_entropy = self._entropy(y_right)

                weighted_entropy = (
                    len(y_left) / n_samples * left_entropy
                    + len(y_right) / n_samples * right_entropy
                )

                gain = parent_entropy - weighted_entropy

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold

        if best_gain == 0.0:
            node.value = int(np.bincount(y).argmax())
            return node

        left_mask = X[:, best_feature] <= best_threshold
        right_mask = ~left_mask

        node.feature_idx = best_feature
        node.threshold = best_threshold
        node.left = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return node

    @staticmethod
    def _entropy(y: np.ndarray) -> float:
        counts = np.bincount(y)
        probabilities = counts / len(y)
        return float(-np.sum(probabilities * np.log2(probabilities + 1e-10)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels.

        Args:
            X: Features (n_samples, n_features)

        Returns:
            Predicted labels (n_samples,)
        """
        X = np.asarray(X)
        return np.array([self._predict_sample(x, self.root) for x in X])

    def _predict_sample(self, x: np.ndarray, node: Node | None) -> int:
        if node is None:
            return 0
        if node.value is not None:
            return node.value

        if x[node.feature_idx] <= node.threshold:
            return self._predict_sample(x, node.left)
        return self._predict_sample(x, node.right)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities.

        Args:
            X: Features (n_samples, n_features)

        Returns:
            Class probabilities (n_samples, n_classes)
        """
        X = np.asarray(X)
        proba = np.zeros((X.shape[0], self.n_classes))

        for i, x in enumerate(X):
            leaf_node = self._find_leaf(x, self.root)
            if leaf_node and leaf_node.samples > 0 and leaf_node.value is not None:
                proba[i, leaf_node.value] = 1.0

        return proba

    def _find_leaf(self, x: np.ndarray, node: Node | None) -> Node | None:
        if node is None or node.value is not None:
            return node

        if x[node.feature_idx] <= node.threshold:
            return self._find_leaf(x, node.left)
        return self._find_leaf(x, node.right)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Calculate accuracy score.

        Args:
            X: Test features
            y: Test labels

        Returns:
            Accuracy (0 to 1)
        """
        y_pred = self.predict(X)
        return float(np.mean(y_pred == y))
