import numpy as np

from decision_tree import DecisionTreeClassifier


class TestDecisionTreeClassifier:
    def test_fit_and_predict_binary_classification(self) -> None:
        X = np.array(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [1.0, 1.0],
            ]
        )
        y = np.array([0, 0, 0, 1])

        dt = DecisionTreeClassifier()
        dt.fit(X, y)

        predictions = dt.predict(X)
        assert len(predictions) == len(y)
        assert predictions.dtype == np.int64 or predictions.dtype == np.intp

    def test_fit_and_predict_multiclass(self) -> None:
        X = np.array(
            [
                [0.0, 0.0],
                [0.5, 0.5],
                [1.0, 1.0],
                [1.5, 1.5],
                [2.0, 2.0],
            ]
        )
        y = np.array([0, 1, 1, 2, 2])

        dt = DecisionTreeClassifier()
        dt.fit(X, y)

        predictions = dt.predict(X)
        assert len(predictions) == len(y)

    def test_max_depth_limiting(self) -> None:
        X = np.random.randn(100, 5)
        y = np.random.randint(0, 2, 100)

        dt_unlimited = DecisionTreeClassifier()
        dt_unlimited.fit(X, y)

        dt_limited = DecisionTreeClassifier(max_depth=2)
        dt_limited.fit(X, y)

        assert dt_limited.root is not None
        assert dt_unlimited.root is not None

    def test_min_samples_split(self) -> None:
        X = np.array(
            [
                [0.0, 0.0],
                [0.1, 0.1],
                [1.0, 1.0],
            ]
        )
        y = np.array([0, 0, 1])

        dt = DecisionTreeClassifier(min_samples_split=3)
        dt.fit(X, y)

        predictions = dt.predict(X)
        assert len(predictions) == len(y)

    def test_pure_node(self) -> None:
        X = np.array(
            [
                [0.0, 0.0],
                [0.1, 0.1],
                [0.2, 0.2],
            ]
        )
        y = np.array([0, 0, 0])

        dt = DecisionTreeClassifier()
        dt.fit(X, y)

        predictions = dt.predict(X)
        assert np.all(predictions == 0)

    def test_score(self) -> None:
        X = np.array(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [1.0, 1.0],
            ]
        )
        y = np.array([0, 0, 0, 1])

        dt = DecisionTreeClassifier()
        dt.fit(X, y)

        score = dt.score(X, y)
        assert 0.0 <= score <= 1.0
        assert score > 0.5

    def test_predict_proba(self) -> None:
        X = np.array(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [1.0, 1.0],
            ]
        )
        y = np.array([0, 0, 0, 1])

        dt = DecisionTreeClassifier()
        dt.fit(X, y)

        proba = dt.predict_proba(X)
        assert proba.shape == (len(X), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_single_feature(self) -> None:
        X = np.array([[0.0], [0.5], [1.0], [1.5]])
        y = np.array([0, 0, 1, 1])

        dt = DecisionTreeClassifier()
        dt.fit(X, y)

        predictions = dt.predict(X)
        assert len(predictions) == len(y)

    def test_many_features(self) -> None:
        X = np.random.randn(50, 20)
        y = np.random.randint(0, 2, 50)

        dt = DecisionTreeClassifier()
        dt.fit(X, y)

        predictions = dt.predict(X)
        assert len(predictions) == len(y)

    def test_empty_leaf_handling(self) -> None:
        X = np.array(
            [
                [0.0],
                [1.0],
            ]
        )
        y = np.array([0, 1])

        dt = DecisionTreeClassifier(max_depth=1)
        dt.fit(X, y)

        predictions = dt.predict(X)
        assert len(predictions) == len(y)

    def test_duplicate_features(self) -> None:
        X = np.array(
            [
                [0.0, 0.0],
                [0.5, 0.5],
                [1.0, 1.0],
            ]
        )
        y = np.array([0, 1, 1])

        dt = DecisionTreeClassifier()
        dt.fit(X, y)

        predictions = dt.predict(X)
        assert len(predictions) == len(y)
