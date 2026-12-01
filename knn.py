"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: knn.py
k-Nearest Neighbours classifier written from scratch.

RESTRICTION (Task 7): this module uses ONLY the Python 3.12 standard library.
No numpy, scipy or scikit-learn is imported here.

Design
------
The class follows the same interface as scikit-learn classifiers
(fit / predict / predict_proba / score / get_params / set_params), so the
SAME training and test data and the SAME evaluation code (cross-validation,
GridSearchCV, confusion matrix, classification report) can be used for
k-NN, the Decision Tree and our third classifier. Only the algorithm is ours;
the surrounding tooling lives in training_and_optimisation.py.

How it predicts one sample
--------------------------
1. Measure the distance from the sample to every stored training sample.
2. Keep the k closest (heapq.nsmallest: O(n log k) instead of sorting all n).
3. Each neighbour votes for its label: 1 vote each ('uniform') or
   1/distance ('distance'), so closer neighbours count for more.
4. The label with most votes wins. Ties are broken deterministically by the
   tied label whose neighbour is closest to the sample.

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   01/12/2026
"""

import heapq
import math


# -----------------------------------------------------------------------
# Distance functions: each takes two equal-length lists of floats
# -----------------------------------------------------------------------
def euclidean(a, b):
    """Straight-line distance: sqrt(sum((a_i - b_i)^2)).
    math.dist is part of the standard library (C implementation, so fast)."""
    return math.dist(a, b)


def manhattan(a, b):
    """City-block distance: sum(|a_i - b_i|). Less affected by a single
    landmark that is far off (e.g. one badly-detected fingertip)."""
    return float(sum(abs(x - y) for x, y in zip(a, b)))


DISTANCES = {"euclidean": euclidean, "manhattan": manhattan}


def _to_rows(X):
    """Convert the input to a list of lists of floats.
    Works for lists of lists AND numpy arrays / pandas .values (they are
    iterable), without importing numpy - so all classifiers can be given
    exactly the same data object."""
    return [[float(v) for v in row] for row in X]


class KNN:
    """k-Nearest Neighbours classifier (pure Python)."""

    # -------------------------------------------------------------------
    # Set-up. Hyperparameters are only stored here (no work is done), which
    # is what lets cross-validation tools copy the model with new settings.
    # -------------------------------------------------------------------
    def __init__(self, k=5, metric="euclidean", weights="uniform"):
        self.k = k                  # number of neighbours that vote
        self.metric = metric        # 'euclidean' or 'manhattan'
        self.weights = weights      # 'uniform' or 'distance'

    def __repr__(self):
        return f"KNN(k={self.k}, metric={self.metric!r}, weights={self.weights!r})"

    # -------------------------------------------------------------------
    # Hyperparameter access (same names/behaviour as scikit-learn)
    # -------------------------------------------------------------------
    def get_params(self, deep=True):
        """Return the hyperparameters as a dict."""
        return {"k": self.k, "metric": self.metric, "weights": self.weights}

    def set_params(self, **params):
        """Change hyperparameters, e.g. model.set_params(k=7). Returns self."""
        for name, value in params.items():
            if name not in self.get_params():
                raise ValueError(f"Unknown hyperparameter {name!r}")
            setattr(self, name, value)
        return self

    def _check_params(self):
        """Fail early with a clear message if a hyperparameter is invalid."""
        if not isinstance(self.k, int) or self.k < 1:
            raise ValueError(f"k must be a positive integer, got {self.k!r}")
        if self.metric not in DISTANCES:
            raise ValueError(f"metric must be one of {list(DISTANCES)}, got {self.metric!r}")
        if self.weights not in ("uniform", "distance"):
            raise ValueError(f"weights must be 'uniform' or 'distance', got {self.weights!r}")

    # -------------------------------------------------------------------
    # Training: k-NN is a 'lazy learner' - it just remembers the data
    # -------------------------------------------------------------------
    def fit(self, X, y):
        """Store the training samples and their labels. Returns self."""
        self._check_params()
        self.X_train_ = _to_rows(X)
        self.y_train_ = list(y)
        if len(self.X_train_) != len(self.y_train_):
            raise ValueError("X and y must have the same number of samples")
        if self.k > len(self.X_train_):
            raise ValueError(f"k={self.k} is larger than the {len(self.X_train_)} training samples")
        # Sorted list of all labels - fixes the column order of predict_proba
        self.classes_ = sorted(set(self.y_train_))
        self._distance = DISTANCES[self.metric]
        return self

    # -------------------------------------------------------------------
    # Core of the algorithm
    # -------------------------------------------------------------------
    def _neighbours(self, sample):
        """Return the k nearest training samples as (distance, index) pairs,
        closest first. Equal distances are ordered by index, so results are
        always reproducible."""
        distances = ((self._distance(sample, row), i) for i, row in enumerate(self.X_train_))
        return heapq.nsmallest(self.k, distances)

    def _votes(self, neighbours):
        """Count the (possibly weighted) votes for each label.
        Returns a dict {label: total vote}."""
        votes = {}
        if self.weights == "distance":
            # A neighbour at distance 0 is an exact copy of the sample:
            # let only exact copies vote (1/0 would be infinite).
            exact = [(d, i) for d, i in neighbours if d == 0.0]
            if exact:
                for _, i in exact:
                    votes[self.y_train_[i]] = votes.get(self.y_train_[i], 0.0) + 1.0
                return votes
            for d, i in neighbours:
                votes[self.y_train_[i]] = votes.get(self.y_train_[i], 0.0) + 1.0 / d
        else:
            for _, i in neighbours:
                votes[self.y_train_[i]] = votes.get(self.y_train_[i], 0.0) + 1.0
        return votes

    def _predict_one(self, sample):
        """Predict the label of one sample (a list of floats)."""
        neighbours = self._neighbours(sample)
        votes = self._votes(neighbours)
        best = max(votes.values())
        tied = {label for label, v in votes.items() if v == best}
        # Tie-break: neighbours are sorted closest first, so the first one
        # whose label is among the tied labels decides.
        for _, i in neighbours:
            if self.y_train_[i] in tied:
                return self.y_train_[i]

    # -------------------------------------------------------------------
    # Public prediction methods
    # -------------------------------------------------------------------
    def predict(self, X):
        """Predict a label for every row of X. Returns a list."""
        self._check_fitted()
        return [self._predict_one(row) for row in _to_rows(X)]

    def predict_proba(self, X):
        """For every row, return the share of the vote each class received,
        in the order of self.classes_ (each row sums to 1).
        Needed for metrics such as ROC AUC."""
        self._check_fitted()
        result = []
        for row in _to_rows(X):
            votes = self._votes(self._neighbours(row))
            total = sum(votes.values())
            result.append([votes.get(c, 0.0) / total for c in self.classes_])
        return result

    def score(self, X, y):
        """Accuracy: fraction of samples predicted correctly."""
        y = list(y)
        predictions = self.predict(X)
        return sum(p == t for p, t in zip(predictions, y)) / len(y)

    def _check_fitted(self):
        if not hasattr(self, "X_train_"):
            raise RuntimeError("Call fit() before predict()")


# -----------------------------------------------------------------------
# tester(): checks on small hand-made data where the right answer is known
# -----------------------------------------------------------------------
def tester():
    print("--- knn.py tester ---")

    # Two clear groups: 'A' near (0, 0), 'B' near (10, 10)
    X = [[0, 0], [1, 0], [0, 1], [1, 1],
         [10, 10], [11, 10], [10, 11], [11, 11]]
    y = ["A", "A", "A", "A", "B", "B", "B", "B"]

    model = KNN(k=3).fit(X, y)
    print(model)
    print("Predict [0.5, 0.5] (expected A):", model.predict([[0.5, 0.5]])[0])
    print("Predict [10.5, 10.2] (expected B):", model.predict([[10.5, 10.2]])[0])
    print("Accuracy on training data (expected 1.0):", model.score(X, y))

    # Distance functions
    print("Euclidean (0,0)-(3,4) (expected 5.0):", euclidean([0, 0], [3, 4]))
    print("Manhattan (0,0)-(3,4) (expected 7.0):", manhattan([0, 0], [3, 4]))

    # k matters: one 'B' sits inside the 'A' group (a noisy sample)
    X2 = [[0, 0], [0, 2], [2, 0], [1, 1.2]]
    y2 = ["A", "A", "A", "B"]
    print("k=1 next to the noisy point (expected B):", KNN(k=1).fit(X2, y2).predict([[1, 1]])[0])
    print("k=3 outvotes the noise (expected A):", KNN(k=3).fit(X2, y2).predict([[1, 1]])[0])

    # Distance weighting: 1 very close 'B' vs 2 far 'A's
    X3 = [[0.1, 0], [5, 0], [0, 5]]
    y3 = ["B", "A", "A"]
    print("uniform k=3 (expected A):", KNN(k=3).fit(X3, y3).predict([[0, 0]])[0])
    print("distance-weighted k=3 (expected B):",
          KNN(k=3, weights="distance").fit(X3, y3).predict([[0, 0]])[0])

    # Exact copy of a training sample with distance weighting (no division by zero)
    print("Exact match, distance-weighted (expected B):",
          KNN(k=3, weights="distance").fit(X3, y3).predict([[0.1, 0]])[0])

    # Tie-break: k=2, one vote each -> the closer neighbour's label wins
    X4 = [[1, 0], [3, 0]]
    y4 = ["C", "D"]
    print("Tie broken by nearest neighbour (expected C):", KNN(k=2).fit(X4, y4).predict([[0, 0]])[0])

    # Probabilities follow classes_ order and sum to 1
    # k=5 around [0.5, 0.5]: the 4 A points + the nearest B point
    proba = KNN(k=5).fit(X, y).predict_proba([[0.5, 0.5]])[0]
    print("classes_:", model.classes_, "proba for [0.5,0.5] (expected [0.8, 0.2]):", proba)

    # get_params / set_params (needed by cross-validation tools)
    m = KNN()
    m.set_params(k=7, metric="manhattan")
    print("Params after set_params (expected k=7, manhattan):", m.get_params())

    # Invalid settings are rejected with a clear message
    for bad in [dict(k=0), dict(metric="cosine"), dict(weights="heavy")]:
        try:
            KNN(**bad).fit(X, y)
            print("ERROR: accepted", bad)
        except ValueError as e:
            print("Rejected as expected:", e)


if __name__ == "__main__":
    tester()