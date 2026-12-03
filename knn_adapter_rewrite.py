"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: knn_sklearn_adapter.py
Lets our from-scratch KNN (knn.py) plug into scikit-learn's tools
(GridSearchCV, cross_validate, Pipeline, joblib) WITHOUT putting any
scikit-learn code inside knn.py.

Why this file exists
--------------------
Since scikit-learn 1.6, GridSearchCV refuses any estimator that does not
inherit from sklearn.base.BaseEstimator (it needs the "__sklearn_tags__"
it provides). knn.py may only use the standard library, so it cannot
inherit from it. This adapter adds the inheritance and nothing else:
all neighbour search, distances and voting still run in knn.KNN.

Why it is a separate file and not inside training_and_optimisation.py:
joblib/pickle store a class by its module name. If the class lived in the
script we run directly, it would be saved as "__main__.SklearnKNN" and
a3_advGame.py could not load the saved model.

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   02/12/2026
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from knn import KNN


class SklearnKNN(ClassifierMixin, BaseEstimator, KNN):
    """Our KNN with scikit-learn's estimator 'paperwork' added.
    BaseEstimator reads the hyperparameters (k, metric, weights) from
    KNN.__init__, so get_params/set_params/clone work automatically."""

    def predict(self, X):
        """Same as KNN.predict, returned as a numpy array for sklearn metrics."""
        return np.asarray(KNN.predict(self, X))

    def predict_proba(self, X):
        """Same as KNN.predict_proba, returned as a numpy array."""
        return np.asarray(KNN.predict_proba(self, X))