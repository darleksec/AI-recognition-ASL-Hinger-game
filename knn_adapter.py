"""
knn_adapter.py - lets our pure-Python k-NN (knn.py) run inside scikit-learn's
GridSearchCV / cross_val_score.

Kept in its own module (not knn.py) so that:
  - knn.py stays standard-library only, as Task 7 requires;
  - a saved model can be loaded again by a3_advGame.py (pickle needs the
    class to be importable from a module, not defined in a script's __main__).

[AI-assisted prototype - to be reviewed by the group and declared.]
"""

from sklearn.base import BaseEstimator, ClassifierMixin
from knn import KNN as PureKNN


class KNN(ClassifierMixin, PureKNN, BaseEstimator):
    """Adds scikit-learn's estimator metadata only; all algorithm code is in knn.py."""
    pass