"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: training_and_optimisation.py  (Task 7, plus the feature-set
comparison used as evidence for Task 6)

Pipeline
--------
1. Load landmarks_raw.csv, drop no-hand rows and duplicates.
2. Task 6 evidence: compare feature sets (raw / normalised / engineered),
   with and without standardisation, using default k-NN and 5-fold CV.
3. Split by PERSON: one team member's images are the test set.
4. For each classifier (our k-NN, Decision Tree, MLP):
     a) baseline = default hyperparameters, 5-fold CV on the training set
     b) grid search over >= 2 hyperparameters, 5-fold CV on the training set
     c) refit the best configuration on the whole training set
     d) save it (joblib)
     e) evaluate ONCE on the held-out person
5. Plots and tables into results/, models into models/.

Run:   python training_and_optimisation.py --data landmarks_raw.csv
       python training_and_optimisation.py --quick     (small grids, for testing)

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   02/12/2026
"""

import argparse
import json
import os
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")                     # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             make_scorer, precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, GroupKFold, StratifiedKFold,
                                     cross_validate)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import preprocessing as pp
from knn_sklearn_adapter import SklearnKNN

SEED = 26
RESULTS, MODELS = "results", "models"

# Metrics (Task 7a). Accuracy is easy to explain and our classes are
# (almost) balanced. Macro-averaged precision/recall/F1 give every letter
# equal weight, so one letter that is always wrong (e.g. M vs N) shows up
# instead of being hidden by 25 good letters. Macro-F1 picks the best model.
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, average="macro", zero_division=0),
    "recall": make_scorer(recall_score, average="macro", zero_division=0),
    "f1": make_scorer(f1_score, average="macro", zero_division=0),
}
SELECT_BY = "f1"


# -----------------------------------------------------------------------
# The three classifiers and the hyperparameters we tune (Task 7b)
# -----------------------------------------------------------------------
def classifier_specs(quick=False):
    """Each entry: a Pipeline with DEFAULT hyperparameters (the baseline)
    and the grid of values to try. Standardisation is inside the pipeline
    so, during cross-validation, it is fitted on the training folds only."""
    specs = {
        # Distance-based: features with a bigger spread would dominate the
        # distance, so features are standardised first.
        "kNN": {
            "pipe": Pipeline([("scale", StandardScaler()), ("clf", SklearnKNN())]),
            "grid": {"clf__k": [1, 3, 5, 7, 9, 11, 15, 21],
                     "clf__metric": ["euclidean", "manhattan"],
                     "clf__weights": ["uniform", "distance"]},
            "plot": ("clf__k", "clf__weights"),
        },
        # Rule-based: splits on one feature at a time, so scaling has no
        # effect and is left out.
        "Decision Tree": {
            "pipe": Pipeline([("clf", DecisionTreeClassifier(random_state=SEED))]),
            "grid": {"clf__criterion": ["gini", "entropy"],
                     "clf__max_depth": [None, 5, 10, 15, 20, 30],
                     "clf__min_samples_leaf": [1, 2, 4, 8]},
            "plot": ("clf__max_depth", "clf__criterion"),
        },
        # Neural network (MLP lab). Gradient descent needs standardised inputs.
        "MLP": {
            "pipe": Pipeline([("scale", StandardScaler()),
                              ("clf", MLPClassifier(random_state=SEED))]),
            "grid": {"clf__hidden_layer_sizes": [(32,), (64,), (128,), (128, 64)],
                     "clf__alpha": [1e-4, 1e-3, 1e-2],
                     "clf__activation": ["relu", "tanh"],
                     "clf__max_iter": [1000]},
            "plot": ("clf__hidden_layer_sizes", "clf__alpha"),
        },
    }
    if quick:                                  # tiny grids to test the script fast
        specs["kNN"]["grid"] = {"clf__k": [1, 5], "clf__weights": ["uniform", "distance"]}
        specs["Decision Tree"]["grid"] = {"clf__criterion": ["gini", "entropy"],
                                          "clf__max_depth": [None, 10]}
        specs["MLP"]["grid"] = {"clf__hidden_layer_sizes": [(64,)],
                                "clf__alpha": [1e-4, 1e-2], "clf__max_iter": [1000]}
    return specs


# -----------------------------------------------------------------------
# Splitting
# -----------------------------------------------------------------------
def person_split(df, test_person=None):
    """Hold out every image of ONE person as the test set (Task 7 split).

    Justification: the game will be played by hands the model has not seen.
    A random split would put near-identical photos of the same person in
    both training and test sets and give an over-optimistic score."""
    people = sorted(df["student_id"].unique())
    test_person = str(test_person) if test_person else people[-1]
    if test_person not in people:
        raise ValueError(f"{test_person} not in {people}")
    is_test = df["student_id"] == test_person
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True), test_person


def cv_folds():
    """5-fold stratified CV (every fold has every letter in the same proportion)."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


# -----------------------------------------------------------------------
# Task 6 evidence: which feature set?
# -----------------------------------------------------------------------
def compare_feature_sets(train_df):
    """Default k-NN, 5-fold CV, for each feature set with/without scaling.
    Also a person-wise CV (train on the other people, test on one), which
    shows how well each feature set generalises to an unseen hand."""
    rows = []
    groups = train_df["student_id"]
    n_people = groups.nunique()
    for fs in pp.FEATURE_SETS:
        X, y, g = pp.make_xy(train_df, fs)
        for scaled in (False, True):
            steps = ([("scale", StandardScaler())] if scaled else []) + [("clf", SklearnKNN())]
            pipe = Pipeline(steps)
            r = cross_validate(pipe, X, y, cv=cv_folds(), scoring=SCORING, n_jobs=-1)
            row = {"feature_set": fs, "standardised": scaled, "n_features": len(X[0]),
                   "cv5_accuracy": r["test_accuracy"].mean(), "cv5_f1": r["test_f1"].mean()}
            if n_people >= 2:
                r2 = cross_validate(pipe, X, y, groups=g, cv=GroupKFold(n_splits=n_people),
                                    scoring=SCORING, n_jobs=-1)
                row["by_person_f1"] = r2["test_f1"].mean()
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(f"{RESULTS}/feature_set_comparison.csv", index=False)
    print("\n=== Task 6: feature sets (default k-NN) ===")
    print(table.round(3).to_string(index=False))
    return table


# -----------------------------------------------------------------------
# Task 7 for one classifier
# -----------------------------------------------------------------------
def tune_and_evaluate(name, spec, X_tr, y_tr, X_te, y_te, groups_tr):
    """Baseline CV -> grid search CV -> refit on all training data ->
    save -> test once. Returns one summary row."""
    print(f"\n=== {name} ===")
    t0 = time.time()

    # (c) baseline: default hyperparameters
    base = cross_validate(spec["pipe"], X_tr, y_tr, cv=cv_folds(), scoring=SCORING, n_jobs=-1)

    # (b) tuning: every combination in the grid, 5-fold CV each.
    # refit=SELECT_BY -> (d) the best one is retrained on the WHOLE training set.
    search = GridSearchCV(spec["pipe"], spec["grid"], cv=cv_folds(), scoring=SCORING,
                          refit=SELECT_BY, n_jobs=-1)
    search.fit(X_tr, y_tr)
    best = search.best_estimator_
    res = pd.DataFrame(search.cv_results_)
    res.to_csv(f"{RESULTS}/cv_results_{slug(name)}.csv", index=False)
    plot_hyperparameters(name, res, *spec["plot"])

    # Robustness check: the best configuration, trained on all-but-one
    # person and tested on that person (not used to choose anything).
    by_person = cross_validate(best, X_tr, y_tr, groups=groups_tr,
                               cv=GroupKFold(n_splits=len(set(groups_tr))),
                               scoring=SCORING, n_jobs=-1)

    # (d) performance of the retrained model on the whole training set
    train_pred = best.predict(X_tr)
    # (e) save
    joblib.dump(best, f"{MODELS}/{slug(name)}.joblib")
    # (f) the held-out person - the only time the test set is used
    test_pred = best.predict(X_te)
    plot_confusion(name, y_te, test_pred)

    i = search.best_index_
    row = {
        "classifier": name,
        "default_cv_acc": base["test_accuracy"].mean(),
        "default_cv_f1": base["test_f1"].mean(),
        "default_cv_f1_std": base["test_f1"].std(),
        "best_cv_acc": res.loc[i, "mean_test_accuracy"],
        "best_cv_f1": res.loc[i, "mean_test_f1"],
        "best_cv_f1_std": res.loc[i, "std_test_f1"],
        "by_person_cv_f1": by_person["test_f1"].mean(),
        "train_acc": accuracy_score(y_tr, train_pred),
        "train_f1": f1_score(y_tr, train_pred, average="macro"),
        "test_acc": accuracy_score(y_te, test_pred),
        "test_f1": f1_score(y_te, test_pred, average="macro", zero_division=0),
        "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
        "seconds": round(time.time() - t0, 1),
    }
    print(f"default CV F1 {row['default_cv_f1']:.3f} -> best CV F1 {row['best_cv_f1']:.3f} "
          f"with {row['best_params']}")
    print(f"by-person CV F1 {row['by_person_cv_f1']:.3f} | train F1 {row['train_f1']:.3f} "
          f"| TEST F1 {row['test_f1']:.3f} | {row['seconds']}s")
    return row, best


# -----------------------------------------------------------------------
# Visuals (Task 7g)
# -----------------------------------------------------------------------
def slug(name):
    """'Decision Tree' -> 'decision_tree' (for file names)."""
    return name.lower().replace(" ", "_")


def plot_class_distribution(y_tr, y_te):
    """Images per letter in the training and test sets."""
    letters = sorted(set(y_tr) | set(y_te))
    tr = pd.Series(y_tr).value_counts().reindex(letters, fill_value=0)
    te = pd.Series(y_te).value_counts().reindex(letters, fill_value=0)
    ax = pd.DataFrame({"train": tr, "test": te}).plot.bar(stacked=True, figsize=(11, 4))
    ax.set(title="Images per letter (after removing no-hand images)",
           xlabel="Letter", ylabel="Images")
    plt.tight_layout()
    plt.savefig(f"{RESULTS}/class_distribution.png", dpi=150)
    plt.close()


def plot_hyperparameters(name, res, x_param, line_param):
    """Mean CV macro-F1 against one hyperparameter, one line per value of a
    second one. Other hyperparameters are set to their best value."""
    if f"param_{x_param}" not in res or f"param_{line_param}" not in res:
        return
    df = res.copy()
    # Turn values into text labels. max_depth=None ('no limit') must become
    # the text "None" - newer pandas would otherwise keep it as missing and
    # silently drop it from the plot.
    label = lambda v: "None" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    for c in (f"param_{x_param}", f"param_{line_param}"):
        df[c] = df[c].map(label).astype(object)
    order = list(dict.fromkeys(df[f"param_{x_param}"]))      # grid order
    best = (df.groupby([f"param_{line_param}", f"param_{x_param}"])["mean_test_f1"]
              .max().unstack(0).reindex(order))
    ax = best.reset_index(drop=True).plot(marker="o", figsize=(7, 4))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set(title=f"{name}: 5-fold CV macro-F1", xlabel=x_param.replace("clf__", ""),
           ylabel="mean CV macro-F1")
    ax.legend(title=line_param.replace("clf__", ""))
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULTS}/hyperparameters_{slug(name)}.png", dpi=150)
    plt.close()


def plot_confusion(name, y_true, y_pred):
    """26x26 confusion matrix on the held-out person."""
    fig, ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False,
                                            labels=sorted(set(y_true) | set(y_pred)))
    ax.set_title(f"{name}: confusion matrix on the held-out person")
    plt.tight_layout()
    plt.savefig(f"{RESULTS}/confusion_{slug(name)}.png", dpi=150)
    plt.close()


def plot_comparison(summary):
    """Default vs tuned CV, by-person CV and test macro-F1 per classifier."""
    cols = ["default_cv_f1", "best_cv_f1", "by_person_cv_f1", "test_f1"]
    ax = summary.set_index("classifier")[cols].plot.bar(figsize=(9, 4), rot=0)
    ax.set(title="Macro-F1 by classifier", ylabel="macro-F1", ylim=(0, 1.05))
    ax.legend(["default (5-fold CV)", "tuned (5-fold CV)", "tuned (by-person CV)",
               "tuned (test person)"], loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{RESULTS}/classifier_comparison.png", dpi=150)
    plt.close()


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Task 7: train and tune classifiers")
    ap.add_argument("--data", default="landmarks_raw.csv")
    ap.add_argument("--features", default="engineered", choices=pp.FEATURE_SETS)
    ap.add_argument("--test-person", default=None, help="student id to hold out")
    ap.add_argument("--quick", action="store_true", help="small grids (testing only)")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(MODELS, exist_ok=True)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)   # default MLP baseline

    df, clean_report = pp.load_clean(args.data)
    print("Cleaning:", clean_report)

    train_df, test_df, test_person = person_split(df, args.test_person)
    print(f"Train: {len(train_df)} images from {sorted(train_df.student_id.unique())} | "
          f"Test: {len(test_df)} images from person {test_person}")

    compare_feature_sets(train_df)

    X_tr, y_tr, g_tr = pp.make_xy(train_df, args.features)
    X_te, y_te, _ = pp.make_xy(test_df, args.features)
    plot_class_distribution(y_tr, y_te)

    rows = []
    for name, spec in classifier_specs(args.quick).items():
        row, _ = tune_and_evaluate(name, spec, X_tr, y_tr, X_te, y_te, g_tr)
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(f"{RESULTS}/summary.csv", index=False)
    plot_comparison(summary)
    print("\n=== Summary ===")
    print(summary.drop(columns=["best_params"]).round(3).to_string(index=False))

    # Best overall = highest tuned CV macro-F1. NOT the test score: choosing
    # with the test set would make the test score optimistic.
    winner = summary.loc[summary["best_cv_f1"].idxmax(), "classifier"]
    joblib.dump(joblib.load(f"{MODELS}/{slug(winner)}.joblib"), f"{MODELS}/best_model.joblib")
    with open(f"{MODELS}/best_model.json", "w") as f:
        json.dump({"classifier": winner, "feature_set": args.features,
                   "test_person": test_person}, f, indent=2)
    print(f"\nBest classifier (by tuned CV macro-F1): {winner} -> models/best_model.joblib")


if __name__ == "__main__":
    main()
