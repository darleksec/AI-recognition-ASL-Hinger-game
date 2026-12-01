"""
training_and_optimisation.py - Task 7 PROTOTYPE: train, tune and compare classifiers.

Pipeline (steps a-h of Task 7):
  1. Load landmarks_raw.csv, clean + normalise (preprocessing.py).
  2. Split by PERSON: one group member's images form the test set, the other
     members' images the training set (tests generalisation to an unseen hand).
  3. For each classifier (our k-NN, Decision Tree, Random Forest):
       - 5-fold stratified CV with DEFAULT hyperparameters  (baseline)
       - GridSearchCV over >= 2 hyperparameters, 5-fold CV   (tuning)
       - best model is refit on the whole training set       (step d)
       - evaluated on the held-out person                    (step f)
       - saved to models/                                    (step e)
  4. Plots and a summary table in results/              (steps g, h)

Usage:
    python training_and_optimisation.py --data landmarks_raw.csv [--test-student 100312345]

[AI-assisted prototype - to be reviewed/rewritten by the group and declared.]
"""

import argparse
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")                     # save figures to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from knn_adapter import KNN
from preprocessing import prepare

RESULTS = Path("results")
MODELS = Path("models")
SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # CSV is sorted by letter: must shuffle

# Classifier -> (default model, hyperparameter grid to search)
CLASSIFIERS = {
    "kNN": (KNN(), {
        "k": [1, 3, 5, 7, 9, 11, 15],
        "metric": ["euclidean", "manhattan"],
        "weights": ["uniform", "distance"],
    }),
    "DecisionTree": (DecisionTreeClassifier(random_state=SEED), {
        "criterion": ["gini", "entropy"],
        "max_depth": [None, 5, 10, 15, 20],
        "min_samples_leaf": [1, 2, 5],
    }),
    "RandomForest": (RandomForestClassifier(random_state=SEED), {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 10, 20],
        "max_features": ["sqrt", "log2"],
    }),
}


def split_by_person(X, y, groups, test_student):
    """Hold out every image of one student as the test set."""
    train = [i for i, g in enumerate(groups) if g != test_student]
    test = [i for i, g in enumerate(groups) if g == test_student]
    pick = lambda seq, idx: [seq[i] for i in idx]
    return pick(X, train), pick(X, test), pick(y, train), pick(y, test)


def plot_class_distribution(y_train, y_test):
    counts = pd.DataFrame({"train": pd.Series(y_train).value_counts(),
                           "test": pd.Series(y_test).value_counts()}).fillna(0).sort_index()
    counts.plot(kind="bar", stacked=True, figsize=(10, 4))
    plt.title("Images per ASL letter (after removing undetected hands)")
    plt.ylabel("images")
    plt.tight_layout()
    plt.savefig(RESULTS / "class_distribution.png")
    plt.close()


def plot_knn_k(search):
    """Mean CV accuracy against k, one line per metric/weights combination."""
    res = pd.DataFrame(search.cv_results_)
    plt.figure(figsize=(7, 4))
    for (metric, weights), part in res.groupby(["param_metric", "param_weights"]):
        part = part.sort_values("param_k")
        plt.plot(part["param_k"], part["mean_test_score"], marker="o", label=f"{metric}, {weights}")
    plt.xlabel("k (number of neighbours)")
    plt.ylabel("mean 5-fold CV accuracy")
    plt.title("k-NN: effect of k, distance metric and vote weighting")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "knn_k_vs_accuracy.png")
    plt.close()


def plot_confusion(name, y_true, y_pred):
    fig, ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False, xticks_rotation=0)
    ax.set_title(f"{name}: confusion matrix on held-out person")
    plt.tight_layout()
    plt.savefig(RESULTS / f"confusion_{name}.png")
    plt.close()


def plot_comparison(summary):
    df = summary.set_index("classifier")[["cv_default", "cv_tuned", "test_accuracy"]]
    df.plot(kind="bar", figsize=(8, 4), ylim=(0, 1))
    plt.title("Default vs tuned (5-fold CV) and test accuracy")
    plt.ylabel("accuracy")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(RESULTS / "comparison.png")
    plt.close()


def main(data_path, test_student):
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    raw = pd.read_csv(data_path, dtype={"student_id": str})
    X, y, groups = prepare(raw)
    students = sorted(set(groups))
    test_student = test_student or students[-1]
    print(f"{len(raw)} raw rows -> {len(X)} usable rows; students: {students}; test student: {test_student}")

    X_train, X_test, y_train, y_test = split_by_person(X, y, groups, test_student)
    print(f"train: {len(X_train)} rows, test: {len(X_test)} rows")
    plot_class_distribution(y_train, y_test)

    rows = []
    for name, (model, grid) in CLASSIFIERS.items():
        print(f"\n=== {name} ===")
        start = time.perf_counter()

        # (c) baseline: default hyperparameters, 5-fold CV on the training set
        cv_default = cross_val_score(model, X_train, y_train, cv=CV, scoring="accuracy").mean()

        # (b) tune hyperparameters with 5-fold CV; refit=True retrains the best on all training data (d)
        search = GridSearchCV(model, grid, cv=CV, scoring="accuracy", n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        pd.DataFrame(search.cv_results_).to_csv(RESULTS / f"cv_results_{name}.csv", index=False)
        if name == "kNN":
            plot_knn_k(search)

        # (d) performance on the full training set, (f) on the held-out person
        train_acc = accuracy_score(y_train, best.predict(X_train))
        y_pred = best.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        test_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        # (e) save the tuned model
        joblib.dump(best, MODELS / f"{name}.joblib")

        print(f"CV default {cv_default:.3f} | CV tuned {search.best_score_:.3f} | "
              f"train {train_acc:.3f} | test {test_acc:.3f} (macro F1 {test_f1:.3f}) | "
              f"best {search.best_params_} | {time.perf_counter() - start:.0f}s")
        (RESULTS / f"report_{name}.txt").write_text(
            classification_report(y_test, y_pred, zero_division=0))
        plot_confusion(name, y_test, y_pred)

        rows.append({"classifier": name, "cv_default": cv_default, "cv_tuned": search.best_score_,
                     "train_accuracy": train_acc, "test_accuracy": test_acc, "test_macro_f1": test_f1,
                     "best_params": search.best_params_})

    # (h) compare and pick the best overall (by tuned CV score, NOT test score,
    # so the test set stays an unbiased final check)
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    plot_comparison(summary)
    winner = summary.loc[summary["cv_tuned"].idxmax(), "classifier"]
    joblib.dump(joblib.load(MODELS / f"{winner}.joblib"), MODELS / "best_model.joblib")
    print("\n", summary.drop(columns="best_params").round(3).to_string(index=False))
    print(f"\nBest classifier (by tuned CV accuracy): {winner} -> models/best_model.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="landmarks_raw.csv")
    ap.add_argument("--test-student", default=None, help="student_id to hold out (default: last one)")
    args = ap.parse_args()
    main(args.data, args.test_student)