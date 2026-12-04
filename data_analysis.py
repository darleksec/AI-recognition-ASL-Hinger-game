"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: data_analysis.py
Task 6: data analysis, cleaning and feature engineering - the evidence.

The cleaning and feature steps themselves are in preprocessing.py (so training and
the game share them). This file describes the data and shows why each step was chosen:
    1. Data analysis: rows per student and letter, noise, duplicates, feature ranges
    2. Outliers: how many there are in the training set and which images they are
    3. Feature engineering: 5-fold CV accuracy of each feature set (default settings),
       Decision Tree feature importance and PCA explained variance

Only the training students are used for the comparisons, the test student stays unseen.

Usage:
    python data_analysis.py         (results are saved in results/task6/)

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   04/12/2026
"""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')           #Saves the plots straight to files, no window is opened
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn.tree as tree
from sklearn.decomposition import PCA

from preprocessing import FEATURE_COLS, FEATURE_NAMES, prepare, normalise, make_features, find_outliers
from training_and_optimisation import (DATA_FILE, TEST_STUDENT, SEED, DEFAULTS, COLOURS,
                                       make_classifier, make_folds, cross_validate, style_axes)

warnings.filterwarnings('ignore', message='.*encountered in matmul', category=RuntimeWarning)

OUT = Path('results') / 'task6'


# -----------------------------------------------------------------------
# Task 6.4: Data analysis - describing the raw data
# -----------------------------------------------------------------------

#Counts of everything the cleaning step removes, and images per student
def describe(data, lines):
    detected = data[data['detected'] == 1]
    lines.append(f"Images in {DATA_FILE}: {len(data)}")
    lines.append(f"Images per student: {data.groupby('student_id').size().to_dict()}")
    lines.append(f"Noise - no hand found by MediaPipe (all 63 values are 0): {int((data['detected'] == 0).sum())}")
    lines.append(f"Duplicates - identical 63 values: {int(detected.duplicated(subset=FEATURE_COLS).sum())}")
    letters = data['label'].astype(str).str.strip().str.upper()
    lines.append(f"Labels that are not one letter A-Z: {int((~letters.str.fullmatch('[A-Z]')).sum())}")
    counts = detected['label'].value_counts().sort_index()
    lines.append(f"Images per letter (hand found): min {counts.min()} ({counts.idxmin()}), "
                 f"max {counts.max()} ({counts.idxmax()}), mean {counts.mean():.1f}")

    #Class distribution: images per letter, split by student
    table = detected.groupby(['label', 'student_id']).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 4))
    bottom = np.zeros(len(table))
    for i, student in enumerate(table.columns):
        ax.bar(table.index, table[student], bottom=bottom, color=COLOURS[i], label=student,
               edgecolor='white', linewidth=1)
        bottom += table[student].values
    ax.set_xlabel('ASL letter')
    ax.set_ylabel('number of images')
    ax.set_title('Class distribution of the raw data (images where a hand was found), by student')
    ax.legend(frameon=False, title='student', loc='upper left', bbox_to_anchor=(1.0, 1.0))
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'class_distribution_by_student.png', dpi=150)
    plt.close(fig)

#Range of values of x, y and z before and after normalise()
#Before: x and y are fractions of the image (0-1) and depend on where the hand is.
#After: the wrist is at 0 and the hand has size 1, so x and y describe only the hand shape
def feature_ranges(data, lines):
    detected = data[data['detected'] == 1]
    raw = detected[FEATURE_COLS].to_numpy()
    moved = np.array([[c for point in normalise(list(row)) for c in point] for row in raw])
    rows = []
    for name, values in [('raw', raw), ('normalised', moved)]:
        for a, axis in enumerate(['x', 'y', 'z']):
            column = values[:, a::3].ravel()
            rows.append({'data': name, 'axis': axis, 'min': column.min(), 'max': column.max(),
                         'mean': column.mean(), 'std': column.std()})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(OUT / 'feature_ranges.csv', index=False)
    lines.append("\nFeature ranges (all 21 landmarks together):\n" + table.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, values) in zip(axes, [('raw MediaPipe values', raw), ('after normalise()', moved)]):
        ax.boxplot([values[:, a::3].ravel() for a in range(3)], tick_labels=['x', 'y', 'z'], showfliers=False)
        ax.set_title(name)
        style_axes(ax)
    axes[0].set_ylabel('value')
    fig.suptitle('Feature ranges before and after moving the wrist to 0 and scaling the hand to size 1')
    fig.tight_layout()
    fig.savefig(OUT / 'feature_ranges.png', dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------
# Task 6.5: Feature engineering - comparing feature sets with 5-fold CV
# -----------------------------------------------------------------------

#Builds each feature set that was tried, from the raw values of the training students
def feature_sets(raw):
    xy_columns = [i for i in range(3, 63) if i % 3 != 2]    #no wrist, no z
    normalised = np.array([[c for point in normalise(list(row)) for c in point] for row in raw])
    return {
        'raw (63)': raw,
        'normalised x,y,z (63)': normalised,
        'normalised x,y (40)': normalised[:, xy_columns],
        'final: x,y + 12 distances (52)': np.array([make_features(list(row)) for row in raw]),
    }

#5-fold CV accuracy of every classifier (default settings) on every feature set
def compare_feature_sets(train, lines):
    raw = train[FEATURE_COLS].to_numpy()
    y = train['label'].to_numpy()
    folds = make_folds(y)
    rows = []
    for set_name, X in feature_sets(raw).items():
        row = {'features': set_name}
        for name in ['kNN', 'DecisionTree', 'MLP']:
            row[name] = round(cross_validate(name, DEFAULTS[name], X, y, folds)['accuracy'], 4)
        print(f"   {row}")
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'feature_set_comparison.csv', index=False)
    lines.append("\nFeature sets, mean 5-fold CV accuracy with default settings (training students only):\n"
                 + table.to_string(index=False))

    x = np.arange(len(table))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, name in enumerate(['kNN', 'DecisionTree', 'MLP']):
        bars = ax.bar(x + (i - 1) * width, table[name], width - 0.02, color=COLOURS[i], label=name)
        ax.bar_label(bars, fmt='%.3f', fontsize=7, padding=2)
    ax.set_xticks(x, table['features'])
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel('mean 5-fold CV accuracy')
    ax.set_title('Effect of preprocessing and feature engineering (default hyperparameters)')
    ax.legend(frameon=False, loc='upper left')
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'feature_set_comparison.png', dpi=150)
    plt.close(fig)

#Decision Tree feature importance: how much each feature reduces the Gini impurity in the tree
def feature_importance(X, y, lines):
    model = tree.DecisionTreeClassifier(random_state=SEED).fit(X, y)
    importance = pd.Series(model.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False)
    importance.round(4).to_csv(OUT / 'feature_importance.csv', header=['importance'])
    engineered = importance[[n for n in FEATURE_NAMES if '-' in n]].sum()
    lines.append(f"\nDecision Tree feature importance: the 12 engineered distances give {engineered:.0%} "
                 f"of the total importance (they are 12 of the 52 features).")
    lines.append("Top 10: " + ", ".join(f"{n} {v:.3f}" for n, v in importance.head(10).items()))

    top = importance.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    colours = [COLOURS[1] if '-' in n else COLOURS[0] for n in top.index]
    ax.barh(top.index, top.values, color=colours)
    ax.set_xlabel('Decision Tree feature importance (Gini)')
    ax.set_title('15 most important features (orange = engineered distance)')
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'feature_importance.png', dpi=150)
    plt.close(fig)

#PCA: how many components are needed to keep most of the variance (dimensionality reduction)
def pca_analysis(X, y, lines):
    pca = PCA().fit(X)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    needed = {q: int(np.searchsorted(cumulative, q) + 1) for q in (0.90, 0.95, 0.99)}
    lines.append(f"\nPCA on the 52 features: components needed for 90% / 95% / 99% of the variance: "
                 f"{needed[0.90]} / {needed[0.95]} / {needed[0.99]}")

    #CV accuracy of kNN when the data is reduced to fewer components
    #PCA is fitted on the 4 training folds only, so the validation fold is never seen
    folds = make_folds(y)
    rows = []
    for components in [5, 10, 20, 30, X.shape[1]]:
        total = 0.0
        for f in range(len(folds)):
            val = folds[f]
            fit = [i for other in range(len(folds)) if other != f for i in folds[other]]
            reducer = PCA(components).fit(X[fit])
            model = make_classifier('kNN', DEFAULTS['kNN']).fit(reducer.transform(X[fit]), y[fit])
            total += np.mean(np.array(model.predict(reducer.transform(X[val]))) == y[val])
        rows.append({'components': components, 'kNN_cv_accuracy': round(total / len(folds), 4)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'pca_knn.csv', index=False)
    lines.append("kNN 5-fold CV accuracy after PCA:\n" + table.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(cumulative) + 1), cumulative, marker='o', markersize=3, color=COLOURS[0])
    ax.axhline(0.95, color=COLOURS[1], linestyle='--', linewidth=1, label='95% of the variance')
    ax.set_xlabel('number of principal components')
    ax.set_ylabel('cumulative explained variance')
    ax.set_title('PCA of the 52 features (training students)')
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'pca_explained_variance.png', dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    data = pd.read_csv(DATA_FILE, dtype={'student_id': str})

    print("Data analysis...")
    describe(data, lines)
    feature_ranges(data, lines)

    #From here on only the training students are used
    X, y, students = prepare(data)
    X, y, students = np.array(X), np.array(y), np.array(students)
    train_mask = students != TEST_STUDENT
    X_train, y_train = X[train_mask], y[train_mask]

    print("Outliers...")
    keep = find_outliers(X_train.tolist(), y_train.tolist())
    cleaned = data[data['detected'] == 1].copy()
    cleaned['label'] = cleaned['label'].astype(str).str.strip().str.upper()
    cleaned = cleaned[cleaned['label'].str.fullmatch('[A-Z]')].drop_duplicates(subset=FEATURE_COLS)
    train_rows = cleaned[cleaned['student_id'] != TEST_STUDENT]
    outliers = train_rows[[not k for k in keep]]
    lines.append(f"\nOutliers in the training set (a feature more than 5 standard deviations from "
                 f"the mean of its letter): {len(outliers)} -> removed from the training set")
    for _, row in outliers.iterrows():
        lines.append(f"   {row['filename']} (label {row['label']})")

    print("Comparing feature sets with 5-fold CV (takes a few minutes)...")
    compare_feature_sets(train_rows, lines)

    print("Feature importance and PCA...")
    feature_importance(X_train, y_train, lines)
    pca_analysis(X_train, y_train, lines)

    (OUT / 'summary.txt').write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved to {OUT}/")


#This runs main() only when the file is run directly not when it's imported
if __name__ == '__main__':
    main()
