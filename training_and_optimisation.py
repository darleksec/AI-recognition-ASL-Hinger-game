"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: training_and_optimisation.py
Task 7: train, tune and compare three supervised classifiers:
    - k-Nearest Neighbours (our own, from knn.py)
    - Decision Tree (sklearn DecisionTreeClassifier)
    - Multi-layer Perceptron neural network (sklearn MLPClassifier)

Usage:
    python training_and_optimisation.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   03/12/2026
"""

import pickle
import random
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')           #Saves the plots straight to files, no window is opened
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import sklearn.metrics as metrics
import sklearn.tree as tree
from sklearn.neural_network import MLPClassifier

from knn import KNN
from preprocessing import prepare, find_outliers

DATA_FILE = 'landmarks_raw.csv'
RESULTS = Path('results')
MODELS = Path('models')

#numpy on macOS prints false 'overflow/divide by zero in matmul' warnings while the MLP trains
#(they also appear on random data and the results are not affected), so they are hidden here
warnings.filterwarnings('ignore', message='.*encountered in matmul', category=RuntimeWarning)

#Constant seed value to control randomness, so every run gives the same results
SEED = 7107

#The student whose images are kept back as the test set (an unseen hand)
TEST_STUDENT = '100487471'

#Number of folds for cross-validation
FOLDS = 5

#Colours for the plots (fixed order, the same classifier always has the same colour)
COLOURS = ['#257de0', '#f47230', '#00b894', '#f2a600']
BLUES = LinearSegmentedColormap.from_list('blues', ['#ffffff', '#84b9f3', '#257de0', '#0e3d7e'])


# -----------------------------------------------------------------------
# Task 7.5: The classifiers, their default settings and the values we try
# -----------------------------------------------------------------------

#Default hyperparameters of each classifier, used as the baseline
#kNN: k=5 and Euclidean distance (the same defaults as sklearn's KNeighborsClassifier)
#Decision Tree: sklearn defaults (gini, no maximum depth, no pruning)
#MLP: sklearn defaults, max_iter raised from 200 to 1000 so the network has time to converge
DEFAULTS = {
    'kNN': {'k': 5, 'metric': 'euclidean'},
    'DecisionTree': {'criterion': 'gini', 'max_depth': None, 'ccp_alpha': 0.0},
    'MLP': {'hidden_layer_sizes': (100,), 'learning_rate_init': 0.001},
}

#Hyperparameter values tried for each classifier (grid search)
GRIDS = {
    #k: small k over-fits (sensitive to noise), large k under-fits. Odd values reduce draws
    #metric: the two distances from the lecture
    'kNN': {'k': [1, 3, 5, 7, 9, 11, 13, 15, 21],
            'metric': ['euclidean', 'manhattan']},
    #criterion: how a split is chosen (Gini index or information gain/entropy)
    #max_depth and ccp_alpha: both stop the tree growing too big and over-fitting
    'DecisionTree': {'criterion': ['gini', 'entropy'],
                     'max_depth': [None, 5, 10, 15, 20],
                     'ccp_alpha': [0.0, 0.001, 0.005, 0.01]},
    #hidden_layer_sizes: number of hidden layers and units (too many can over-fit)
    #learning_rate_init: too high and the loss jumps around, too low and it learns slowly
    #(early_stopping is not tuned because in scikit-learn 1.6 it crashes when the labels are letters)
    'MLP': {'hidden_layer_sizes': [(25,), (50,), (100,), (200,), (100, 50)],
            'learning_rate_init': [0.0001, 0.001, 0.01, 0.1]},
}

#This makes a new, untrained classifier with the given hyperparameters
def make_classifier(name, params):
    if name == 'kNN':
        return KNN(**params)
    if name == 'DecisionTree':
        return tree.DecisionTreeClassifier(random_state=SEED, **params)
    return MLPClassifier(random_state=SEED, max_iter=1000, **params)


# -----------------------------------------------------------------------
# Task 7.6: Loading and splitting the data
# -----------------------------------------------------------------------

#This loads the landmarks, cleans them and makes the engineered features (preprocessing.py, Task 6)
#and returns the features X, the labels y and the student each row came from
def load_data():
    data = pd.read_csv(DATA_FILE, dtype={'student_id': str})
    X, y, students = prepare(data)
    print(f"{len(data)} rows in {DATA_FILE}, {len(X)} usable after cleaning")
    #numpy is only used to store the data so it can be indexed by the folds
    return np.array(X), np.array(y), np.array(students)

#This keeps every image of one student back as the test set and trains on the others
#Splitting by person means the test set is a hand the classifiers have never seen,
#which is what happens in the game, and stops near-identical photos of the same
#person ending up in both the training and the test set
def split_by_person(X, y, students, test_student):
    test = students == test_student
    return X[~test], X[test], y[~test], y[test]


# -----------------------------------------------------------------------
# Task 7.7: Performance metrics
# -----------------------------------------------------------------------

#This works out the performance metrics from the true and predicted labels
#accuracy: fraction of letters predicted correctly (what matters for playing the game)
#precision, recall (sensitivity) and F1 are macro averages: worked out for each letter and
#then averaged, so every letter counts the same even though some have fewer images
def evaluate(y_true, y_pred):
    return {
        'accuracy': metrics.accuracy_score(y_true, y_pred),
        'precision': metrics.precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall': metrics.recall_score(y_true, y_pred, average='macro', zero_division=0),
        'f1': metrics.f1_score(y_true, y_pred, average='macro', zero_division=0),
    }


# -----------------------------------------------------------------------
# Task 7.8: 5-fold cross-validation and grid search on the training set
# -----------------------------------------------------------------------

#This splits the training rows into 5 folds of about the same size
#The rows of each letter are shuffled and then dealt out to the folds one at a time
#(like dealing cards), so every fold gets about the same number of each letter.
#Shuffling matters because the CSV is sorted by letter
def make_folds(y_train):
    rng = random.Random(SEED)
    folds = [[] for _ in range(FOLDS)]
    for letter in sorted(set(y_train)):
        #The row numbers of every image of this letter
        rows = [i for i in range(len(y_train)) if y_train[i] == letter]
        rng.shuffle(rows)
        for position in range(len(rows)):
            folds[position % FOLDS].append(rows[position])
    return folds

#This runs 5-fold cross-validation on the training set for one setting
#Each fold takes a turn as the validation set while the other 4 folds are used to train,
#and the average of each metric over the 5 turns is returned
def cross_validate(name, params, X_train, y_train, folds):
    totals = {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    for f in range(FOLDS):
        val_rows = folds[f]
        train_rows = [i for other in range(FOLDS) if other != f for i in folds[other]]
        #A new classifier is trained for every fold so nothing is remembered from the last one
        model = make_classifier(name, params)
        model.fit(X_train[train_rows], y_train[train_rows])
        y_pred = model.predict(X_train[val_rows])
        scores = evaluate(y_train[val_rows], y_pred)
        for metric in totals:
            totals[metric] += scores[metric]
    #Average of each metric over the 5 folds
    return {metric: totals[metric] / FOLDS for metric in totals}

#This makes a list of every combination of hyperparameter values in the grid
#e.g. {'k': [1, 3], 'metric': ['euclidean', 'manhattan']} gives 4 settings
def all_settings(grid):
    settings = [{}]
    for param, values in grid.items():
        new_settings = []
        for setting in settings:
            for value in values:
                new_setting = dict(setting)
                new_setting[param] = value
                new_settings.append(new_setting)
        settings = new_settings
    return settings

#Grid search: tries every setting in the grid with 5-fold cross-validation and keeps the best
#The best setting is the one with the highest mean CV accuracy
#It returns a table of every setting tried, the best setting and its scores
def grid_search(name, X_train, y_train, folds):
    rows = []
    best_score = -float('inf')
    best_params = None
    best_scores = None
    for params in all_settings(GRIDS[name]):
        scores = cross_validate(name, params, X_train, y_train, folds)
        rows.append({**params, **scores})
        print(f"   {params} -> CV accuracy {scores['accuracy']:.3f}")
        #This keeps the setting with the highest accuracy
        if scores['accuracy'] > best_score:
            best_score = scores['accuracy']
            best_params = params
            best_scores = scores
    return pd.DataFrame(rows), best_params, best_scores

# -----------------------------------------------------------------------
# Task 7.9: Plots and tables
# -----------------------------------------------------------------------

#This gives the plots a plain style with a light grid behind the data
def style_axes(ax):
    ax.grid(axis='y', color='#e5e5e5', linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)

#Bar chart of how many images each letter has in the training and test sets
def plot_class_distribution(y_train, y_test):
    letters = sorted(set(y_train) | set(y_test))
    train_counts = [int((y_train == letter).sum()) for letter in letters]
    test_counts = [int((y_test == letter).sum()) for letter in letters]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(letters, train_counts, color=COLOURS[0], label='training set', edgecolor='white', linewidth=1)
    ax.bar(letters, test_counts, bottom=train_counts, color=COLOURS[1], label='test set', edgecolor='white', linewidth=1)
    ax.set_xlabel('ASL letter')
    ax.set_ylabel('number of images')
    ax.set_title('Class distribution (images per letter after cleaning)')
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(RESULTS / 'class_distribution.png', dpi=150)
    plt.close(fig)

#This turns a hyperparameter value into text so values read back from the CSV match the grid
#(pandas reads 5 back as 5.0 and None back as nan)
def as_text(value):
    if isinstance(value, float) and np.isnan(value):
        return 'None'
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)

#Line plot of CV accuracy against one hyperparameter, one line for each value of another
#hyperparameter, so the effect of each setting can be seen
def plot_tuning(results, x_param, line_param, title, filename, x_label, fixed=None):
    data = results.copy()
    #Keeps only the rows where the other hyperparameters are fixed at one value
    for key, value in (fixed or {}).items():
        data = data[data[key].map(as_text) == as_text(value)]
    data['x'] = data[x_param].map(as_text)
    data['line'] = data[line_param].map(as_text)
    x_order = [as_text(v) for v in GRIDS_ORDER[x_param]]
    fig, ax = plt.subplots(figsize=(7, 4))
    #One line for each value of line_param, in the same order as the grid
    for i, value in enumerate(as_text(v) for v in GRIDS_ORDER[line_param]):
        part = data[data['line'] == value].set_index('x').reindex(x_order)
        ax.plot(x_order, part['accuracy'], marker='o', markersize=6, linewidth=2,
                color=COLOURS[i], label=f"{line_param} = {value}")
    ax.set_xlabel(x_label)
    ax.set_ylabel('mean 5-fold CV accuracy')
    ax.set_title(title)
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(RESULTS / filename, dpi=150)
    plt.close(fig)

#This keeps the x axis in the same order as the grid (not alphabetical)
GRIDS_ORDER = {key: values for grid in GRIDS.values() for key, values in grid.items()}

#Confusion matrix of the tuned classifier on the test set (rows: true letter, columns: predicted)
def plot_confusion(name, y_true, y_pred):
    fig, ax = plt.subplots(figsize=(10, 9))
    metrics.ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, cmap=BLUES, colorbar=False)
    ax.set_title(f"{name}: confusion matrix on the test set (unseen person)")
    fig.tight_layout()
    fig.savefig(RESULTS / f"confusion_{name}.png", dpi=150)
    plt.close(fig)

#Grouped bar chart comparing the classifiers: CV accuracy with default and best settings,
#accuracy on the whole training set and accuracy on the test set
def plot_comparison(summary):
    columns = ['cv_default_accuracy', 'cv_best_accuracy', 'train_accuracy', 'test_accuracy']
    labels = ['5-fold CV, default', '5-fold CV, best', 'whole training set', 'test set']
    x = np.arange(len(summary))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (column, label) in enumerate(zip(columns, labels)):
        bars = ax.bar(x + (i - 1.5) * width, summary[column], width - 0.02, color=COLOURS[i], label=label)
        ax.bar_label(bars, fmt='%.2f', fontsize=7, padding=2)
    ax.set_xticks(x, summary['classifier'])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('accuracy')
    ax.set_title('Default vs best settings: cross-validation, training and test accuracy')
    ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(RESULTS / 'comparison.png', dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------
# Task 7.10: Saving a trained classifier
# -----------------------------------------------------------------------

#This saves a trained classifier to a file with pickle (part of the Python standard library)
#so a3_advGame.py (Task 8) can load it again without having to retrain it
#'wb' means the file is opened for writing in binary
def save_model(model, path):
    with open(path, 'wb') as file:
        pickle.dump(model, file)


# -----------------------------------------------------------------------
# Task 7.11: Training, tuning and evaluating every classifier
# -----------------------------------------------------------------------
def main():
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    X, y, students = load_data()
    X_train, X_test, y_train, y_test = split_by_person(X, y, students, TEST_STUDENT)
    #Task 6: outliers are removed from the training set only, the test set is left as it is
    keep = np.array(find_outliers(X_train.tolist(), y_train.tolist()))
    X_train, y_train = X_train[keep], y_train[keep]
    print(f"Removed {int((~keep).sum())} outliers from the training set")
    print(f"Training set: {len(X_train)} images from 3 students, test set: {len(X_test)} images from student {TEST_STUDENT}")
    plot_class_distribution(y_train, y_test)

    #The same 5 folds are used for every classifier and every setting so the results are a fair comparison
    folds = make_folds(y_train)

    rows = []
    trained = {}
    for name in ['kNN', 'DecisionTree', 'MLP']:
        print(f"\n=== {name} ===")
        start = time.perf_counter()

        #(c) Baseline: 5-fold CV with the default hyperparameters
        cv_default = cross_validate(name, DEFAULTS[name], X_train, y_train, folds)
        print(f"Default {DEFAULTS[name]} -> CV accuracy {cv_default['accuracy']:.3f}")

        #(b) Tune the hyperparameters with 5-fold CV on the training set
        results, best_params, cv_best = grid_search(name, X_train, y_train, folds)
        results.to_csv(RESULTS / f"cv_results_{name}.csv", index=False)
        print(f"Best {best_params} -> CV accuracy {cv_best['accuracy']:.3f}")

        #(d) Retrain the best setting on the whole training set and see how it does on it
        model = make_classifier(name, best_params)
        model.fit(X_train, y_train)
        train_scores = evaluate(y_train, model.predict(X_train))

        #(e) Save the trained classifier for Task 8
        save_model(model, MODELS / f"{name}.pkl")
        trained[name] = model

        #(f) Evaluate the retrained classifier on the test set
        y_pred = model.predict(X_test)
        test_scores = evaluate(y_test, y_pred)
        (RESULTS / f"report_{name}.txt").write_text(
            metrics.classification_report(y_test, y_pred, zero_division=0))
        plot_confusion(name, y_test, y_pred)

        print(f"Whole training set accuracy {train_scores['accuracy']:.3f} | "
              f"test accuracy {test_scores['accuracy']:.3f} (macro F1 {test_scores['f1']:.3f}) | "
              f"{time.perf_counter() - start:.0f}s")

        row = {'classifier': name, 'default_params': str(DEFAULTS[name]), 'best_params': str(best_params)}
        for prefix, scores in [('cv_default', cv_default), ('cv_best', cv_best),
                               ('train', train_scores), ('test', test_scores)]:
            for metric, value in scores.items():
                row[f"{prefix}_{metric}"] = round(float(value), 4)
        rows.append(row)

    #(g) Plots of how each hyperparameter changes the CV accuracy
    plot_tuning(pd.read_csv(RESULTS / 'cv_results_kNN.csv'), 'k', 'metric',
                'kNN: effect of k and the distance metric', 'tuning_kNN.png', 'k (number of neighbours)')
    plot_tuning(pd.read_csv(RESULTS / 'cv_results_DecisionTree.csv'), 'max_depth', 'criterion',
                'Decision Tree: effect of max_depth and criterion (ccp_alpha = 0)',
                'tuning_DecisionTree.png', 'max_depth (None = no limit)', fixed={'ccp_alpha': 0.0})
    plot_tuning(pd.read_csv(RESULTS / 'cv_results_MLP.csv'), 'hidden_layer_sizes', 'learning_rate_init',
                'MLP: effect of hidden units and learning rate',
                'tuning_MLP.png', 'hidden_layer_sizes')

    #(g) and (h) Summary table and comparison of the classifiers
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / 'summary.csv', index=False)
    plot_comparison(summary)
    print("\n", summary[['classifier', 'cv_default_accuracy', 'cv_best_accuracy',
                         'train_accuracy', 'test_accuracy', 'test_f1']].to_string(index=False))

    #(h) The best classifier overall is picked on the tuned CV accuracy, which only uses the
    #training data, so the test set stays an unbiased final check
    best_score = -float('inf')
    winner = None
    for row in rows:
        if row['cv_best_accuracy'] > best_score:
            best_score = row['cv_best_accuracy']
            winner = row['classifier']
    save_model(trained[winner], MODELS / 'best_model.pkl')
    print(f"\nBest classifier (highest tuned CV accuracy): {winner} -> models/best_model.pkl")


#This runs main() only when the file is run directly not when it's imported
if __name__ == '__main__':
    main()
