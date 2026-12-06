"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: training_and_optimisation.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   03/12/2026
"""

#This file trains, tunes and compares three classifiers (Task 7):
#   - k-Nearest Neighbours (our own from knn.py, as the brief asks)
#   - Decision Tree (sklearn)
#   - Multi-layer Perceptron neural network (sklearn)
#For each one it gets a baseline with the default settings, tunes two or more hyperparameters
#with 5-fold cross-validation, retrains the best setting, tests it and saves it for the game (Task 8)
#Run: python training_and_optimisation.py (the results go in results/ and the models in models/)

import pickle
import random
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import sklearn.metrics as metrics
import sklearn.tree as tree
from sklearn.neural_network import MLPClassifier

from knn import KNN
from preprocessing import prepare, find_outliers

#These are the files the results and data are saved in
DATA_FILE = 'landmarks_raw.csv'
RESULTS = Path('results')
MODELS = Path('models')

warnings.filterwarnings('ignore', message='.*encountered in matmul', category=RuntimeWarning)

#Fixed seed so the random parts (shuffling, starting weights) give the same results every run
SEED = 7107

#The student id for the group member whose photos the classifier never sees
TEST_STUDENT = '100487471'

#Number of folds for cross-validation
FOLDS = 5

#Colours for the plots -> the same classifier = the same colour
COLOURS = ['#257de0', '#f47230', '#00b894', '#f2a600']
BLUES = LinearSegmentedColormap.from_list('blues', ['#ffffff', '#84b9f3', '#257de0', '#0e3d7e'])


# -----------------------------------------------------------------------
# Task 7.5: The classifiers, their default settings and the values we try
# -----------------------------------------------------------------------

#This sets the default parameters for each classifier to set a baseline for comparison
DEFAULTS = {
    'kNN': {'k': 5, 'metric': 'euclidean'},
    'DecisionTree': {'criterion': 'gini', 'max_depth': None, 'ccp_alpha': 0.0},
    'MLP': {'hidden_layer_sizes': (100,), 'learning_rate_init': 0.001},
}

#This defines the hyperparameter values tested for each classifier using grid search
GRIDS = {
    #If the k value is smaller then it is more sensitive to noise and if the k value is larger it can miss detail
    #The odd k values reduce ties
    'kNN': {'k': [1, 3, 5, 7, 9, 11, 13, 15, 21],
            #metric tests the euclidean and manhattan distances
            'metric': ['euclidean', 'manhattan']},
    #criterion decides how the tree splits the data
    'DecisionTree': {'criterion': ['gini', 'entropy'],
                     #max_depth and ccp_alpha control tree complexity to make sure it doesn't overfit the training data
                     'max_depth': [None, 5, 10, 15, 20],
                     'ccp_alpha': [0.0, 0.001, 0.005, 0.01]},
    #hidden_layer_sizes controls the number of hidden layers and neurons
    #learning_rate_init controls how quickly the model adjusts its weights
    'MLP': {'hidden_layer_sizes': [(25,), (50,), (100,), (200,), (100, 50)],
            'learning_rate_init': [0.0001, 0.001, 0.01, 0.1]},
}

#This creates an untrained classifier using the specified hyperparameters
def make_classifier(name, params):
    if name == 'kNN':
        return KNN(**params)
    if name == 'DecisionTree':
        return tree.DecisionTreeClassifier(random_state=SEED, **params)
    #The MLP has up to 1000 iterations to give it more time to learn
    return MLPClassifier(random_state=SEED, max_iter=1000, **params)


# -----------------------------------------------------------------------
# Task 7.6: Loading and splitting the data
# -----------------------------------------------------------------------

#This loads the raw landmark data and uses prepare to clean it and extract features
def load_data():
    data = pd.read_csv(DATA_FILE, dtype={'student_id': str})
    X, y, students = prepare(data)
    print(f"{len(data)} rows in {DATA_FILE}, {len(X)} usable after cleaning")
    #Returns features, letter labels and student IDs as NumPy arrays so that rows can be easily selected for each fold
    return np.array(X), np.array(y), np.array(students)

#This splits the data by student it uses one student for testing and the rest for training
#It tests how well the classifier recognises unseen hands
def split_by_person(X, y, students, test_student):
    test = students == test_student
    return X[~test], X[test], y[~test], y[test]


# -----------------------------------------------------------------------
# Task 7.7: Performance metrics
# -----------------------------------------------------------------------

#This calculates performance metrics by comparing the actual and predicted letters
def evaluate(y_true, y_pred):
    return {
        #Accuracy measures how many of the predicted letters are correct
        'accuracy': metrics.accuracy_score(y_true, y_pred),
        #Precision measures how many predictions for a letter are correct
        'precision': metrics.precision_score(y_true, y_pred, average='macro', zero_division=0),
        #Recall measures how many actual instances of a letter are correctly identified
        'recall': metrics.recall_score(y_true, y_pred, average='macro', zero_division=0),
        #F1 measures the balance between precision and recall
        #Precision, recall and F1 are averaged across all the letters so that each letter is treated equally
        'f1': metrics.f1_score(y_true, y_pred, average='macro', zero_division=0),
    }


# -----------------------------------------------------------------------
# Task 7.8: 5-fold cross-validation and grid search on the training set
# -----------------------------------------------------------------------

#This splits the training data into 5 folds with a similar distribution of letters
def make_folds(y_train):
    rng = random.Random(SEED)
    folds = [[] for _ in range(FOLDS)]
    for letter in sorted(set(y_train)):
        #This shuffles the rows for each letter to remove ordering bias
        rows = [i for i in range(len(y_train)) if y_train[i] == letter]
        rng.shuffle(rows)
        #This distributes the rows evenly across the 5 folds
        for position in range(len(rows)):
            folds[position % FOLDS].append(rows[position])
    return folds

#This runs 5-fold cross-validation only on the training set
def cross_validate(name, params, X_train, y_train, folds):
    totals = {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    for f in range(FOLDS):
        #It uses one fold for validation and the remaining 4 for training
        val_rows = folds[f]
        train_rows = [i for other in range(FOLDS) if other != f for i in folds[other]]
        #Makes a new classifier for every fold so nothing is remembered from the last one
        model = make_classifier(name, params)

        #This trains the classifier and predicts letters from the validation set
        model.fit(X_train[train_rows], y_train[train_rows])
        y_pred = model.predict(X_train[val_rows])
        #This calculates and stores the performance metrics for each fold
        scores = evaluate(y_train[val_rows], y_pred)
        for metric in totals:
            totals[metric] += scores[metric]
     #Returns the average performance metrics across all 5 folds
    return {metric: totals[metric] / FOLDS for metric in totals}

#This makes a list of every combination of the hyperparameter values in a grid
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

#Uses grid search to find the hyperparameters with the highest cross-validation accuracy
def grid_search(name, X_train, y_train, folds):
    rows = []
    best_score = -float('inf')
    best_params = None
    best_scores = None
    #This tests each hyperparameter combination using cross-validation
    for params in all_settings(GRIDS[name]):
        scores = cross_validate(name, params, X_train, y_train, folds)
        rows.append({**params, **scores})
        print(f"   {params} -> CV accuracy {scores['accuracy']:.3f}")
        #If it finds a higher accuracy then it updates the best hyperparameters
        if scores['accuracy'] > best_score:
            best_score = scores['accuracy']
            best_params = params
            best_scores = scores
    return pd.DataFrame(rows), best_params, best_scores

# -----------------------------------------------------------------------
# Task 7.9: Plots and tables
# -----------------------------------------------------------------------

#This gives all the plots the same style 
def style_axes(ax):
    ax.grid(axis='y', color='#e5e5e5', linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)

#This plots how many images each letter has in the training and test sets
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

#This converts hyperparameter values to text so the CSV values match the original grid
def as_text(value):
    if isinstance(value, float) and np.isnan(value):
        return 'None'
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)

#This plots the cross-validation accuracy for each hyperparameter values to see how changing each hyperparameter affects the classifier
def plot_tuning(results, x_param, line_param, title, filename, x_label, fixed=None):
    data = results.copy()
    #This filters the results to keep the other hyperparameters fixed
    for key, value in (fixed or {}).items():
        data = data[data[key].map(as_text) == as_text(value)]
    data['x'] = data[x_param].map(as_text)
    data['line'] = data[line_param].map(as_text)
    x_order = [as_text(v) for v in GRIDS_ORDER[x_param]]
    fig, ax = plt.subplots(figsize=(7, 4))
     #Plots a separate line for each value of the second hyperparameter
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

#This keeps the values on the plots in the same order as the grid
GRIDS_ORDER = {key: values for grid in GRIDS.values() for key, values in grid.items()}

#This displays the confusion matrix for the tuned classifier on the test set
#Rows represent actual letters and columns represent predicted letters
#Correct predictions are on the diagonal and incorrect predictions are outside
def plot_confusion(name, y_true, y_pred):
    fig, ax = plt.subplots(figsize=(10, 9))
    metrics.ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, cmap=BLUES, colorbar=False)
    ax.set_title(f"{name}: confusion matrix on the test set (unseen person)")
    fig.tight_layout()
    fig.savefig(RESULTS / f"confusion_{name}.png", dpi=150)
    plt.close(fig)

#This compares the three classifiers in one bar chart #
#It compare cross-validation accuracy with the default and best settings, accuracy on the whole training set and accuracy on the test set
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

#This saves a trained classifier to a file with pickle so a3_advGame can load it without training it again
def save_model(model, path):
    with open(path, 'wb') as file:
        pickle.dump(model, file)


# -----------------------------------------------------------------------
# Task 7.11: main() - trains, tunes and tests every classifier
# -----------------------------------------------------------------------

def main():
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    #Loads and cleans the data, then splits it into training and test sets by student ID
    X, y, students = load_data()
    X_train, X_test, y_train, y_test = split_by_person(X, y, students, TEST_STUDENT)
    #Removes the outliers from the training set only, so the test set stays the same to compare the classifiers fairly
    keep = np.array(find_outliers(X_train.tolist(), y_train.tolist()))
    X_train, y_train = X_train[keep], y_train[keep]
    print(f"Removed {int((~keep).sum())} outliers from the training set")
    print(f"Training set: {len(X_train)} images from 3 students, test set: {len(X_test)} images from student {TEST_STUDENT}")
    plot_class_distribution(y_train, y_test)

    #The same 5 folds are used for every classifier and setting so the comparison is fair
    folds = make_folds(y_train)

    rows = []
    trained = {}
    for name in ['kNN', 'DecisionTree', 'MLP']:
        print(f"\n=== {name} ===")
        start = time.perf_counter()

        #Task C - uses 5-fold cross-validation with default hyperparameters to establish a baseline
        cv_default = cross_validate(name, DEFAULTS[name], X_train, y_train, folds)
        print(f"Default {DEFAULTS[name]} -> CV accuracy {cv_default['accuracy']:.3f}")

        #Task B - tests different hyperparameter combinations using 5-fold cross-validation to find the best settings
        results, best_params, cv_best = grid_search(name, X_train, y_train, folds)
        results.to_csv(RESULTS / f"cv_results_{name}.csv", index=False)
        print(f"Best {best_params} -> CV accuracy {cv_best['accuracy']:.3f}")

        #Task D - retrains the classifier using the best hyperparameters and evaluates it based on the whole training set
        model = make_classifier(name, best_params)
        model.fit(X_train, y_train)
        train_scores = evaluate(y_train, model.predict(X_train))

        #Task E - Saves the trained classifier so it can be used in advgame
        save_model(model, MODELS / f"{name}.pkl")
        trained[name] = model

        #Task F -  Tests the retrained classifier on the test set and saves its report and confusion matrix
        y_pred = model.predict(X_test)
        test_scores = evaluate(y_test, y_pred)

        #This saves the classification report and confusion matrix
        (RESULTS / f"report_{name}.txt").write_text(
            metrics.classification_report(y_test, y_pred, zero_division=0))
        plot_confusion(name, y_test, y_pred)

        #Displays the classifier's performance and execution time
        print(f"Whole training set accuracy {train_scores['accuracy']:.3f} | "
              f"test accuracy {test_scores['accuracy']:.3f} (macro F1 {test_scores['f1']:.3f}) | "
              f"{time.perf_counter() - start:.0f}s")

        #This stores the hyperparameters and performance metrics for each classifier
        row = {'classifier': name, 'default_params': str(DEFAULTS[name]), 'best_params': str(best_params)}
        for prefix, scores in [('cv_default', cv_default), ('cv_best', cv_best),
                               ('train', train_scores), ('test', test_scores)]:
            for metric, value in scores.items():
                row[f"{prefix}_{metric}"] = round(float(value), 4)
        rows.append(row)

    #Task G - generates plots showing how different hyperparameter values affect cross-validation accuracy
    plot_tuning(pd.read_csv(RESULTS / 'cv_results_kNN.csv'), 'k', 'metric',
                'kNN: effect of k and the distance metric', 'tuning_kNN.png', 'k (number of neighbours)')
    plot_tuning(pd.read_csv(RESULTS / 'cv_results_DecisionTree.csv'), 'max_depth', 'criterion',
                'Decision Tree: effect of max_depth and criterion (ccp_alpha = 0)',
                'tuning_DecisionTree.png', 'max_depth (None = no limit)', fixed={'ccp_alpha': 0.0})
    plot_tuning(pd.read_csv(RESULTS / 'cv_results_MLP.csv'), 'hidden_layer_sizes', 'learning_rate_init',
                'MLP: effect of hidden units and learning rate',
                'tuning_MLP.png', 'hidden_layer_sizes')

    #G and H create a summary table and comparison plot to compare the performance of all three classifiers
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / 'summary.csv', index=False)
    plot_comparison(summary)
    print("\n", summary[['classifier', 'cv_default_accuracy', 'cv_best_accuracy',
                         'train_accuracy', 'test_accuracy', 'test_f1']].to_string(index=False))

    #Task H - selects the best overall classifier using the highest tuned cross-validation accuracy rather than test accuracy
    #This makes sure that the test set is only used for the final evaluation
    best_score = -float('inf')
    winner = None
    for row in rows:
        if row['cv_best_accuracy'] > best_score:
            best_score = row['cv_best_accuracy']
            winner = row['classifier']
            #This saves the best-performing classifier so that it can be used in the game
    save_model(trained[winner], MODELS / 'best_model.pkl')
    print(f"\nBest classifier (highest tuned CV accuracy): {winner} -> models/best_model.pkl")


#This runs main only when the file is run directly not when it's imported
if __name__ == '__main__':
    main()
