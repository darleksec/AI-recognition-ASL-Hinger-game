"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: knn.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   03/12/2026
"""

# This is the k-Nearest Neighbours (kNN) classifier written from scratch
# It only uses the Python standard library (math and collections), no numpy or sklearn
# kNN is a lazy learner so it doesn't learn any parameters, it just stores the training data
# and when a new case (query) comes in it:
#   1. works out the distance from the query to every training case
#   2. sorts them by distance and keeps the k closest ones
#   3. the class label that appears most in those k neighbours is the prediction (majority vote)

import math
from collections import Counter


# -----------------------------------------------------------------------
# Task 7.1: Distance functions - the smaller the distance the more similar
# -----------------------------------------------------------------------

#Euclidean distance is the length of the straight line between two points
#D(q, c) = sqrt( sum of (q_i - c_i)^2 )
def euclidean(query, case):
    total = 0.0
    for i in range(len(query)):
        total += (query[i] - case[i]) ** 2
    return math.sqrt(total)

#Manhattan (city block) distance adds up the absolute difference of each feature
#D(q, c) = sum of |q_i - c_i|
def manhattan(query, case):
    total = 0.0
    for i in range(len(query)):
        total += abs(query[i] - case[i])
    return total

#This links the name of each distance to its function so it can be chosen as a hyperparameter
DISTANCES = {'euclidean': euclidean, 'manhattan': manhattan}


# -----------------------------------------------------------------------
# Task 7.2: The kNN algorithm
# -----------------------------------------------------------------------

#This turns the data into a list of lists of floats
#It works for normal lists and for numpy arrays (numpy is only used to store the data),
#so the same X_train and X_test can be given to kNN and to the sklearn classifiers
def to_rows(X):
    return [[float(value) for value in row] for row in X]

#This returns the k nearest training cases to the query as (distance, label) pairs, closest first
def nearest_neighbours(query, X_train, y_train, k, metric):
    distance = DISTANCES[metric]
    distances = []
    #Works out the distance from the query to every case in the training data
    for i in range(len(X_train)):
        distances.append((distance(query, X_train[i]), y_train[i]))
    #Sorts by distance (smallest first) and keeps the top k
    distances.sort(key=lambda pair: pair[0])
    return distances[:k]

#This picks the class label with the most votes from the k neighbours
def majority_vote(neighbours):
    votes = Counter(label for _, label in neighbours)
    best_count = max(votes.values())
    tied = [label for label, count in votes.items() if count == best_count]
    #If there is a draw between labels then the label of the closest neighbour wins
    #(the neighbours are already sorted closest first)
    for _, label in neighbours:
        if label in tied:
            return label

#This is the main kNN function: it receives the training data, the test data and the
#hyperparameters and returns the predicted class label for every test case
def knn_predict(X_train, y_train, X_test, k=5, metric='euclidean'):
    #Checks the hyperparameters are valid before doing any work
    assert metric in DISTANCES, f"metric must be one of {list(DISTANCES)}"
    assert isinstance(k, int) and 1 <= k <= len(X_train), "k must be between 1 and the number of training cases"

    X_train = to_rows(X_train)
    y_train = list(y_train)
    predictions = []
    for query in to_rows(X_test):
        neighbours = nearest_neighbours(query, X_train, y_train, k, metric)
        predictions.append(majority_vote(neighbours))
    return predictions

#This gives the share of the k votes that each class received (vote proportions as confidence)
#e.g. k=5 and the neighbours are K, K, G, K, K so P(K) = 4/5 = 0.8
def knn_predict_proba(X_train, y_train, X_test, classes, k=5, metric='euclidean'):
    X_train = to_rows(X_train)
    y_train = list(y_train)
    probabilities = []
    for query in to_rows(X_test):
        votes = Counter(label for _, label in nearest_neighbours(query, X_train, y_train, k, metric))
        probabilities.append([votes.get(label, 0) / k for label in classes])
    return probabilities


# -----------------------------------------------------------------------
# Task 7.3: KNN class - keeps the training data and hyperparameters together
# -----------------------------------------------------------------------

# The class uses the same fit / predict names as the sklearn classifiers, so the same
# training and evaluation code can be used for all three classifiers and the saved
# model can be loaded by a3_advGame.py (Task 8). All the work is done by knn_predict above.
class KNN:

    def __init__(self, k=5, metric='euclidean'):
        self.k = k                  #Number of neighbours that vote
        self.metric = metric        #'euclidean' or 'manhattan'

    def __str__(self):
        return f"KNN(k={self.k}, metric={self.metric})"

    #kNN does no training, it just remembers the training data
    def fit(self, X_train, y_train):
        self.X_train = to_rows(X_train)
        self.y_train = list(y_train)
        #Sorted list of every class label, this is the column order for predict_proba
        self.classes_ = sorted(set(self.y_train))
        return self

    #Returns the predicted class label for every row in X_test
    def predict(self, X_test):
        return knn_predict(self.X_train, self.y_train, X_test, self.k, self.metric)

    #Returns the vote share of every class for every row in X_test
    def predict_proba(self, X_test):
        return knn_predict_proba(self.X_train, self.y_train, X_test, self.classes_, self.k, self.metric)


# -----------------------------------------------------------------------
# Task 7.4: tester() - checks using the insect example from the kNN lecture
# -----------------------------------------------------------------------
def tester():
    #Training data: [abdomen length, antennae length] and the insect type
    X = [[2.70, 5.50], [8.00, 9.10], [0.90, 4.70], [1.10, 3.10], [5.40, 8.50],
         [2.90, 1.90], [6.10, 6.60], [0.50, 1.00], [8.30, 6.60], [8.10, 4.70]]
    y = ['Grasshopper', 'Katydid', 'Grasshopper', 'Grasshopper', 'Katydid',
         'Grasshopper', 'Katydid', 'Grasshopper', 'Katydid', 'Katydid']
    query = [[5.10, 7.00]]

    #Distances worked out by hand in the lecture
    print("Euclidean query to case 1 (expected 2.8302):", round(euclidean(query[0], X[0]), 4))
    print("Euclidean query to case 7 (expected 1.077):", round(euclidean(query[0], X[6]), 3))
    print("Manhattan query to case 6 (expected 7.3):", round(manhattan(query[0], X[5]), 2))

    #The 3 nearest neighbours are cases 7, 5 and 1
    print("3 nearest neighbours (expected K, K, G):", nearest_neighbours(query[0], X, y, 3, 'euclidean'))

    #Predictions
    print("1-NN prediction (expected Katydid):", knn_predict(X, y, query, k=1)[0])
    print("3-NN prediction (expected Katydid):", knn_predict(X, y, query, k=3)[0])
    print("3-NN Manhattan prediction (expected Katydid):", knn_predict(X, y, query, k=3, metric='manhattan')[0])

    #Vote proportions: k=3 gives K, K, G and k=5 gives K, K, G, K, K
    model = KNN(k=3).fit(X, y)
    print("classes:", model.classes_)
    print("k=3 proba (expected [0.33, 0.67]):", [round(p, 2) for p in model.predict_proba(query)[0]])
    print("k=5 proba (expected [0.2, 0.8]):", KNN(k=5).fit(X, y).predict_proba(query)[0])

    #Noise example from the lecture: one Grasshopper sits right next to the query
    X_noise = X + [[5.50, 7.50]]
    y_noise = y + ['Grasshopper']
    print("Noisy data 1-NN (expected Grasshopper):", knn_predict(X_noise, y_noise, query, k=1)[0])
    print("Noisy data 3-NN (expected Katydid):", knn_predict(X_noise, y_noise, query, k=3)[0])

    #A draw: k=2 with one vote each, so the closest neighbour's label wins
    print("Draw broken by closest (expected C):", knn_predict([[1, 0], [3, 0]], ['C', 'D'], [[0, 0]], k=2)[0])

    #Every training case is its own nearest neighbour so 1-NN always gets 100% on the training data
    train_predictions = knn_predict(X, y, X, k=1)
    correct = sum(1 for p, t in zip(train_predictions, y) if p == t)
    print("1-NN accuracy on training data (expected 1.0):", correct / len(y))


#This runs tester() only when the file is run directly not when it's imported
if __name__ == '__main__':
    tester()
