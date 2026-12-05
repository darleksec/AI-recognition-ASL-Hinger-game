"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: knn.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   03/12/2026
"""

#Only the standard library is used because the brief says kNN has to be written from scratch
import math
from collections import Counter


# -----------------------------------------------------------------------
# Task 7.1: Distance functions - the smaller the distance the more similar
# -----------------------------------------------------------------------
#Euclidean distance is the straight line distance between two points
def euclidean(query, case):
    total = 0.0
    #Squares the difference of each feature and adds them up
    for i in range(len(query)):
        total += (query[i] - case[i]) ** 2
    #The square root gives the distance
    return math.sqrt(total)

#Manhattan distance adds up the difference of each feature
def manhattan(query, case):
    total = 0.0
    #abs() makes every difference positive so they don't cancel each other out
    for i in range(len(query)):
        total += abs(query[i] - case[i])
    return total

#This links each distance name to its function so we can pick the distance by name so that it can be tuned as a hyperparameter
DISTANCES = {'euclidean': euclidean, 'manhattan': manhattan}


# -----------------------------------------------------------------------
# Task 7.2: The kNN algorithm
# -----------------------------------------------------------------------

#This turns the data into a list of lists of numbers so that the same data can be passed to all three classifiers
def to_rows(X):
    return [[float(value) for value in row] for row in X]

#This finds the k training cases that are closest to the query and returns them as distance and letter pairs with the closest first
def nearest_neighbours(query, X_train, y_train, k, metric):
    #Gets the distance function that was chosen 
    distance = DISTANCES[metric]
    distances = []
    #Works out the distance from the query to every training case
    for i in range(len(X_train)):
        distances.append((distance(query, X_train[i]), y_train[i]))
    #Sorts them from smallest to biggest distance and keeps the first k these are the neighbours
    distances.sort(key=lambda pair: pair[0])
    return distances[:k]

#This picks the letter that appears the most in the k neighbours and returns it as the prediction
def majority_vote(neighbours):
    #Counter counts how many times each letter appears
    votes = Counter(label for _, label in neighbours)
    best_count = max(votes.values())
    #All the letters that have the highest number of votes are kept in a list and if there is only one then that is the prediction
    tied = [label for label, count in votes.items() if count == best_count]
    #If there is a draw the closest neighbour's letter wins because the neighbours are already sorted with the closest first
    for _, label in neighbours:
        if label in tied:
            return label

#This is the main kNN function and it predicts a letter for every test case
def knn_predict(X_train, y_train, X_test, k=5, metric='euclidean'):
    #Checks the hyperparameters are valid so it stops with a clear message instead of crashing later
    assert metric in DISTANCES, f"metric must be one of {list(DISTANCES)}"
    #k can't be bigger than the number of training cases as there wouldn't be enough neighbours
    assert isinstance(k, int) and 1 <= k <= len(X_train), "k must be between 1 and the number of training cases"

    X_train = to_rows(X_train)
    y_train = list(y_train)
    predictions = []
    #For each test case it finds its k nearest neighbours and their majority vote is the prediction
    for query in to_rows(X_test):
        neighbours = nearest_neighbours(query, X_train, y_train, k, metric)
        predictions.append(majority_vote(neighbours))
    return predictions

#This gives the number of the k votes each letter got, which is used as how confident kNN is
def knn_predict_proba(X_train, y_train, X_test, classes, k=5, metric='euclidean'):
    X_train = to_rows(X_train)
    y_train = list(y_train)
    probabilities = []
    for query in to_rows(X_test):
        #Counts the votes of the neighbours and divides by k to get the share of each letter
        votes = Counter(label for _, label in nearest_neighbours(query, X_train, y_train, k, metric))
        probabilities.append([votes.get(label, 0) / k for label in classes])
    return probabilities


# -----------------------------------------------------------------------
# Task 7.3: KNN class - keeps the training data and hyperparameters together
# -----------------------------------------------------------------------

#The class uses the same fit and predict names as the sklearn classifiers so the training code can treat them all the same way
class KNN:

    #k is the number of neighbours that vote and metric is 'euclidean' or 'manhattan'
    def __init__(self, k=5, metric='euclidean'):
        self.k = k
        self.metric = metric

    #String representation of the classifier
    def __str__(self):
        return f"KNN(k={self.k}, metric={self.metric})"

    def fit(self, X_train, y_train):
        self.X_train = to_rows(X_train)
        self.y_train = list(y_train)
    
        self.classes_ = sorted(set(self.y_train))
        return self

    #Returns the predicted letter for every row in X_test 
    def predict(self, X_test):
        return knn_predict(self.X_train, self.y_train, X_test, self.k, self.metric)

    #Returns the vote share of every letter for every row in X_test
    def predict_proba(self, X_test):
        return knn_predict_proba(self.X_train, self.y_train, X_test, self.classes_, self.k, self.metric)


# -----------------------------------------------------------------------
# Task 7.4: tester() - These are all the tests
# -----------------------------------------------------------------------
def tester():
    
    X = [[2.70, 5.50], [8.00, 9.10], [0.90, 4.70], [1.10, 3.10], [5.40, 8.50],
         [2.90, 1.90], [6.10, 6.60], [0.50, 1.00], [8.30, 6.60], [8.10, 4.70]]
    y = ['Grasshopper', 'Katydid', 'Grasshopper', 'Grasshopper', 'Katydid',
         'Grasshopper', 'Katydid', 'Grasshopper', 'Katydid', 'Katydid']

    query = [[5.10, 7.00]]

    #Test 1 - Checks both distance functions give the expected distances to the right cases
    print("Euclidean query to case 1 (expected 2.8302):", round(euclidean(query[0], X[0]), 4))
    print("Euclidean query to case 7 (expected 1.077):", round(euclidean(query[0], X[6]), 3))
    print("Manhattan query to case 6 (expected 7.3):", round(manhattan(query[0], X[5]), 2))

    #Test 2 - Checks the right neighbours are found the 3 closest should be cases 7, 5 and 1
    print("3 nearest neighbours (expected K, K, G):", nearest_neighbours(query[0], X, y, 3, 'euclidean'))

    #Test 3 - Checks the prediction is right with different k values and both distances
    print("1-NN prediction (expected Katydid):", knn_predict(X, y, query, k=1)[0])
    print("3-NN prediction (expected Katydid):", knn_predict(X, y, query, k=3)[0])
    print("3-NN Manhattan prediction (expected Katydid):", knn_predict(X, y, query, k=3, metric='manhattan')[0])

    #Test 4 - Checks the vote shares k=3 gives K, K, G  and k=5 gives K, K, G, K, K 
    model = KNN(k=3).fit(X, y)
    print("classes:", model.classes_)
    print("k=3 proba (expected [0.33, 0.67]):", [round(p, 2) for p in model.predict_proba(query)[0]])
    print("k=5 proba (expected [0.2, 0.8]):", KNN(k=5).fit(X, y).predict_proba(query)[0])

    #Test 5 - Checks that kNN can give the right answer even if there is a noisy outlier
    X_noise = X + [[5.50, 7.50]]
    y_noise = y + ['Grasshopper']
    print("Noisy data 1-NN (expected Grasshopper):", knn_predict(X_noise, y_noise, query, k=1)[0])
    print("Noisy data 3-NN (expected Katydid):", knn_predict(X_noise, y_noise, query, k=3)[0])

    #Test 6 - Checks draws with k=2 each letter gets one vote so C should win
    print("Draw broken by closest (expected C):", knn_predict([[1, 0], [3, 0]], ['C', 'D'], [[0, 0]], k=2)[0])

    #Test 7 - Checks that kNN can give the right answer even if there is a noisy outlier 
    train_predictions = knn_predict(X, y, X, k=1)
    correct = sum(1 for p, t in zip(train_predictions, y) if p == t)
    print("1-NN accuracy on training data (expected 1.0):", correct / len(y))


#This runs tester only when the file is run directly not when it's imported
if __name__ == '__main__':
    tester()
