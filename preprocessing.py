"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Module: preprocessing.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   04/12/2026
"""

import math

#MediaPipe finds 21 landmarks on a hand
N_LANDMARKS = 21
#Generates the 63 feature column names for the x, y and z coordinates of the 21 hand landmarks
FEATURE_COLS = [f"{axis}{i}" for i in range(N_LANDMARKS) for axis in ("x", "y", "z")]

#These are the MediaPipe landmark numbers of the wrist and the five fingertips
WRIST = 0
THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 4, 8, 12, 16, 20
FINGERTIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

#This sets the outlier limit and if a value is more than 5 standard deviations from the average of its letter then its a outlier 
OUTLIER_Z = 5


# -----------------------------------------------------------------------
# Task 6.1: Cleaning - noise, duplicates and label encoding
# -----------------------------------------------------------------------

#This cleans the raw data and turns every row into features
def prepare(df):
    #Noise removes the images where MediaPipe found no hand 
    df = df[df["detected"] == 1].copy()

    #The letters are kept as text because our kNN and the sklearn classifiers accept text labels
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    #Encoding makes every label one capital letter and removes anything else
    df = df[df["label"].str.fullmatch("[A-Z]")]
    #Duplicates removes rows with exactly the same 63 values 
    df = df.drop_duplicates(subset=FEATURE_COLS)
    #Turns the 63 values of every row into the 52 features
    X = [make_features(list(row)) for row in df[FEATURE_COLS].itertuples(index=False)]
    return X, df["label"].tolist(), df["student_id"].astype(str).tolist()

#This finds the outliers in the data and returns a list of True/False for each row
def find_outliers(X, y, threshold=OUTLIER_Z):
    keep = [True] * len(X)
    #This looks at each letter separately because each letter has a different hand shape
    for letter in set(y):
        rows = [i for i in range(len(y)) if y[i] == letter]
        for f in range(len(X[0])):
            #Works out the mean and standard deviation of this feature for this letter
            values = [X[i][f] for i in rows]
            mean = sum(values) / len(values)
            sd = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
            #If every value is the same there can't be an outlier
            if sd == 0:
                continue
            #This uses the z-scores to find and remove outliers that go over 5
            for i in rows:
                if abs(X[i][f] - mean) / sd > threshold:
                    keep[i] = False
    return keep


# -----------------------------------------------------------------------
# Task 6.2: Preprocessing - position and size of the hand
# -----------------------------------------------------------------------

#This makes the hand the same no matter where it is in the photo or how big it looks
def normalise(values):
    #Groups the 63 values into 21 x, y and z points
    points = [values[i:i + 3] for i in range(0, 3 * N_LANDMARKS, 3)]
    #Moves every point so the wrist is at 0, 0, 0
    wx, wy, wz = points[WRIST]
    moved = [(x - wx, y - wy, z - wz) for x, y, z in points]
    #This scales all hands to the same size while keeping their rotation to help differentiate between letters
    size = math.dist(moved[WRIST], moved[9]) or 1.0
    return [(x / size, y / size, z / size) for x, y, z in moved]


# -----------------------------------------------------------------------
# Task 6.3: Feature engineering - choosing and creating features
# -----------------------------------------------------------------------

#This converts the 63 raw MediaPipe values into the 52 features for the classifier features 
def make_features(values):
    #This keeps x and y because z is noisy and reduced classifier accuracy
    points = [(x, y) for x, y, _ in normalise(values)]
    #Leaves out the wrist because it is always 0, 0
    features = [c for point in points[1:] for c in point]
    #This describes the shape of the hand by adding 12 distance features and measures the wrist to fingertip distances to find out how far the fingers are from the wrist
    for tip in FINGERTIPS:
        features.append(math.dist(points[WRIST], points[tip]))
    #Thumb tip to the other fingertips shows where the thumb is 
    for tip in FINGERTIPS[1:]:
        features.append(math.dist(points[THUMB_TIP], points[tip]))
    #Fingertip to the next fingertip shows if the fingers are together or spread 
    for a, b in zip(FINGERTIPS[1:], FINGERTIPS[2:]):
        features.append(math.dist(points[a], points[b]))
    return features

#Names of the 52 features in the same order as make_features so that it can be used for the feature importance plot
FEATURE_NAMES = ([f"{axis}{i}" for i in range(1, N_LANDMARKS) for axis in ("x", "y")]
                 + [f"wrist-tip{t}" for t in FINGERTIPS]
                 + [f"thumb-tip{t}" for t in FINGERTIPS[1:]]
                 + [f"tip{a}-tip{b}" for a, b in zip(FINGERTIPS[1:], FINGERTIPS[2:])])
