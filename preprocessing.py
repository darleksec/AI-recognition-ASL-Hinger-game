"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: preprocessing.py
Task 6: cleaning, preprocessing and feature engineering.

Both training_and_optimisation.py and a3_advGame.py get their features from
make_features() in this file, so the game applies exactly the same steps as
training (Task 8). data_analysis.py shows the evidence behind each choice.

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   04/12/2026
"""

import math

N_LANDMARKS = 21
FEATURE_COLS = [f"{axis}{i}" for i in range(N_LANDMARKS) for axis in ("x", "y", "z")]

#MediaPipe landmark numbers of the wrist and the five fingertips (Figure 2.2)
WRIST = 0
THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 4, 8, 12, 16, 20
FINGERTIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

#Any row more than this many standard deviations from the mean of its letter is an outlier
#(kNN lecture: standardisation helps find values several standard deviations from the mean)
OUTLIER_Z = 5


# -----------------------------------------------------------------------
# Task 6.1: Cleaning - noise, duplicates and label encoding
# -----------------------------------------------------------------------

#This cleans the raw landmark table (one row per image) and returns (X, y, students)
#   - noise: rows where MediaPipe found no hand (detected == 0, all 63 values are 0) are dropped
#   - encoding: labels are made into one upper case letter 'A'-'Z' (e.g. ' a' -> 'A') and
#     anything else is dropped. The letters are kept as text, not numbers, because our kNN and
#     the sklearn classifiers accept text labels, and the game needs the letter back anyway
#   - duplicates: rows with exactly the same 63 values are dropped (the same photo twice)
#   - every row is then turned into the engineered features with make_features()
#students = the student each row came from, used to split train/test by person
def prepare(df):
    df = df[df["detected"] == 1].copy()
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df = df[df["label"].str.fullmatch("[A-Z]")]
    df = df.drop_duplicates(subset=FEATURE_COLS)
    X = [make_features(list(row)) for row in df[FEATURE_COLS].itertuples(index=False)]
    return X, df["label"].tolist(), df["student_id"].astype(str).tolist()

#This finds outliers: rows that are far from the other examples of the same letter
#Each feature is standardised (z-score) using the mean and standard deviation of that letter,
#and a row is an outlier if any feature is more than OUTLIER_Z standard deviations away
#It returns a list of True (keep) / False (outlier), one for each row
#It needs the labels, so it is only used on the training set (never in the game or on the test set)
def find_outliers(X, y, threshold=OUTLIER_Z):
    keep = [True] * len(X)
    for letter in set(y):
        rows = [i for i in range(len(y)) if y[i] == letter]
        for f in range(len(X[0])):
            values = [X[i][f] for i in rows]
            mean = sum(values) / len(values)
            sd = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
            if sd == 0:
                continue
            for i in rows:
                if abs(X[i][f] - mean) / sd > threshold:
                    keep[i] = False
    return keep


# -----------------------------------------------------------------------
# Task 6.2: Preprocessing - position and size of the hand
# -----------------------------------------------------------------------

#This makes a hand pose independent of where the hand is and how big it looks
#values: 63 numbers (x0, y0, z0, ..., x20, y20, z20) from MediaPipe
#1. Move: subtract the wrist (landmark 0) so the wrist becomes (0, 0, 0)
#2. Resize: divide by the wrist -> middle finger base (landmark 9) distance
#Orientation is deliberately NOT removed (it separates I from J)
#Returns 21 points as (x, y, z)
def normalise(values):
    points = [values[i:i + 3] for i in range(0, 3 * N_LANDMARKS, 3)]
    wx, wy, wz = points[WRIST]
    moved = [(x - wx, y - wy, z - wz) for x, y, z in points]
    size = math.dist(moved[WRIST], moved[9]) or 1.0     #guards against a zero size
    return [(x / size, y / size, z / size) for x, y, z in moved]


# -----------------------------------------------------------------------
# Task 6.3: Feature engineering - choosing and creating features
# -----------------------------------------------------------------------

#This turns 63 raw MediaPipe values into the 52 features given to the classifiers
#Feature selection (evidence in data_analysis.py):
#   - the wrist is always (0, 0, 0) after normalise(), so its 3 values carry no information
#   - z is MediaPipe's estimated depth, it is much noisier than x and y and made every
#     classifier worse, so only x and y are kept -> 20 landmarks x 2 = 40 features
#New features: 12 distances between points that tell letters apart (e.g. A vs S vs E,
#U vs V, how open the hand is), worked out on the normalised x and y:
#   - wrist to each fingertip (5): how bent each finger is
#   - thumb tip to the other fingertips (4): where the thumb is
#   - neighbouring fingertips (3): whether the fingers are together or spread
def make_features(values):
    points = [(x, y) for x, y, _ in normalise(values)]
    features = [c for point in points[1:] for c in point]
    for tip in FINGERTIPS:
        features.append(math.dist(points[WRIST], points[tip]))
    for tip in FINGERTIPS[1:]:
        features.append(math.dist(points[THUMB_TIP], points[tip]))
    for a, b in zip(FINGERTIPS[1:], FINGERTIPS[2:]):
        features.append(math.dist(points[a], points[b]))
    return features

#Names of the 52 features, in the same order as make_features() (used for the plots)
FEATURE_NAMES = ([f"{axis}{i}" for i in range(1, N_LANDMARKS) for axis in ("x", "y")]
                 + [f"wrist-tip{t}" for t in FINGERTIPS]
                 + [f"thumb-tip{t}" for t in FINGERTIPS[1:]]
                 + [f"tip{a}-tip{b}" for a, b in zip(FINGERTIPS[1:], FINGERTIPS[2:])])
