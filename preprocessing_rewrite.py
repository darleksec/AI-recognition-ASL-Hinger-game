"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: preprocessing.py
Turns MediaPipe hand landmarks into the feature vectors used by every
classifier (Task 6) - in training_and_optimisation.py AND in a3_advGame.py.

WHY ONE SHARED MODULE: the live game must transform a webcam hand exactly
the same way the training data was transformed. If the two scripts had their
own copies of this code, a small difference between them would silently
ruin the live predictions. So both import build_features() from here.

Feature sets (compared in training_and_optimisation.py, Task 6 evidence)
-----------------------------------------------------------------------
'raw'        : the 63 MediaPipe values (x, y, z of 21 landmarks) as they come.
               Depend on WHERE the hand is in the image and HOW BIG it is.
'normalised' : the same 63 values, but relative to the wrist (removes
               position) and divided by the hand size (removes scale).
'engineered' : 'normalised' + 14 distances that describe the hand shape
               directly (how bent each finger is, how spread the fingers are).

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   02/12/2026
"""

import math

import pandas as pd

# MediaPipe landmark numbers we refer to by name
WRIST = 0
THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 4, 8, 12, 16, 20
INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 5, 9, 13, 17   # knuckles
TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

# Column names written by extract_features.py: x0, y0, z0, ..., x20, y20, z20
LANDMARK_COLS = [f"{axis}{i}" for i in range(21) for axis in "xyz"]

FEATURE_SETS = ("raw", "normalised", "engineered")


# -----------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------
def _points(landmarks):
    """Turn a flat list of 63 numbers into 21 (x, y, z) points."""
    return [tuple(landmarks[3 * i: 3 * i + 3]) for i in range(21)]


# -----------------------------------------------------------------------
# Step 1: normalisation (position and scale)
# -----------------------------------------------------------------------
def normalise(landmarks, aspect=1.0):
    """Return the 63 landmark values, translated so the wrist is at (0,0,0)
    and scaled so the wrist-to-middle-knuckle distance is 1.

    aspect: image width / image height. MediaPipe divides x by the image
    width and y by the height, so on a non-square image (e.g. a 640x480
    webcam frame) one unit of x is longer than one unit of y. Multiplying x
    by the aspect ratio makes both axes use the same unit. Our training
    images are square (256x256), so the default 1.0 is right for them;
    a3_advGame.py must pass width/height of the webcam frame.

    Rotation is deliberately NOT removed: I and J have the same hand shape
    and differ only in orientation, so orientation is useful information.
    """
    pts = [(x * aspect, y, z) for x, y, z in _points(landmarks)]
    wx, wy, wz = pts[WRIST]
    shifted = [(x - wx, y - wy, z - wz) for x, y, z in pts]
    hand_size = math.dist(shifted[WRIST], shifted[MIDDLE_MCP])
    if hand_size == 0:                      # all-zero row (no hand found)
        return [0.0] * 63
    return [v / hand_size for p in shifted for v in p]


# -----------------------------------------------------------------------
# Step 2: engineered shape features
# -----------------------------------------------------------------------
def shape_features(norm):
    """14 distances computed from NORMALISED landmarks (so they do not
    depend on hand size):
      5  fingertip -> wrist           (is the finger extended or folded?)
      4  fingertip -> its own knuckle (how curled is each finger?)
      4  neighbouring fingertips      (are the fingers spread, e.g. V vs U?)
      1  thumb tip -> index knuckle   (where is the thumb? separates A/S/T/E)
    """
    p = _points(norm)
    d = math.dist
    feats = [d(p[t], p[WRIST]) for t in TIPS]
    feats += [d(p[t], p[m]) for t, m in zip(TIPS[1:], [INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP])]
    feats += [d(p[a], p[b]) for a, b in zip(TIPS, TIPS[1:])]
    feats.append(d(p[THUMB_TIP], p[INDEX_MCP]))
    return feats


def build_features(landmarks, feature_set="engineered", aspect=1.0):
    """The ONE function that turns 63 raw MediaPipe values into a feature
    vector. Used for training AND for live prediction."""
    landmarks = [float(v) for v in landmarks]
    if feature_set == "raw":
        return landmarks
    norm = normalise(landmarks, aspect)
    if feature_set == "normalised":
        return norm
    if feature_set == "engineered":
        return norm + shape_features(norm)
    raise ValueError(f"feature_set must be one of {FEATURE_SETS}")


# -----------------------------------------------------------------------
# Loading and cleaning the extracted CSV
# -----------------------------------------------------------------------
def load_clean(path="landmarks_raw.csv"):
    """Read the CSV written by extract_features.py, drop images where
    MediaPipe found no hand (detected == 0, all-zero rows) and exact
    duplicates. Returns (DataFrame, dict describing what was removed),
    so the numbers can go into the report."""
    df = pd.read_csv(path)
    report = {"rows_read": len(df)}
    misses = df[df["detected"] == 0]
    report["no_hand_dropped"] = len(misses)
    report["no_hand_per_letter"] = misses["label"].value_counts().sort_index().to_dict()
    df = df[df["detected"] == 1]
    before = len(df)
    df = df.drop_duplicates(subset=LANDMARK_COLS)
    report["duplicates_dropped"] = before - len(df)
    report["rows_kept"] = len(df)
    df["student_id"] = df["student_id"].astype(str)
    return df.reset_index(drop=True), report


def make_xy(df, feature_set="engineered"):
    """Return X (list of feature vectors), y (letters) and groups
    (student ids, used to split by person)."""
    X = [build_features(row, feature_set) for row in df[LANDMARK_COLS].to_numpy()]
    return X, df["label"].tolist(), df["student_id"].tolist()


def tester():
    """Checks with a made-up hand whose answers are known."""
    print("--- preprocessing.py tester ---")
    hand = [0.0] * 63
    for i in range(21):                       # a hand at (0.5, 0.5), 0.1 wide
        hand[3 * i], hand[3 * i + 1] = 0.5 + 0.01 * i, 0.5 - 0.005 * i
    hand[3 * MIDDLE_MCP], hand[3 * MIDDLE_MCP + 1] = 0.5, 0.4   # 0.1 above wrist
    moved = [v + 0.2 if i % 3 != 2 else v for i, v in enumerate(hand)]   # shifted
    bigger = [0.5 + 2 * (v - 0.5) if i % 3 != 2 else v for i, v in enumerate(hand)]
    a, b, c = (build_features(h, "normalised") for h in (hand, moved, bigger))
    print("Wrist at origin (expected 0,0,0):", a[:3])
    print("Hand size is 1 (expected 1.0):", round(math.dist(a[0:3], a[27:30]), 6))
    print("Same after moving the hand (expected True):",
          all(abs(p - q) < 1e-9 for p, q in zip(a, b)))
    print("Same after doubling its size (expected True):",
          all(abs(p - q) < 1e-9 for p, q in zip(a, c)))
    print("Lengths raw/normalised/engineered (expected 63 63 77):",
          *(len(build_features(hand, s)) for s in FEATURE_SETS))
    print("No-hand row gives zeros (expected True):",
          build_features([0.0] * 63, "normalised") == [0.0] * 63)


if __name__ == "__main__":
    tester()