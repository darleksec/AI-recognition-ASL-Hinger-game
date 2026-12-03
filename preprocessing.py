"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: preprocessing.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   03/12/2026


preprocessing.py - feature preparation shared by training and the game.

Both training_and_optimisation.py and a3_advGame.py import normalise() from
here, so the live game applies exactly the same steps as training (Task 8).
Task 6 (data analysis, cleaning, extra features) may replace/extend this.

"""

import math

N_LANDMARKS = 21
FEATURE_COLS = [f"{axis}{i}" for i in range(N_LANDMARKS) for axis in ("x", "y", "z")]


def normalise(values):
    """Make a hand pose independent of where the hand is and how big it looks.

    values: 63 numbers (x0, y0, z0, ..., x20, y20, z20) from MediaPipe.
    1. Move: subtract the wrist (landmark 0) so the wrist becomes (0, 0, 0).
    2. Resize: divide by the wrist -> middle-finger base (landmark 9) distance.
    Orientation is deliberately NOT removed (it separates I from J).
    Returns a list of 63 floats.
    """
    pts = [values[i:i + 3] for i in range(0, 3 * N_LANDMARKS, 3)]
    wx, wy, wz = pts[0]
    moved = [(x - wx, y - wy, z - wz) for x, y, z in pts]
    size = math.dist(moved[0], moved[9]) or 1.0     # guard against a zero size
    return [c / size for p in moved for c in p]


def prepare(df):
    """Clean the raw landmark table and return (X, y, groups).

    - drops rows where MediaPipe found no hand (detected == 0, all zeros)
    - drops exact duplicate feature rows
    - normalises every row
    groups = student_id of each row, used to split train/test by person.
    """
    df = df[df["detected"] == 1]
    df = df.drop_duplicates(subset=FEATURE_COLS)
    X = [normalise(list(row)) for row in df[FEATURE_COLS].itertuples(index=False)]
    return X, df["label"].tolist(), df["student_id"].astype(str).tolist()