"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: live_test.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   03/12/2026


live_test.py - test a trained ASL classifier live with the webcam.

Shows the predicted letter for every frame. Optionally measures live accuracy:
press a letter key (A-Z) to say which letter you are signing; every frame in
which a hand is detected is then scored against that letter. Press 0 to stop
scoring, ESC to quit. A per-letter accuracy table is printed and saved to
results/live_accuracy.csv on exit.

Uses exactly the same make_features() as training (preprocessing.py), so this also
checks that the live pipeline matches the training pipeline (Task 8).

Usage:
    python live_test.py                              # best model
    python live_test.py --model models/kNN.pkl    # a specific model
    python live_test.py --camera 1                   # another webcam

"""

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import cv2
import pickle
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from preprocessing import make_features

STABLE_FRAMES = 10          # same prediction this many frames in a row = "stable"
IMAGE_SIZE = 256            # training photos were square crops resized to 256x256
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def make_detector(model_path):
    """MediaPipe hand landmarker in VIDEO mode (tracks the hand between frames)."""
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def frame_to_square(frame):
    """Centre-crop the camera frame to a square and resize it to 256x256, like
    the training photos. MediaPipe gives x as a fraction of the image WIDTH and
    y of the HEIGHT, so on a 16:9 frame x distances would be squashed to 9/16
    compared with the square training photos (normalise() cannot undo that)."""
    h, w = frame.shape[:2]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    return cv2.resize(frame[top:top + side, left:left + side], (IMAGE_SIZE, IMAGE_SIZE))


def predict(model, values):
    """Return (letter, confidence) for 63 raw landmark values."""
    features = [make_features(values)]
    letter = model.predict(features)[0]
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        confidence = max(proba)
    return letter, confidence


def draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_LINKS:
        cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
    for p in pts:
        cv2.circle(frame, p, 4, (0, 0, 255), -1)


def main(model_file, landmarker_file, camera):
    #The trained classifier from Task 7, loaded once and kept in memory
    with open(model_file, 'rb') as file:
        model = pickle.load(file)
    detector = make_detector(landmarker_file)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {camera}")

    recent = deque(maxlen=STABLE_FRAMES)
    target = None                                   # letter currently being scored
    scores = {}                                     # letter -> [correct, total]
    start = time.monotonic()
    print("Press A-Z to score a letter, 0 to stop scoring, ESC to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = frame_to_square(frame)

        # Detect on the UN-mirrored frame (same orientation as the training photos)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp = int((time.monotonic() - start) * 1000)
        result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)

        letter, confidence = None, None
        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            draw_hand(frame, landmarks)
            values = [c for lm in landmarks for c in (lm.x, lm.y, lm.z)]
            letter, confidence = predict(model, values)
            if target:
                s = scores.setdefault(target, [0, 0])
                s[0] += letter == target
                s[1] += 1
        recent.append(letter)
        stable = letter is not None and len(recent) == STABLE_FRAMES and len(set(recent)) == 1

        # Enlarge and mirror only for display, so moving your hand right moves it right on screen
        frame = cv2.flip(cv2.resize(frame, (2 * IMAGE_SIZE, 2 * IMAGE_SIZE)), 1)
        text = "no hand" if letter is None else f"{letter}" + (f"  {confidence:.0%}" if confidence is not None else "")
        cv2.putText(frame, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8,
                    (0, 255, 0) if stable else (0, 200, 255), 4)
        if target:
            c, t = scores.get(target, [0, 0])
            cv2.putText(frame, f"scoring {target}: {c}/{t}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow("ASL live test (ESC to quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:                               # ESC
            break
        if key == ord("0"):
            target = None
        elif ord("a") <= key <= ord("z") or ord("A") <= key <= ord("Z"):
            target = chr(key).upper()
            recent.clear()

    cap.release()
    cv2.destroyAllWindows()

    if scores:
        Path("results").mkdir(exist_ok=True)
        with open("results/live_accuracy.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["letter", "correct_frames", "total_frames", "accuracy"])
            print("\nLive accuracy (per detected frame):")
            for L in sorted(scores):
                c, t = scores[L]
                writer.writerow([L, c, t, round(c / t, 3)])
                print(f"  {L}: {c}/{t} = {c / t:.0%}")
        total_c = sum(c for c, _ in scores.values())
        total_t = sum(t for _, t in scores.values())
        print(f"Overall: {total_c}/{total_t} = {total_c / total_t:.0%}  (saved to results/live_accuracy.csv)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best_model.pkl")
    ap.add_argument("--landmarker", default="hand_landmarker.task")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    main(args.model, args.landmarker, args.camera)