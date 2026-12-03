"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: extract_features.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   03/12/2026


extract_features.py - Task 5: turn the cropped ASL photos into feature vectors.

Runs MediaPipe Hand Landmarker on every 256x256 image in the dataset and writes
one CSV row per image:

    filename, student_id, label, detected, x0, y0, z0, x1, y1, z1, ... x20, y20, z20

- x, y are normalised to the image width/height (0..1); z is MediaPipe's
  estimated depth relative to the wrist (smaller = closer to the camera).
- If MediaPipe finds no hand, all 63 values are set to 0.0 and detected = 0,
  as the coursework brief requires. These rows are treated as noise in Task 6.
- student_id is kept so the train/test split can be done by person
  (see training_and_optimisation.py).

Expected layout (output of auto_crop.py + manual checks):
    dataset/A/100312345_A_1.jpg ... dataset/Z/..._Z_10.jpg

Usage:
    python extract_features.py --data dataset --out landmarks_raw.csv \
                               --model hand_landmarker.task
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

N_LANDMARKS = 21
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def make_detector(model_path):
    """Single-image MediaPipe hand landmarker that looks for one hand."""
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
    )
    return vision.HandLandmarker.create_from_options(options)


def header():
    """Column names: metadata, then x0, y0, z0 ... x20, y20, z20."""
    cols = ["filename", "student_id", "label", "detected"]
    for i in range(N_LANDMARKS):
        cols += [f"x{i}", f"y{i}", f"z{i}"]
    return cols


def landmarks_from_image(path, detector):
    """Return (detected, list of 63 floats) for one image."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(img)))
    if not result.hand_landmarks:
        return 0, [0.0] * (3 * N_LANDMARKS)
    values = []
    for lm in result.hand_landmarks[0]:
        values += [lm.x, lm.y, lm.z]
    return 1, values


def student_id_from_name(filename):
    """'100312345_A_1.jpg' -> '100312345' (file naming convention from Task 4)."""
    return filename.split("_")[0]


def main(data_dir, out_csv, model_path):
    detector = make_detector(model_path)
    rows, missed = [], {}

    for letter_dir in sorted(p for p in Path(data_dir).iterdir() if p.is_dir()):
        label = letter_dir.name.upper()
        for img_path in sorted(p for p in letter_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            detected, values = landmarks_from_image(img_path, detector)
            rows.append([img_path.name, student_id_from_name(img_path.name), label, detected] + values)
            if not detected:
                missed[label] = missed.get(label, 0) + 1

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header())
        writer.writerows(rows)

    # Summary for the report: how many images per letter MediaPipe could not read
    total_missed = sum(missed.values())
    print(f"Wrote {len(rows)} rows to {out_csv}")
    print(f"No hand detected in {total_missed} image(s)"
          + (": " + ", ".join(f"{k}={v}" for k, v in sorted(missed.items())) if missed else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--out", default="landmarks_raw.csv")
    ap.add_argument("--model", default="hand_landmarker.task")
    args = ap.parse_args()
    main(args.data, args.out, args.model)