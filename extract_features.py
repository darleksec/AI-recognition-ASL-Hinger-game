"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Module: extract_features.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   03/12/2026
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

#MediaPipe finds 21 landmarks on a hand
N_LANDMARKS = 21
#These are the types of image file that are read
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


# -----------------------------------------------------------------------
# Task 5.1: Setting up MediaPipe
# -----------------------------------------------------------------------

#This creates the MediaPipe hand detector, it looks for one hand in each photo
def make_detector(model_path):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        #A lower confidence means MediaPipe finds the hand in more photos
        min_hand_detection_confidence=0.3,
    )
    return vision.HandLandmarker.create_from_options(options)


# -----------------------------------------------------------------------
# Task 5.2: From an image to a feature vector
# -----------------------------------------------------------------------

#This gives the column names for the CSV file
def header():
    cols = ["filename", "student_id", "label", "detected"]
    for i in range(N_LANDMARKS):
        cols += [f"x{i}", f"y{i}", f"z{i}"]
    return cols

#This finds the landmarks in one photo and returns detected the 63 values
def landmarks_from_image(path, detector):
    #Opens the photo the right way up and in RGB colour
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(img)))
    #If no hand is found all of the 63 values are set to 0
    if not result.hand_landmarks:
        return 0, [0.0] * (3 * N_LANDMARKS)
    #Puts the x, y and z of every landmark into one list
    values = []
    for lm in result.hand_landmarks[0]:
        values += [lm.x, lm.y, lm.z]
    return 1, values

#This gets the student ID from the start of the file name
def student_id_from_name(filename):
    return filename.split("_")[0]


# -----------------------------------------------------------------------
# Task 5.3: Building the feature file
# -----------------------------------------------------------------------

#This goes through every letter folder in the dataset and saves one row per photo in the CSV file
def main(data_dir, out_csv, model_path):
    detector = make_detector(model_path)
    rows, missed = [], {}

    #Each folder is one letter and its name is the label
    for letter_dir in sorted(p for p in Path(data_dir).iterdir() if p.is_dir()):
        label = letter_dir.name.upper()
        for img_path in sorted(p for p in letter_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            detected, values = landmarks_from_image(img_path, detector)
            rows.append([img_path.name, student_id_from_name(img_path.name), label, detected] + values)
            #Counts the photos with no hand found for each letter
            if not detected:
                missed[label] = missed.get(label, 0) + 1

    #Writes the column names and then every row to the CSV file
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header())
        writer.writerows(rows)

    #Prints how many rows were saved and how many photos had no hand found
    total_missed = sum(missed.values())
    print(f"Wrote {len(rows)} rows to {out_csv}")
    print(f"No hand detected in {total_missed} image(s)"
          + (": " + ", ".join(f"{k}={v}" for k, v in sorted(missed.items())) if missed else ""))


#This runs main only when the file is run directly not when it's imported
#The dataset folder, CSV file and MediaPipe model can be changed when it is run
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--out", default="landmarks_raw.csv")
    ap.add_argument("--model", default="hand_landmarker.task")
    args = ap.parse_args()
    main(args.data, args.out, args.model)
