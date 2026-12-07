"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Module: live_test.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   03/12/2026
"""

#This is an extra tool we made to test our trained classifier live with the webcam it helped us check the classifier works on a real camera 
#It shows the predicted letter for every camera frame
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

#The prediction has to be the same for 10 frames in a row to count as stable
STABLE_FRAMES = 10
#The camera frames have to be 256 to match the training photos
IMAGE_SIZE = 256
#These are the pairs of landmarks that are joined by a line when the hand is drawn on the screen
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


# -----------------------------------------------------------------------
# Setting up MediaPipe and the camera frames
# -----------------------------------------------------------------------

#This creates the MediaPipe hand detector in video mode which follows the hand from one frame to the next which is faster than starting again every frame 
def make_detector(model_path):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)

#This crops the middle of the camera frame to a square and resizes it to 256x256 so that the hand doesn't look squashed compared to the training photos 
def frame_to_square(frame):
    h, w = frame.shape[:2]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    return cv2.resize(frame[top:top + side, left:left + side], (IMAGE_SIZE, IMAGE_SIZE))


# -----------------------------------------------------------------------
# Predicting the letter and drawing the hand
# -----------------------------------------------------------------------

#This turns the landmark values into features and predicts the letter
#It returns the letter and how confident the classifier is and gives it as a percentage
def predict(model, values):
    #Uses the same make_features() as training so the classifier gets the same kind of data
    features = [make_features(values)]
    letter = model.predict(features)[0]
    #The confidence is the highest probability out of all the letters
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        confidence = max(proba)
    return letter, confidence

#This draws the 21 landmarks as dots and joins them with lines so we can see what MediaPipe found
def draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    #MediaPipe gives fractions of the image so  this changes them into pixel positions
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_LINKS:
        cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
    for p in pts:
        cv2.circle(frame, p, 4, (0, 0, 255), -1)


# -----------------------------------------------------------------------
# main() - runs the live test and works out the live accuracy
# -----------------------------------------------------------------------
def main(model_file, landmarker_file, camera):
    #This loads the trained classifier once so it stays in memory
    with open(model_file, 'rb') as file:
        model = pickle.load(file)
    detector = make_detector(landmarker_file)
    #Opens the webcam and stops if it can't be found
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {camera}")

    #This keeps the last 10 predictions to check if the prediction is stable
    recent = deque(maxlen=STABLE_FRAMES)
    #The letter we are signing and scoring None -> no scoring 
    target = None
    #For each letter it stores the number of correct frames and the total frames
    scores = {}
    #Start time for video mode 
    start = time.monotonic()
    print("Press A-Z to score a letter, 0 to stop scoring, ESC to quit.")

    #This keeps reading camera frames until ESC is pressed
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = frame_to_square(frame)

        #This finds the hand before it is mirrored to make sure that it's the same way as the training photos
        #The colours are swapped because mediapipe wants the colours as rgb and its currently stored as bgr
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp = int((time.monotonic() - start) * 1000)
        result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)

        letter, confidence = None, None
        #If a hand is found it is drawn, turned into 63 values and the letter is predicted
        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            draw_hand(frame, landmarks)
            values = [c for lm in landmarks for c in (lm.x, lm.y, lm.z)]
            letter, confidence = predict(model, values)
            #Tracks the number of correct predictions and total frames with a detected hand for each target letter to calculate the classifier's accuracy
            if target:
                s = scores.setdefault(target, [0, 0])
                s[0] += letter == target
                s[1] += 1
        #The prediction is stable if the last 10 frames all gave the same letter
        recent.append(letter)
        stable = letter is not None and len(recent) == STABLE_FRAMES and len(set(recent)) == 1

        #Makes the frame bigger and mirrors it just for the screen
        frame = cv2.flip(cv2.resize(frame, (2 * IMAGE_SIZE, 2 * IMAGE_SIZE)), 1)
        #Shows the letter and confidence -> green when the prediction is stable and orange when it isn't
        text = "no hand" if letter is None else f"{letter}" + (f"  {confidence:.0%}" if confidence is not None else "")
        cv2.putText(frame, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8,
                    (0, 255, 0) if stable else (0, 200, 255), 4)
        #Shows the score so far for the letter that's being signed
        if target:
            c, t = scores.get(target, [0, 0])
            cv2.putText(frame, f"scoring {target}: {c}/{t}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow("ASL live test (ESC to quit)", frame)

        #This checks which key was pressed -> ESC quits, 0 stops scoring and A-Z picks the letter to score
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == ord("0"):
            target = None
        elif ord("a") <= key <= ord("z") or ord("A") <= key <= ord("Z"):
            target = chr(key).upper()
            recent.clear()

    #This closes the camera and the window
    cap.release()
    cv2.destroyAllWindows()

    #This saves the classification results for each letter to a CSV file and displays the individual letter accuracy and overall classifier accuracy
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


#This runs main only when the file is run directly not when it's imported
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best_model.pkl")
    ap.add_argument("--landmarker", default="hand_landmarker.task")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    main(args.model, args.landmarker, args.camera)
