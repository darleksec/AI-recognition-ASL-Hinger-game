"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Module: a3_advGame.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   02/12/2026
"""

import argparse
from pathlib import Path

import cv2
import pickle
import mediapipe as mp

from a1_state import State
from a2_agent import Agent
from a3_game import play
from extract_features import N_LANDMARKS, landmarks_from_image, make_detector
from preprocessing import FEATURE_COLS, make_features

#Size of the training photos (256x256)
IMAGE_SIZE = 256
#Key codes from cv2.waitKey(): RETURN is 13 (10 on some Linux) and SPACE is 32
ENTER_KEYS = (13, 10, 32)
ESC_KEY = 27

#Landmark pairs joined by a line when the hand is drawn on the camera preview
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


#A human player who makes moves with ASL hand signs instead of typing
class ASLPlayer:

    # -------------------------------------------------------------------
    # Task 8.1: Initialiser - loads the trained model so it stays in memory during the game
    # -------------------------------------------------------------------
    def __init__(self, model_path, landmarker_path, camera_index=0, name='Human (ASL)'):
        self.name = name
        #Loads the best classifier saved in Task 7 ('rb' = read binary)
        with open(model_path, 'rb') as file:
            self.model = pickle.load(file)
        #MediaPipe hand detector, loaded once
        self.detector = make_detector(landmarker_path)
        self.camera_index = camera_index
        #The camera is only opened when it is first needed
        self.camera = None

    # -------------------------------------------------------------------
    # Task 8.2: Recognising the letter from the landmarks
    # -------------------------------------------------------------------

    #Applies the same preprocessing as training and returns the predicted letter and its confidence
    def classify(self, values):
        features = [make_features(values)]
        letter = str(self.model.predict(features)[0])
        #Confidence is the highest class probability
        confidence = None
        if hasattr(self.model, 'predict_proba'):
            confidence = max(self.model.predict_proba(features)[0])
        return letter, confidence

    # -------------------------------------------------------------------
    # Task 8.3: Getting the landmarks from the camera
    # -------------------------------------------------------------------

    #Crops the camera frame to a 256x256 square so it matches the training photos
    def frame_to_square(self, frame):
        h, w = frame.shape[:2]
        side = min(h, w)
        top, left = (h - side) // 2, (w - side) // 2
        square = frame[top:top + side, left:left + side]
        return cv2.resize(square, (IMAGE_SIZE, IMAGE_SIZE))

    #Uses MediaPipe to find the 21 landmarks (63 values) in a camera frame
    def landmarks_from_frame(self, frame_bgr):
        #OpenCV stores colours as BGR but MediaPipe expects RGB
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        #No hand found, so all 63 values are 0
        if not result.hand_landmarks:
            return 0, [0.0] * (3 * N_LANDMARKS), None
        landmarks = result.hand_landmarks[0]
        return 1, [c for lm in landmarks for c in (lm.x, lm.y, lm.z)], landmarks

    #Opens the webcam and returns True if it works
    def open_camera(self):
        if self.camera is None:
            self.camera = cv2.VideoCapture(self.camera_index)
            if not self.camera.isOpened():
                print(f"Could not open camera {self.camera_index}. Give an image file instead.")
                self.camera = None
                return False
        return True

    #Shows a live camera preview and takes a picture when RETURN or SPACE is pressed
    def snapshot(self):
        if not self.open_camera():
            return 0, [0.0] * (3 * N_LANDMARKS)

        print("Camera window: make the sign inside the square, then press RETURN "
              "(or SPACE) to take the picture. ESC cancels.")
        detected, values = 0, [0.0] * (3 * N_LANDMARKS)
        while True:
            ok, frame = self.camera.read()
            if not ok:
                print("Could not read from the camera.")
                break

            #Finds the landmarks in the square frame
            square = self.frame_to_square(frame)
            detected, values, landmarks = self.landmarks_from_frame(square)

            #Bigger mirrored copy for the screen with the hand drawn on it
            preview = cv2.resize(square, (2 * IMAGE_SIZE, 2 * IMAGE_SIZE))
            if detected:
                self.draw_hand(preview, landmarks)
            preview = cv2.flip(preview, 1)
            #Shows the predicted letter on the preview
            if detected:
                letter, confidence = self.classify(values)
                text = letter if confidence is None else f"{letter}  {confidence:.0%}"
            else:
                text = "no hand"
            cv2.putText(preview, text, (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 0), 3)
            cv2.putText(preview, "RETURN = take picture   ESC = cancel", (15, 2 * IMAGE_SIZE - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            cv2.imshow("ASL move", preview)

            #RETURN or SPACE takes the picture, ESC cancels
            key = cv2.waitKey(1) & 0xFF
            if key in ENTER_KEYS:
                break
            if key == ESC_KEY:
                detected = 0
                break

        #Closes the preview window
        cv2.destroyWindow("ASL move")
        cv2.waitKey(1)
        return detected, values

    #Draws the 21 landmarks and the lines between them
    def draw_hand(self, image, landmarks):
        h, w = image.shape[:2]
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for a, b in HAND_LINKS:
            cv2.line(image, points[a], points[b], (0, 200, 0), 2)
        for p in points:
            cv2.circle(image, p, 4, (0, 0, 255), -1)

    # -------------------------------------------------------------------
    # Task 8.4: get_move() - returns the A-Z move from a stored image or the camera
    # -------------------------------------------------------------------
    
    #source tells get_move() where the picture of the hand comes from
    #None - opens the camera and the player takes a picture of their sign
    def get_move(self, source=None):
        #No path given so a picture is taken with the camera
        if source is None:
            detected, values = self.snapshot()
        #A path was given but there is no file there
        elif not Path(source).is_file():
            print(f"There is no image file called {source}")
            return None
        #A stored image - the landmarks are found with the same function that built the training data
        else:
            detected, values = landmarks_from_image(source, self.detector)

        #No hand found so there is no move
        if not detected:
            print("No hand was found in the picture.")
            return None

        letter, confidence = self.classify(values)
        if confidence is None:
            print(f"Recognised the sign as '{letter}'.")
        else:
            print(f"Recognised the sign as '{letter}' (confidence {confidence:.0%}).")
        return letter

    # -------------------------------------------------------------------
    # Task 8.5: next_move() - actions the human player's move during their turn
    # -------------------------------------------------------------------
    #Called by play() in a3_game.py, asks for a sign until the player confirms the move
    def next_move(self, state):
        while True:
            choice = input("Type an image filename, or press RETURN to use the camera: ")
            letter = self.get_move(clean_path(choice) or None)
            if letter is None:
                continue

            #Explains what the recognised move would do
            if letter == 'Z':
                meaning = "declare the end of the game (you lose)"
            elif state.is_legal(letter):
                row, col = state.letter_to_cell(letter)
                meaning = f"take a counter from cell {letter} (row {row}, column {col})"
            else:
                meaning = f"cell {letter} is empty, so this is an illegal move and you lose"

            #The player confirms the move or signs again
            answer = input(f"Play {letter}: {meaning}? [RETURN = yes, n = sign again]: ")
            if answer.strip().lower() in ('', 'y', 'yes'):
                return letter

    #Closes the camera and any windows
    def close(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        cv2.destroyAllWindows()


#Removes quotes and backslashes from a file path dragged into the terminal
def clean_path(text):
    return text.strip().strip('"\'').replace('\\ ', ' ')


# -----------------------------------------------------------------------
# Task 8.6: Playing Hinger - the human (ASL signs) against our agent
# -----------------------------------------------------------------------

#State s1 from Figure 1.1
def start_board():
    return State([[1, 1, 0, 0, 1],
                  [1, 1, 0, 0, 0],
                  [0, 0, 1, 1, 1],
                  [0, 0, 0, 1, 1],
                  [0, 0, 0, 0, 1]])


def main(model_path, landmarker_path, camera_index, mode, agent_first):
    print("Loading the classifier and MediaPipe...")
    human = ASLPlayer(model_path, landmarker_path, camera_index)
    print(f"Loaded {type(human.model).__name__} from {model_path}")

    agent = Agent()
    #Sets the agent's search mode, as play() calls next_move() without one
    agent_next_move = agent.next_move
    agent.next_move = lambda state: agent_next_move(state, mode)

    print("Moves: sign A-Y to take a counter from that cell, sign Z to end the game.")
    print("Cells are lettered row by row: A B C D E on the top row, ..., U V W X Y on the bottom row.\n")
    #Uses play() from a3_game.py and always closes the camera at the end
    try:
        if agent_first:
            result = play(start_board(), agent, human)
        else:
            result = play(start_board(), human, agent)
    finally:
        human.close()
    print("Result:", result if result else "draw")


# -----------------------------------------------------------------------
# Task 8.7: tester() - These are all the tests
# -----------------------------------------------------------------------
def tester(model_path='models/best_model.pkl', landmarker_path='hand_landmarker.task'):
    import os
    import tempfile
    import numpy as np
    import pandas as pd
    from PIL import Image
    from training_and_optimisation import TEST_STUDENT

    player = ASLPlayer(model_path, landmarker_path)
    print("Classifier loaded:", type(player.model).__name__)

    #Test 1 - The game prepares the data the same way as training
   
    data = pd.read_csv('landmarks_raw.csv', dtype={'student_id': str})
    data = data[data['detected'] == 1].drop_duplicates(subset=FEATURE_COLS)
    unseen_person_rows = data[data['student_id'] == TEST_STUDENT]
    correct = sum(player.classify(list(row[FEATURE_COLS]))[0] == row['label']
                  for _, row in unseen_person_rows.iterrows())
    print(f"Unseen test person ({TEST_STUDENT}), classified through the game: "
          f"{correct}/{len(unseen_person_rows)} = {correct / len(unseen_person_rows):.3f} "
          f"(expected the same as test_accuracy in results/summary.csv)")

    #Test 2 - A missing file returns None
    print("Missing file (expected None):", player.get_move('no_such_image.jpg'))

    #Test 3 - An image with no hand returns None
    with tempfile.TemporaryDirectory() as folder:
        blank = os.path.join(folder, 'blank.jpg')
        Image.fromarray(np.full((256, 256, 3), 255, dtype=np.uint8)).save(blank)
        print("Image with no hand (expected None):", player.get_move(blank))

    #Test 4 - A wide camera frame is cropped to 256x256
    wide_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    print("16:9 frame -> square (expected (256, 256, 3)):", player.frame_to_square(wide_frame).shape)

    #Test 5 - A dragged-in file path is cleaned
    print("Clean path (expected 'my hand.jpg'):", repr(clean_path("'my\\ hand.jpg' ")))

    player.close()


#This runs the game only when the file is run directly not when it is imported
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Play Hinger using ASL hand signs")
    ap.add_argument("--model", default="models/best_model.pkl", help="trained classifier from Task 7")
    ap.add_argument("--landmarker", default="hand_landmarker.task", help="MediaPipe hand model")
    ap.add_argument("--camera", type=int, default=0, help="webcam number")
    ap.add_argument("--mode", default="alphabeta", choices=["minimax", "alphabeta", "mcts"],
                    help="search the agent uses")
    ap.add_argument("--agent-first", action="store_true", help="let the agent make the first move")
    ap.add_argument("--test", action="store_true", help="run tester() instead of playing")
    args = ap.parse_args()
    if args.test:
        tester(args.model, args.landmarker)
    else:
        main(args.model, args.landmarker, args.camera, args.mode, args.agent_first)
