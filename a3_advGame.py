"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: a3_advGame.py
Task 8: play Hinger with ASL hand signs instead of typing the move.

How it works
------------
The human player is an ASLPlayer object. play() from a3_game.py already asks
any non-human player for its move with next_move(state), so the Part 1 game
loop (turns, scoring, hinger bonus, Z, illegal moves) is reused unchanged.
Only how the human chooses a move is new:

    image file or camera snapshot
        -> MediaPipe: 21 landmarks = 63 numbers (x, y, z)  (same as extract_features.py)
        -> make_features(): same preprocessing as training (preprocessing.py)
        -> trained classifier (loaded ONCE, kept in memory)
        -> letter 'A'-'Z' -> Hinger move: 'A'-'Y' = a cell, 'Z' = declare the end

Usage:
    python a3_advGame.py                                   # best model, human moves first
    python a3_advGame.py --model models/kNN.pkl         # play with another classifier
    python a3_advGame.py --agent-first --mode mcts         # agent starts, MCTS agent
    python a3_advGame.py --test                            # run tester()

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

IMAGE_SIZE = 256            # the training photos were square crops resized to 256x256
ENTER_KEYS = (13, 10, 32)   # RETURN (13 on Mac/Windows, 10 on some Linux builds) or SPACE
ESC_KEY = 27

# Pairs of landmarks joined by a line when the hand is drawn on the camera preview
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


# -----------------------------------------------------------------------
# ASLPlayer - a human player who makes moves with ASL hand signs
# -----------------------------------------------------------------------
class ASLPlayer:

    # -------------------------------------------------------------------
    # Task 8.1: Load the trained classifier and MediaPipe ONCE.
    # They stay in memory for the whole game, so no turn has to reload them.
    # -------------------------------------------------------------------
    def __init__(self, model_path, landmarker_path, camera_index=0, name='Human (ASL)'):
        self.name = name                                # play() prints this name
        #The trained classifier from Task 7, saved with pickle ('rb' = read binary)
        with open(model_path, 'rb') as file:
            self.model = pickle.load(file)
        self.detector = make_detector(landmarker_path)  # same MediaPipe settings as extract_features.py
        self.camera_index = camera_index
        self.camera = None                              # opened the first time it is needed, then kept open

    # -------------------------------------------------------------------
    # Landmarks -> letter
    # -------------------------------------------------------------------
    def classify(self, values):
        """63 raw MediaPipe values -> (letter, confidence).
        Applies exactly the same make_features() as training, so the classifier
        sees features in the same form it was trained on."""
        features = [make_features(values)]
        letter = str(self.model.predict(features)[0])
        confidence = None
        if hasattr(self.model, 'predict_proba'):
            confidence = max(self.model.predict_proba(features)[0])
        return letter, confidence

    # -------------------------------------------------------------------
    # Camera -> landmarks
    # -------------------------------------------------------------------
    def frame_to_square(self, frame):
        """Centre-crop a camera frame to a square and resize it to 256x256.

        This matches how the training photos were made (square crop around
        the hand, 256x256). It matters because MediaPipe gives x as a fraction
        of the image WIDTH and y as a fraction of the HEIGHT: on a 16:9 frame
        every x distance would be squashed to 9/16 of its true size compared
        with the square training photos, and normalise() cannot undo that."""
        h, w = frame.shape[:2]
        side = min(h, w)
        top, left = (h - side) // 2, (w - side) // 2
        square = frame[top:top + side, left:left + side]
        return cv2.resize(square, (IMAGE_SIZE, IMAGE_SIZE))

    def landmarks_from_frame(self, frame_bgr):
        """Same as extract_features.landmarks_from_image(), for a camera frame.
        Returns (detected, 63 values, landmark objects or None)."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)   # OpenCV uses BGR, MediaPipe expects RGB
        result = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.hand_landmarks:
            return 0, [0.0] * (3 * N_LANDMARKS), None
        landmarks = result.hand_landmarks[0]
        return 1, [c for lm in landmarks for c in (lm.x, lm.y, lm.z)], landmarks

    def open_camera(self):
        """Open the webcam the first time it is used. Returns True if it works."""
        if self.camera is None:
            self.camera = cv2.VideoCapture(self.camera_index)
            if not self.camera.isOpened():
                print(f"Could not open camera {self.camera_index}. Give an image file instead.")
                self.camera = None
                return False
        return True

    def snapshot(self):
        """Show a live preview and take a picture when RETURN or SPACE is pressed.

        The preview shows the square region that is used and the letter the
        classifier currently sees, so the player can adjust their hand before
        taking the picture. Returns (detected, 63 values); detected = 0 if
        the player cancelled with ESC or no hand was found."""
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

            # Detect on the UN-mirrored square image, the same way round as the training photos
            square = self.frame_to_square(frame)
            detected, values, landmarks = self.landmarks_from_frame(square)

            # Make a bigger copy just for display: draw the hand, then mirror it so
            # that moving your hand right moves it right on the screen
            preview = cv2.resize(square, (2 * IMAGE_SIZE, 2 * IMAGE_SIZE))
            if detected:
                self.draw_hand(preview, landmarks)
            preview = cv2.flip(preview, 1)
            if detected:
                letter, confidence = self.classify(values)
                text = letter if confidence is None else f"{letter}  {confidence:.0%}"
            else:
                text = "no hand"
            cv2.putText(preview, text, (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 0), 3)
            cv2.putText(preview, "RETURN = take picture   ESC = cancel", (15, 2 * IMAGE_SIZE - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
            cv2.imshow("ASL move", preview)

            key = cv2.waitKey(1) & 0xFF
            if key in ENTER_KEYS:
                break
            if key == ESC_KEY:
                detected = 0
                break

        cv2.destroyWindow("ASL move")
        cv2.waitKey(1)      # lets the window actually close on macOS
        return detected, values

    def draw_hand(self, image, landmarks):
        """Draw the 21 landmarks and the lines between them on the image."""
        h, w = image.shape[:2]
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for a, b in HAND_LINKS:
            cv2.line(image, points[a], points[b], (0, 200, 0), 2)
        for p in points:
            cv2.circle(image, p, 4, (0, 0, 255), -1)

    # -------------------------------------------------------------------
    # Task 8.2: get_move() - stored image OR camera -> recognised letter 'A'-'Z'
    # -------------------------------------------------------------------
    def get_move(self, source=None):
        """Recognise the ASL letter in one picture and return it as a move.

        source: the path of a stored image, or None to take a snapshot
                with the camera.
        Returns the letter 'A'-'Z', or None if no hand could be found
        (an all-zero vector is noise, as in Task 6, so it is never classified)."""
        if source is None:
            detected, values = self.snapshot()
        elif not Path(source).is_file():
            print(f"There is no image file called {source}")
            return None
        else:
            # The same function that built the training data, so the image is
            # read (including EXIF rotation) exactly as in training
            detected, values = landmarks_from_image(source, self.detector)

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
    # Task 8.3: next_move() - called by play() in a3_game.py on this player's turn
    # -------------------------------------------------------------------
    def next_move(self, state):
        """Ask for a picture until a hand is recognised and the player
        confirms the move, then return the letter to play.

        The confirmation step is there because the classifier is wrong for
        about 1 in 4 signs from a hand it has not seen before, and in Hinger
        an illegal move loses the game. The player can sign again instead of
        losing because of a recognition error."""
        while True:
            choice = input("Type an image filename, or press RETURN to use the camera: ")
            letter = self.get_move(clean_path(choice) or None)
            if letter is None:
                continue

            # Map the recognised letter to the Hinger move it stands for
            if letter == 'Z':
                meaning = "declare the end of the game (you lose)"
            elif state.is_legal(letter):
                row, col = state.letter_to_cell(letter)
                meaning = f"take a counter from cell {letter} (row {row}, column {col})"
            else:
                meaning = f"cell {letter} is empty, so this is an illegal move and you lose"

            answer = input(f"Play {letter}: {meaning}? [RETURN = yes, n = sign again]: ")
            if answer.strip().lower() in ('', 'y', 'yes'):
                return letter

    def close(self):
        """Release the camera and close any OpenCV windows."""
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        cv2.destroyAllWindows()


def clean_path(text):
    """Tidy a filename typed or dragged into the terminal: drag-and-drop adds
    quotes (Windows) or backslashes before spaces (macOS)."""
    return text.strip().strip('"\'').replace('\\ ', ' ')


# -----------------------------------------------------------------------
# Task 8.4: play a game - human (ASL signs) against our agent from Part 1
# -----------------------------------------------------------------------
def start_board():
    """State s1 from Figure 1.1, the same board used in Part 1."""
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
    # play() calls next_move(state) with no mode, so fix the agent's search mode here
    agent_next_move = agent.next_move
    agent.next_move = lambda state: agent_next_move(state, mode)

    print("Moves: sign A-Y to take a counter from that cell, sign Z to end the game.")
    print("Cells are lettered row by row: A B C D E on the top row, ..., U V W X Y on the bottom row.\n")
    try:
        if agent_first:
            result = play(start_board(), agent, human)
        else:
            result = play(start_board(), human, agent)
    finally:
        human.close()
    print("Result:", result if result else "draw")


# -----------------------------------------------------------------------
# tester() - checks that do not need a camera or a person
# -----------------------------------------------------------------------
def tester(model_path='models/best_model.pkl', landmarker_path='hand_landmarker.task'):
    import os
    import tempfile
    import numpy as np
    import pandas as pd
    from PIL import Image

    player = ASLPlayer(model_path, landmarker_path)
    print("Classifier loaded:", type(player.model).__name__)

    # 1. The game's preprocessing must match training: classifying the
    #    held-out student's rows of landmarks_raw.csv here should give the
    #    same test accuracy that training_and_optimisation.py reported.
    #    The rows are cleaned the same way as prepare() does in training, but
    #    classify() is given the RAW values, so it must make the features itself.
    #    (Training also removes outliers, but only from the training set, never the test set.)
    data = pd.read_csv('landmarks_raw.csv', dtype={'student_id': str})
    data = data[data['detected'] == 1].drop_duplicates(subset=FEATURE_COLS)
    test_student = data['student_id'].max()      # training holds out the last student by default
    test_rows = data[data['student_id'] == test_student]
    correct = sum(player.classify(list(row[FEATURE_COLS]))[0] == row['label']
                  for _, row in test_rows.iterrows())
    print(f"Held-out student {test_student}, via the game's pipeline: {correct}/{len(test_rows)} = "
          f"{correct / len(test_rows):.3f} (should equal test_accuracy in results/summary.csv)")

    # 2. A file that does not exist -> None, no crash
    print("Missing file (expected None):", player.get_move('no_such_image.jpg'))

    # 3. A picture with no hand in it (plain white, like the background wall) -> None
    with tempfile.TemporaryDirectory() as folder:
        blank = os.path.join(folder, 'blank.jpg')
        Image.fromarray(np.full((256, 256, 3), 255, dtype=np.uint8)).save(blank)
        print("Image with no hand (expected None):", player.get_move(blank))

    # 4. Camera frames are cropped to a 256x256 square like the training photos
    wide_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    print("16:9 frame -> square (expected (256, 256, 3)):", player.frame_to_square(wide_frame).shape)

    # 5. Dragged-in file paths are cleaned up
    print("Clean path (expected 'my hand.jpg'):", repr(clean_path("'my\\ hand.jpg' ")))

    player.close()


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
