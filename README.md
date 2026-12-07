# Hinger Game with Sign Language

CMP-6058A Artificial Intelligence, Coursework 001. Group B15 (100487471, 100464192, 100476374, 100464083).

Part 1 is the Hinger board game, this has the game state, our AI agent that plays it and the game itself. Part 2 is a classifier that recognises American Sign Language (ASL) letters from photos of a hand, so a human can play Hinger against our agent by signing their moves.

## Files

- `a1_state.py` - Task 1, the State class for the board (regions, hingers, move cost, legal moves and successors)
- `a2_agent.py` - Task 2, the Agent class that chooses moves with minimax, alpha-beta or Monte Carlo Tree Search
- `a3_game.py` - Task 3, `play()` runs a full game between two agents or humans and also counts the moves and times each player (Task 3b)
- `extract_features.py` - Task 5, finds the 21 MediaPipe hand landmarks in every photo and saves them to `landmarks_raw.csv`
- `preprocessing.py` - Task 6, cleans the data (noise, duplicates, label encoding, outliers), normalises the hand and makes the 52 features
- `data_analysis.py` - Task 6, the data analysis and the evidence for our cleaning and feature choices, saved in `results/task6/`
- `knn.py` - Task 7, our own k-Nearest Neighbours classifier
- `training_and_optimisation.py` - Task 7, trains, tunes and compares kNN, Decision Tree and MLP and saves the models and results
- `a3_advGame.py` - Task 8, plays Hinger against our agent using ASL hand signs from the webcam or image files
- `live_test.py` - an extra tool we made to test the classifier live with the webcam
- `landmarks_raw.csv` - the extracted feature data, 1241 photos with 63 landmark values each
- `requirements.txt` - the Python packages we used

## Setup

We wrote and tested the code with Python 3.12.

1. Make an environment and install the packages:

   ```bash
   conda create -n AI-CW "python=3.12" -y
   conda activate AI-CW
   pip install -r requirements.txt
   ```

2. Download the MediaPipe hand model into the project folder. This is needed for `extract_features.py`, `a3_advGame.py` and `live_test.py`:

   ```bash
   curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
   ```

   On Windows you can also open the link in a browser and save the file in the project folder.

3. The photos (our collected data) go in a `dataset/` folder with a folder for each letter, so `dataset/A/`, `dataset/B/` and so on. We cropped every photo manually to a 256x256 square around the hand and named them `{studentID}_{letter}_{n}.jpg`. The photos are only needed if you want to run `extract_features.py` again because the extracted data is already in `landmarks_raw.csv`.

All the commands below are run from the project folder.

## Part 1: Hinger

Each file runs its own tester when it is run directly:

```bash
python a1_state.py
python a2_agent.py
python a3_game.py
```

- `a1_state.py` tests the State class on the boards from the brief
- `a2_agent.py` tests the agent and compares how many states minimax and alpha-beta look at and how long they take
- `a3_game.py` plays test games (agent vs agent, illegal moves, Z, a draw and scoring)

Every test prints the result next to what we expected. The agent uses alpha-beta by default with a search depth of 3.

In `play()` if a player is `None` then it is a human who types their moves. A letter from A-Y takes a counter from that cell and Z ends the game, the player who types Z loses. An illegal move also ends the game and the other player wins. After every move it prints the cost, hinger bonus, scores and number of moves, and at the end it prints the number of moves made and the total time each player used.

## Part 2: ASL classifier

These are run in this order. Steps 2 and 3 only need `landmarks_raw.csv` so step 1 can be skipped.

1. `python extract_features.py` - Task 5, makes `landmarks_raw.csv` from the photos
2. `python data_analysis.py` - Task 6, saves the analysis in `results/task6/`
3. `python training_and_optimisation.py` - Task 7, saves the models in `models/` and the results in `results/`
4. `python a3_advGame.py` - Task 8, plays the game

Some notes:

- `extract_features.py` can be given `--data` for the photo folder (default `dataset`) and `--out` for the CSV file (default `landmarks_raw.csv`).
- `training_and_optimisation.py` takes a few minutes. It keeps student 100487471 out of training so we can test on someone the classifier has never seen. Each classifier is tuned with 5-fold cross-validation on the other three students and the best one is saved as `models/best_model.pkl`. We used a fixed seed so it gives the same results every time.
- Training and the game both use `make_features()` from `preprocessing.py` so the game always gets the same features as training.

### Results

| Classifier | Cross-validation accuracy (tuned) | Accuracy on the unseen student |
|---|---|---|
| kNN | 0.925 | 0.843 |
| Decision Tree | 0.887 | 0.778 |
| MLP | 0.957 | 0.899 |

The MLP got the best results so it is the classifier used in the game. All the results (precision, recall, F1 and the best hyperparameters) are in `results/summary.csv`, and the confusion matrices and plots are in `results/`.

## Part 2: Playing Hinger with ASL signs (Task 8)

```bash
python a3_advGame.py
python a3_advGame.py --agent-first
python a3_advGame.py --mode mcts
python a3_advGame.py --test
```

- With no options you move first against the alpha-beta agent
- `--agent-first` lets the agent make the first move
- `--mode` picks the agent's search, `minimax`, `alphabeta` or `mcts`
- `--test` runs the tester, this doesn't need a camera
- `--camera 1` uses a different webcam and `--model models/kNN.pkl` uses a different classifier

On your turn:

1. Press RETURN to open the camera or type the path of an image of your sign.
2. If you use the camera, make the sign inside the square and press RETURN (or SPACE) to take the picture. ESC cancels it.
3. It shows the letter it recognised and what that move would do. Press RETURN to play it or type `n` to sign again.

Signing A-Y takes a counter from that cell. The cells are lettered row by row so A B C D E is the top row and U V W X Y is the bottom row. Signing Z ends the game. The game starts on board s1 from Figure 1.1 in the brief.

## Extra: live classifier test

```bash
python live_test.py
```

This shows the predicted letter for every camera frame. Press a letter key from A-Z to say which letter you are signing and every frame with a hand is checked against it. Press 0 to stop checking and ESC to quit. The accuracy for each letter is printed and saved to `results/live_accuracy.csv`.
