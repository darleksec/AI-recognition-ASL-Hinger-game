# Hinger Game with Sign Language (CMP-5058A)

## Teammate setup, in order

1. **Accept your invite.** GitHub emails it. You can also find it at github.com/notifications. Until you accept, you can't see the private repo.

2. **Install the tools:**
   - Miniforge (conda)
   - GitHub Desktop, signed in to your GitHub account
   - VS Code, plus the Python extension from Microsoft. Search "Python" in the Extensions tab.

3. **Clone the repo.** In GitHub Desktop: File → Clone Repository → choose `AI-recognition-ASL-Hinger-game` → Clone.

   > **If you cloned before 24 Nov 2026, delete your copy and clone again.** The repo history was rewritten to remove the photos. Pulling into an old clone, or pushing from one, brings them back.

4. **Build the environment.** In Terminal (Mac) or Miniforge Prompt (Windows):

   ```bash
   conda create -n AI-CW "python=3.12" -y
   conda activate AI-CW
   cd path/to/AI-recognition-ASL-Hinger-game
   pip install -r requirements.txt
   ```

5. **Download the hand model.** `hand_landmarker.task` isn't stored in Git. From the project folder:

   ```bash
   curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
   ```

   On Windows, you can also open that URL in a browser and save the file in the project folder.

6. **Get the dataset.** The photos aren't stored in Git because they contain student IDs and are too large. Download `dataset 2.zip` from https://drive.google.com/file/d/1v_VJyuu0ep3DJZq5raSSUVBubUpIicqm/view?usp=sharing and unzip it in the project folder, so you end up with `dataset/A/...`, `dataset/B/...` and so on.

7. **Open the project in VS Code.** In GitHub Desktop, use Repository → Open in Visual Studio Code.

8. **Select the interpreter.** Press Ctrl+Shift+P (Cmd+Shift+P on Mac) → Python: Select Interpreter → choose **AI-CW**. This is the step people forget. If a terminal starts installing or *building* packages (`cmake`, `clang`), it's using the wrong Python. Press Ctrl+C and run `conda activate AI-CW`.

9. **Check it works.** Run this in VS Code's terminal:

   ```bash
   python -c "import mediapipe, sklearn, pillow_heif, os; assert os.path.exists('hand_landmarker.task'), 'model missing'; assert os.path.isdir('dataset'), 'dataset missing'; print('ready')"
   ```

   If it prints `ready`, you can start working.

## Data pipeline

Run these from the project folder with `AI-CW` activated.

| Step | Command | Input → output |
|---|---|---|
| 1. Crop raw photos (only if you have new raw photos) | `python auto-crop.py --raw "ASL handphoto" --out dataset` | `ASL handphoto/<letter>/*.heic` → `dataset/<letter>/<id>_<letter>_<n>.jpg` (256×256) |
| 2. Extract landmarks (Task 5) | `python extract_features.py --data dataset --out landmarks_raw.csv` | `dataset/` → `landmarks_raw.csv` |
| 3. Data analysis and feature engineering evidence (Task 6) | `python data_analysis.py` | `landmarks_raw.csv` → `results/task6/` |
| 4. Train, tune and compare classifiers (Task 7) | `python training_and_optimisation.py` | `landmarks_raw.csv` → `models/*.pkl`, `results/` |
| 5. Play Hinger with ASL signs (Task 8) | `python a3_advGame.py` (`--test` runs the tester) | `models/best_model.pkl` |

The cleaning and feature steps (noise, duplicates, label encoding, outliers, normalising, the 52 engineered features) are in `preprocessing.py`. Training and the game both call `make_features()` from there, so they always use the same features.

Notes on `auto-crop.py`:
- Add `--letters A` (or `--letters ABC`) to process only those letters, which is useful for a quick test.
- The student ID is read from the start of each raw filename (`100476374_A_1.heic`). `--student-id` is only needed for photos named something like `IMG_001.heic`.
- It never modifies `ASL handphoto/`. It rebuilds the output folder, so running it again overwrites `dataset/`.
- Photos where no hand was found are listed in `dataset/failed.txt` so you can crop them by hand.

## What is not in Git

These are listed in `.gitignore`, so each machine needs its own copy:

| Path | How to get it |
|---|---|
| `ASL handphoto/` | Raw photos. Only needed to re-crop; ask the photo owner. |
| `dataset/` | Unzip `dataset.zip` from the shared drive (step 6). |
| `hand_landmarker.task` | Download it (step 5). |

Don't commit photos, zips or model files. GitHub rejects any file over 100 MB, and the photos contain student IDs.
