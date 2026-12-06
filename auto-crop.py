"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: auto-crop.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   24/11/2026
"""

#This is a tool we used to get our own photos ready for the dataset (Task 4)
#It finds the hand with MediaPipe, crops a square around it, resizes it to 256x256
#and saves it as {studentID}_{letter}_{n}.jpg in a folder for each letter
#Run: python auto-crop.py --raw "ASL handphoto" --out dataset --model hand_landmarker.task
#Any photo where no hand is found is listed in failed.txt so it can be cropped by hand

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from pillow_heif import register_heif_opener

#This lets PIL open the iPhone .heic photos
register_heif_opener()

#The brief asks for 256x256 images
OUT_SIZE = 256
#Extra space around the hand because the landmarks sit inside the edge of the hand
MARGIN = 0.40
#White is used to fill any part of the square that is outside the photo
PAD_COLOUR = (255, 255, 255)
#These are the types of image file that are read
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".bmp"}


#This creates the MediaPipe hand detector, it looks for one hand in each photo
def make_detector(model_path):
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        #A lower confidence helps find the fist letters (A, E, S, M, N) which are harder to detect
        min_hand_detection_confidence=0.3,
    )
    return vision.HandLandmarker.create_from_options(options)


#This opens a photo the right way up because phone photos are often stored sideways
def load_upright(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


#This returns a square box around the hand (left, top, right, bottom) or None if no hand is found
def hand_box(img, detector):
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(img))
    result = detector.detect(mp_img)
    if not result.hand_landmarks:
        return None

    w, h = img.size
    #MediaPipe gives fractions of the image so this changes them into pixel positions
    xs = [lm.x * w for lm in result.hand_landmarks[0]]
    ys = [lm.y * h for lm in result.hand_landmarks[0]]

    #The box is centred on the hand and made bigger by the margin
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    side = max(max(xs) - min(xs), max(ys) - min(ys)) * (1 + 2 * MARGIN)
    half = side / 2
    return (int(cx - half), int(cy - half), int(cx + half), int(cy + half))


#This crops the square box and fills any part outside the photo with white
def crop_with_padding(img, box):
    left, top, right, bottom = box
    side = right - left
    canvas = Image.new("RGB", (side, side), PAD_COLOUR)
    #Pastes the photo moved so the top left of the box becomes (0, 0)
    canvas.paste(img, (-left, -top))
    return canvas


#This gets the student ID from the start of the file name (e.g. 100476374_A_1.heic)
#If the name doesn't start with one it uses --student-id instead
def student_id_for(photo, default_id):
    prefix = photo.stem.split("_")[0]
    if prefix.isdigit():
        return prefix
    if default_id is None:
        raise ValueError(f"{photo} has no student ID in its name - pass --student-id")
    return default_id


#This goes through every letter folder, crops every photo and saves it in the dataset
def process(raw_dir, out_dir, default_id, model_path, letters=None):
    detector = make_detector(model_path)
    failed = []

    for letter_dir in sorted(p for p in Path(raw_dir).iterdir() if p.is_dir()):
        letter = letter_dir.name.upper()
        #Skips the letters that weren't asked for with --letters
        if letters and letter not in letters:
            continue
        dest = Path(out_dir) / letter
        dest.mkdir(parents=True, exist_ok=True)

        photos = sorted(p for p in letter_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        #Each student's photos are numbered 1, 2, 3... separately
        counts = {}
        for photo in photos:
            student_id = student_id_for(photo, default_id)
            img = load_upright(photo)
            box = hand_box(img, detector)
            #Photos with no hand are saved in a list to be cropped by hand
            if box is None:
                failed.append(str(photo))
                continue
            counts[student_id] = counts.get(student_id, 0) + 1
            n = counts[student_id]
            out = crop_with_padding(img, box).resize((OUT_SIZE, OUT_SIZE), Image.LANCZOS)
            out.save(dest / f"{student_id}_{letter}_{n}.jpg", quality=95)

        print(f"{letter}: {sum(counts.values())}/{len(photos)} cropped")

    #Saves the list of photos that need cropping by hand
    Path(out_dir, "failed.txt").write_text("\n".join(failed))
    print(f"{len(failed)} photo(s) need manual cropping - see {out_dir}/failed.txt")


#This runs process only when the file is run directly not when it's imported
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--student-id", default=None,
                    help="only used for photos whose filename doesn't start with an ID")
    #The MediaPipe model is next to this file so it works from any folder
    ap.add_argument("--model", default=str(Path(__file__).parent / "hand_landmarker.task"))
    ap.add_argument("--letters", default=None,
                    help="only process these letters, e.g. A or ABC (default: all)")
    args = ap.parse_args()
    letters = set(args.letters.upper()) if args.letters else None
    process(args.raw, args.out, args.student_id, args.model, letters)