"""
Hinger Project
Coursework 001 for: CMP-5058A Artificial Intelligence

Module: auto-crop.py

@author: B15 (100487471, 100464192, 100476374, 100464083)
@date:   24/11/2026


auto-crop.py - Task 4: Crop and resize raw ASL hand photos to the coursework format.

MediaPipe finds the hand (from its 21 landmarks); PIL does everything else:
EXIF rotation fix, square crop with a margin, padding at image edges, resize
to 256x256, and saving as {studentID}_{letter}_{n}.jpg in one folder per letter.

Expected input layout (raw photos, any names, any size):
    raw/A/*.jpg, raw/B/*.jpg, ... raw/Z/*.jpg

Usage:
    pip install mediapipe pillow numpy pillow-heif
    # download hand_landmarker.task from the MediaPipe Hand Landmarker docs page
    python auto-crop.py --raw "ASL handphoto" --out dataset \
                        --model hand_landmarker.task

The student ID is read from each filename (e.g. 100476374_A_1.heic).
--student-id is only needed for photos whose names don't start with one.

Any photo where no hand is detected is listed in failed.txt for manual cropping.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from pillow_heif import register_heif_opener

register_heif_opener()   # lets PIL open iPhone .heic photos

OUT_SIZE = 256        # coursework requirement: 256 x 256
MARGIN = 0.40         # extra space around the landmark box (landmarks sit inside the skin)
PAD_COLOUR = (255, 255, 255)   # plain white wall background
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".bmp"}


def make_detector(model_path):
    """Create a single-image MediaPipe hand landmarker (one hand only)."""
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,   # low threshold: fists (A, E, S, M, N) are hard
    )
    return vision.HandLandmarker.create_from_options(options)


def load_upright(path):
    """Open an image and apply its EXIF orientation (phone photos are often stored sideways)."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def hand_box(img, detector):
    """Return a square crop box (left, top, right, bottom) in pixels, or None if no hand."""
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(img))
    result = detector.detect(mp_img)
    if not result.hand_landmarks:
        return None

    w, h = img.size
    xs = [lm.x * w for lm in result.hand_landmarks[0]]   # landmarks are normalised 0..1
    ys = [lm.y * h for lm in result.hand_landmarks[0]]

    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2   # centre of the hand
    side = max(max(xs) - min(xs), max(ys) - min(ys)) * (1 + 2 * MARGIN)
    half = side / 2
    return (int(cx - half), int(cy - half), int(cx + half), int(cy + half))


def crop_with_padding(img, box):
    """Crop a square box; any part outside the photo is filled with PAD_COLOUR."""
    left, top, right, bottom = box
    side = right - left
    canvas = Image.new("RGB", (side, side), PAD_COLOUR)
    # paste the whole photo shifted so the box's top-left becomes (0, 0)
    canvas.paste(img, (-left, -top))
    return canvas


def student_id_for(photo, default_id):
    """Take the student ID from the start of the filename (e.g. 100476374_A_1.heic),
    falling back to --student-id when the filename doesn't start with one."""
    prefix = photo.stem.split("_")[0]
    if prefix.isdigit():
        return prefix
    if default_id is None:
        raise ValueError(f"{photo} has no student ID in its name - pass --student-id")
    return default_id


def process(raw_dir, out_dir, default_id, model_path, letters=None):
    detector = make_detector(model_path)
    failed = []

    for letter_dir in sorted(p for p in Path(raw_dir).iterdir() if p.is_dir()):
        letter = letter_dir.name.upper()
        if letters and letter not in letters:
            continue   # --letters given and this folder isn't one of them
        dest = Path(out_dir) / letter
        dest.mkdir(parents=True, exist_ok=True)

        photos = sorted(p for p in letter_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        counts = {}   # separate 1, 2, 3... numbering for each student
        for photo in photos:
            student_id = student_id_for(photo, default_id)
            img = load_upright(photo)
            box = hand_box(img, detector)
            if box is None:
                failed.append(str(photo))
                continue
            counts[student_id] = counts.get(student_id, 0) + 1
            n = counts[student_id]
            out = crop_with_padding(img, box).resize((OUT_SIZE, OUT_SIZE), Image.LANCZOS)
            out.save(dest / f"{student_id}_{letter}_{n}.jpg", quality=95)

        print(f"{letter}: {sum(counts.values())}/{len(photos)} cropped")

    Path(out_dir, "failed.txt").write_text("\n".join(failed))
    print(f"{len(failed)} photo(s) need manual cropping - see {out_dir}/failed.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--student-id", default=None,
                    help="only used for photos whose filename doesn't start with an ID")
    # default model path is next to this script, so it works from any folder
    ap.add_argument("--model", default=str(Path(__file__).parent / "hand_landmarker.task"))
    ap.add_argument("--letters", default=None,
                    help="only process these letters, e.g. A or ABC (default: all)")
    args = ap.parse_args()
    letters = set(args.letters.upper()) if args.letters else None
    process(args.raw, args.out, args.student_id, args.model, letters)