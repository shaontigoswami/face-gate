# detect.py - find faces in a photo with OpenCV's YuNet face detector.
# YuNet is a small, fast face detector (about 0.2 MB) that runs on CPU.

import os
import urllib.request

import cv2
import numpy as np

# Hide OpenCV's harmless info/warning messages; show real errors only.
try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass

# Folder where the model files are kept (downloaded once, not stored in git).
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/" + YUNET_FILE)

# A face box is kept only if the detector is at least this sure (0 to 1).
SCORE_THRESHOLD = 0.8


# Download a model file into the models folder if it is not there yet. Returns its path.
def get_model_file(file_name, url):
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, file_name)
    if not os.path.exists(path):
        print("Downloading", file_name, "...")
        temp_path = path + ".part"
        urllib.request.urlretrieve(url, temp_path)
        os.replace(temp_path, path)  # rename only after a full download
    return path


# Load the YuNet detector once.
def load_detector():
    path = get_model_file(YUNET_FILE, YUNET_URL)
    # (320, 320) is a starting input size; detect_faces() changes it for every photo.
    return cv2.FaceDetectorYN.create(path, "", (320, 320), SCORE_THRESHOLD)


# Find all faces in a BGR photo. Returns a list of rows, one per face.
# Each row has 15 numbers: x, y, w, h, 10 numbers for 5 face points
# (right eye, left eye, nose tip, right and left mouth corner) and the score.
def detect_faces(detector, image_bgr):
    height, width = image_bgr.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image_bgr)
    if faces is None:
        return []
    return [row for row in faces]


# Pick the face whose centre is closest to the centre of the photo (or None).
def pick_center_face(faces, image_bgr):
    if len(faces) == 0:
        return None
    height, width = image_bgr.shape[:2]
    best_face = None
    best_distance = None
    for face in faces:
        x, y, w, h = face[0], face[1], face[2], face[3]
        distance = np.hypot(x + w / 2 - width / 2, y + h / 2 - height / 2)
        if best_distance is None or distance < best_distance:
            best_face = face
            best_distance = distance
    return best_face


# Turn the 4 box numbers of a face into whole-number pixel corners that stay inside the photo.
def face_box(face, image_bgr):
    height, width = image_bgr.shape[:2]
    x1 = max(int(face[0]), 0)
    y1 = max(int(face[1]), 0)
    x2 = min(int(face[0] + face[2]), width)
    y2 = min(int(face[1] + face[3]), height)
    return x1, y1, x2, y2
