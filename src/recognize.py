# recognize.py - turn a face into 128 numbers (an "embedding") with OpenCV's SFace model,
# then compare embeddings to decide who the person is.
# Two photos of the same person give embeddings that point in a similar direction.

import numpy as np
import cv2

from src.detect import get_model_file

SFACE_FILE = "face_recognition_sface_2021dec.onnx"
SFACE_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_recognition_sface/" + SFACE_FILE)

# Default similarity threshold. Two faces with cosine similarity at or above this
# number are treated as the same person. train_eval.py measures a better value on LFW
# and saves it in results/metrics.json; the app reads it from there.
DEFAULT_THRESHOLD = 0.363  # value suggested by the OpenCV SFace example


# Load the SFace recognizer once.
def load_recognizer():
    path = get_model_file(SFACE_FILE, SFACE_URL)
    return cv2.FaceRecognizerSF.create(path, "")


# Make the embedding for one detected face.
# alignCrop uses the 5 face points to rotate and crop the face to 112x112 pixels.
# The result is scaled to length 1, so a dot product equals cosine similarity.
def face_embedding(recognizer, image_bgr, face):
    aligned = recognizer.alignCrop(image_bgr, face)
    feature = recognizer.feature(aligned).flatten().astype(np.float32)
    return feature / np.linalg.norm(feature)


# Cosine similarity of two length-1 embeddings: 1 = same direction, 0 = unrelated.
def similarity(embedding_a, embedding_b):
    return float(np.dot(embedding_a, embedding_b))


# Compare one face with every enrolled person.
# gallery is a dict: name -> list of embeddings (one per enrolled photo).
# Returns (best_name, best_score). A person's score is the best match over their photos.
def best_match(embedding, gallery):
    best_name = None
    best_score = -1.0
    for name, embeddings in gallery.items():
        for enrolled in embeddings:
            score = similarity(embedding, enrolled)
            if score > best_score:
                best_name = name
                best_score = score
    return best_name, best_score


# Decide who the face is. Returns (name, score); name is "Unknown" below the threshold.
def identify(embedding, gallery, threshold):
    name, score = best_match(embedding, gallery)
    if name is None or score < threshold:
        return "Unknown", score
    return name, score
