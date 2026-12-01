# gate.py - the "automated gate" rules: detect -> recognize -> rule check -> OPEN or DENIED -> log.
# The log is a plain list of dicts kept in memory. It stores no photos.

from datetime import datetime

from src.detect import detect_faces
from src.recognize import face_embedding, identify


# Apply the gate rules to one photo and return a decision dict.
# Rules, in order:
#   1. Exactly one face must be in the photo (0 or 2+ faces -> DENIED).
#   2. The face must match an enrolled person with similarity >= threshold.
#   3. That person must be on the allow-list.
def gate_decision(detector, recognizer, image_bgr, gallery, allow_list, threshold):
    faces = detect_faces(detector, image_bgr)
    name = ""
    score = None

    if len(faces) == 0:
        decision, reason = "DENIED", "No face found"
    elif len(faces) > 1:
        decision, reason = "DENIED", str(len(faces)) + " faces found (one person at a time)"
    else:
        embedding = face_embedding(recognizer, image_bgr, faces[0])
        name, score = identify(embedding, gallery, threshold)
        if name == "Unknown":
            decision, reason = "DENIED", "Face not recognized"
        elif name not in allow_list:
            decision, reason = "DENIED", name + " is not on the allow-list"
        else:
            decision, reason = "OPEN", "Recognized and allowed"

    return {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "decision": decision,
        "name": name,
        "score": None if score is None else round(score, 3),
        "threshold": round(threshold, 3),
        "reason": reason,
    }


# Add one decision to the log list (newest last).
def add_to_log(log, decision):
    log.append(decision)
    return log
