# train_eval.py - measure how well the face gate works on the public LFW dataset.
#
# Nothing is "trained" here: YuNet and SFace are ready-made models.
# What we learn from data is ONE number: the similarity threshold of the gate.
#
# Honest set-up (the lesson from version 1):
#   - We split by PERSON, not by photo. The people used to choose the threshold ("tune" half)
#     are never used to report results ("test" half). No person is in both halves.
#   - "Enrolled" people: 3 photos go into the gallery, up to 5 other photos are used as probes.
#   - "Strangers": people with only 1 photo in LFW. They are never enrolled, so the gate
#     must keep them out.
#
# Run:  python train_eval.py
# Output: results/metrics.json, results/threshold_curve.png, results/score_histogram.png

import json
import os
import random
import time

import cv2
import matplotlib
matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_lfw_people

from src.detect import load_detector, detect_faces, pick_center_face
from src.recognize import load_recognizer, face_embedding, DEFAULT_THRESHOLD

SEED = 42
DATA_HOME = "data"                    # LFW is downloaded here by scikit-learn (not in git)
RESULTS_DIR = "results"
MIN_PHOTOS_ENROLLED = 5               # a person needs at least 5 photos to be "enrolled"
ENROLL_PER_PERSON = 3                 # photos put in the gallery for each enrolled person
MAX_PROBES_PER_PERSON = 5             # limit, so people with 500 photos do not dominate
STRANGERS_PER_HALF = 1000             # one-photo people used as strangers in each half
MAX_FAR_TARGET = 0.01                 # gate rule: let in at most 1% of strangers
THRESHOLDS = np.round(np.arange(0.0, 1.0001, 0.01), 2)


# Download LFW with scikit-learn (first run only) and return the folder with the photos.
def download_lfw():
    # A small call just to make scikit-learn download and unpack the dataset.
    fetch_lfw_people(data_home=DATA_HOME, min_faces_per_person=70, resize=0.2)
    return os.path.join(DATA_HOME, "lfw_home", "lfw_funneled")


# Read the LFW folder: returns a dict name -> sorted list of photo paths.
def list_people(lfw_dir):
    people = {}
    for name in sorted(os.listdir(lfw_dir)):
        folder = os.path.join(lfw_dir, name)
        if os.path.isdir(folder):
            photos = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".jpg"))
            if photos:
                people[name] = photos
    return people


# Split people (not photos) into a "tune" half and a "test" half.
def split_people(people, seed=SEED):
    rng = random.Random(seed)
    enrolled = [n for n, p in people.items() if len(p) >= MIN_PHOTOS_ENROLLED]
    strangers = [n for n, p in people.items() if len(p) == 1]
    rng.shuffle(enrolled)
    rng.shuffle(strangers)
    half_e = len(enrolled) // 2
    tune = {"enrolled": enrolled[:half_e],
            "strangers": strangers[:STRANGERS_PER_HALF]}
    test = {"enrolled": enrolled[half_e:],
            "strangers": strangers[STRANGERS_PER_HALF:2 * STRANGERS_PER_HALF]}
    return tune, test


# For one half, decide which photos go into the gallery and which are probes.
# Returns two lists of (name, path, is_enrolled_person).
def gallery_and_probes(half, people, seed=SEED):
    rng = random.Random(seed)
    gallery, probes = [], []
    for name in half["enrolled"]:
        photos = list(people[name])
        rng.shuffle(photos)
        for path in photos[:ENROLL_PER_PERSON]:
            gallery.append((name, path, True))
        for path in photos[ENROLL_PER_PERSON:ENROLL_PER_PERSON + MAX_PROBES_PER_PERSON]:
            probes.append((name, path, True))
    for name in half["strangers"]:
        probes.append((name, people[name][0], False))
    return gallery, probes


# Detect the main face in each photo and make its embedding.
# Returns a dict path -> embedding (or None if no face was found) and the average time per photo.
def embed_photos(paths, detector, recognizer):
    embeddings = {}
    start = time.perf_counter()
    for i, path in enumerate(paths):
        image = cv2.imread(path)
        face = pick_center_face(detect_faces(detector, image), image)
        embeddings[path] = None if face is None else face_embedding(recognizer, image, face)
        if (i + 1) % 1000 == 0:
            print("  embedded", i + 1, "of", len(paths), "photos")
    seconds_per_photo = (time.perf_counter() - start) / max(len(paths), 1)
    return embeddings, seconds_per_photo


# Compare every probe with the gallery.
# Returns arrays: best score, best name is correct (bool), probe is an enrolled person (bool).
def score_probes(gallery, probes, embeddings):
    g_names = np.array([n for n, p, _ in gallery if embeddings[p] is not None])
    g_matrix = np.array([embeddings[p] for n, p, _ in gallery if embeddings[p] is not None])
    best_scores, correct_name, is_enrolled = [], [], []
    for name, path, enrolled in probes:
        if embeddings[path] is None:
            continue  # no face found; counted separately as a detection miss
        scores = g_matrix @ embeddings[path]  # cosine similarity with every gallery photo
        best = int(np.argmax(scores))
        best_scores.append(float(scores[best]))
        correct_name.append(bool(g_names[best] == name))
        is_enrolled.append(enrolled)
    return np.array(best_scores), np.array(correct_name), np.array(is_enrolled)


# Gate error rates at one threshold.
#   FAR (false accept rate)  = strangers let in / all strangers
#   FRR (false reject rate)  = enrolled people kept out (score below threshold) / all enrolled probes
#   wrong person rate        = enrolled people let in under someone else's name / all enrolled probes
#   accuracy                 = correct decisions / all probes
def rates_at_threshold(best_scores, correct_name, is_enrolled, threshold):
    accepted = best_scores >= threshold
    strangers = ~is_enrolled
    far = float(np.mean(accepted[strangers]))
    frr = float(np.mean(~accepted[is_enrolled]))
    wrong_person = float(np.mean(accepted[is_enrolled] & ~correct_name[is_enrolled]))
    correct = np.where(is_enrolled, accepted & correct_name, ~accepted)
    return {"threshold": float(threshold), "accuracy": round(float(np.mean(correct)), 4),
            "far": round(far, 4), "frr": round(frr, 4), "wrong_person_rate": round(wrong_person, 4)}


# Rates for every threshold in THRESHOLDS.
def threshold_curve(best_scores, correct_name, is_enrolled):
    return [rates_at_threshold(best_scores, correct_name, is_enrolled, t) for t in THRESHOLDS]


# Choose the lowest threshold whose FAR is at most MAX_FAR_TARGET (security first).
def choose_threshold(curve):
    for row in curve:
        if row["far"] <= MAX_FAR_TARGET:
            return row["threshold"]
    return 1.0


# Draw FAR, FRR and accuracy against the threshold.
def plot_threshold_curve(curve, chosen, path):
    t = [r["threshold"] for r in curve]
    plt.figure(figsize=(7, 4.5))
    plt.plot(t, [r["far"] for r in curve], label="False accept rate (strangers let in)")
    plt.plot(t, [r["frr"] for r in curve], label="False reject rate (enrolled kept out)")
    plt.plot(t, [r["accuracy"] for r in curve], label="Accuracy (all decisions)")
    plt.axvline(chosen, color="gray", linestyle="--", label="Chosen threshold = %.2f" % chosen)
    plt.xlabel("Similarity threshold")
    plt.ylabel("Rate")
    plt.title("LFW test people: gate error rates vs threshold")
    plt.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.08))
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


# Draw how the best-match scores of enrolled people and strangers are spread.
def plot_score_histogram(best_scores, correct_name, is_enrolled, chosen, path):
    plt.figure(figsize=(7, 4.5))
    bins = np.linspace(0.0, 1.0, 51)
    plt.hist(best_scores[is_enrolled & correct_name], bins=bins, alpha=0.6,
             label="Enrolled person, best match is themselves")
    plt.hist(best_scores[~is_enrolled], bins=bins, alpha=0.6, label="Stranger, best match in gallery")
    plt.axvline(chosen, color="gray", linestyle="--", label="Chosen threshold = %.2f" % chosen)
    plt.xlabel("Best cosine similarity")
    plt.ylabel("Number of probe photos")
    plt.title("LFW test people: best-match scores")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


# Run the whole evaluation and save the results.
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    lfw_dir = download_lfw()
    people = list_people(lfw_dir)
    tune, test = split_people(people)
    tune_gallery, tune_probes = gallery_and_probes(tune, people)
    test_gallery, test_probes = gallery_and_probes(test, people)
    print("People: %d enrolled + %d strangers (tune), %d enrolled + %d strangers (test)"
          % (len(tune["enrolled"]), len(tune["strangers"]), len(test["enrolled"]), len(test["strangers"])))

    detector, recognizer = load_detector(), load_recognizer()
    all_paths = sorted({p for _, p, _ in tune_gallery + tune_probes + test_gallery + test_probes})
    print("Embedding", len(all_paths), "photos on CPU ...")
    embeddings, sec_per_photo = embed_photos(all_paths, detector, recognizer)
    found = sum(e is not None for e in embeddings.values())

    # 1) Choose the threshold on the TUNE people only.
    tune_scores = score_probes(tune_gallery, tune_probes, embeddings)
    chosen = choose_threshold(threshold_curve(*tune_scores))

    # 2) Report on the TEST people only (never seen while choosing the threshold).
    test_scores = score_probes(test_gallery, test_probes, embeddings)
    test_curve = threshold_curve(*test_scores)
    best_scores, correct_name, is_enrolled = test_scores
    rank1 = float(np.mean(correct_name[is_enrolled]))

    metrics = {
        "dataset": "LFW (Labeled Faces in the Wild), funneled, via scikit-learn",
        "seed": SEED,
        "photos_embedded": len(all_paths),
        "face_detection_rate": round(found / len(all_paths), 4),
        "cpu_seconds_per_photo": round(sec_per_photo, 4),
        "test_set": {
            "enrolled_people": len(test["enrolled"]),
            "gallery_photos": len(test_gallery),
            "enrolled_probes": int(is_enrolled.sum()),
            "stranger_probes": int((~is_enrolled).sum()),
        },
        "threshold_rule": "lowest threshold with FAR <= %.0f%% on the tune people" % (MAX_FAR_TARGET * 100),
        "chosen_threshold": chosen,
        "test_at_chosen_threshold": rates_at_threshold(*test_scores, chosen),
        "test_at_opencv_default_0.363": rates_at_threshold(*test_scores, DEFAULT_THRESHOLD),
        "test_rank1_identification": round(rank1, 4),
    }
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    plot_threshold_curve(test_curve, chosen, os.path.join(RESULTS_DIR, "threshold_curve.png"))
    plot_score_histogram(best_scores, correct_name, is_enrolled, chosen,
                         os.path.join(RESULTS_DIR, "score_histogram.png"))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
