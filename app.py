# app.py - Streamlit web page for the face gate.
# Tabs: (1) Enroll + Recognize, (2) Gate demo, (3) Privacy mode.
# Privacy design: photos are only held in memory while a request runs.
# Enrolled faces are kept as 128 numbers (embeddings) in this browser session only.
# Nothing is written to disk. Refreshing the page forgets everything.
#
# Run:  streamlit run app.py

import json
import os
import threading

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.detect import load_detector, detect_faces, face_box
from src.recognize import load_recognizer, face_embedding, identify, DEFAULT_THRESHOLD
from src.gate import gate_decision, add_to_log

MAX_SIDE = 1280  # large photos are shrunk to this size first (faster, less memory)

st.set_page_config(page_title="Face Gate", page_icon="🚪", layout="wide")


# Load both models once and share them. The lock lets only one request use them at a time.
@st.cache_resource
def load_models():
    return load_detector(), load_recognizer(), threading.Lock()


# Read the threshold measured by train_eval.py (or the OpenCV default if it is missing).
@st.cache_data
def load_metrics():
    path = os.path.join("results", "metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# Turn uploaded or camera bytes into a BGR image (in memory only).
def bytes_to_image(file):
    data = np.frombuffer(file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return None
    scale = MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


# Show a "Upload / Camera" choice and return the chosen photo as a BGR image (or None).
def photo_input(key):
    source = st.radio("Photo source", ["Upload", "Camera"], horizontal=True, key=key + "_src")
    if source == "Upload":
        file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"], key=key + "_up")
    else:
        file = st.camera_input("Take a photo", key=key + "_cam")
    if file is None:
        return None
    image = bytes_to_image(file)
    if image is None:
        st.error("Could not read this file as an image.")
    return image


# Show a BGR image in Streamlit (Streamlit expects RGB).
def show(image_bgr, caption=None):
    st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption=caption, width="stretch")


# Draw a box and a label on every face; green for known faces, red for unknown.
def draw_labels(image_bgr, results):
    out = image_bgr.copy()
    for (x1, y1, x2, y2), name, score in results:
        color = (0, 170, 0) if name != "Unknown" else (0, 0, 220)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, "%s %.2f" % (name, score), (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out


# Find every face and return a list of (box, name, score).
def recognize_all(image_bgr, threshold):
    detector, recognizer, lock = load_models()
    results = []
    with lock:
        for face in detect_faces(detector, image_bgr):
            embedding = face_embedding(recognizer, image_bgr, face)
            name, score = identify(embedding, st.session_state.gallery, threshold)
            results.append((face_box(face, image_bgr), name, score))
    return results


# Blur one rectangle of the image so the face cannot be recognized.
def blur_box(image_bgr, box):
    x1, y1, x2, y2 = box
    region = image_bgr[y1:y2, x1:x2]
    if region.size == 0:
        return
    # Pixelate (shrink then enlarge), then blur, so no detail is left.
    small = cv2.resize(region, (8, 8), interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    image_bgr[y1:y2, x1:x2] = cv2.GaussianBlur(pixelated, (31, 31), 0)


# ---------- session memory (per browser tab, never saved) ----------
if "gallery" not in st.session_state:
    st.session_state.gallery = {}   # name -> list of embeddings
if "log" not in st.session_state:
    st.session_state.log = []       # list of gate decisions

metrics = load_metrics()
measured = metrics["chosen_threshold"] if metrics else DEFAULT_THRESHOLD

# ---------- sidebar ----------
st.sidebar.title("🚪 Face Gate")
threshold = st.sidebar.slider("Similarity threshold", 0.20, 0.80, float(measured), 0.01,
                              help="Higher = safer (fewer strangers let in) but more real people kept out.")
st.sidebar.caption("Measured on LFW test people: %.2f (FAR at most 1%% on the tune people)." % measured)
if metrics:
    m = metrics["test_at_chosen_threshold"]
    st.sidebar.markdown("**LFW test results at %.2f**  \nAccuracy %.1f%% · FAR %.1f%% · FRR %.1f%%"
                        % (m["threshold"], m["accuracy"] * 100, m["far"] * 100, m["frr"] * 100))
st.sidebar.info("Privacy: photos are processed in memory only and never saved. "
                "Enrolled faces are kept as numbers in this browser session and are "
                "forgotten when you refresh the page.")
if st.session_state.gallery:
    st.sidebar.write("Enrolled:", ", ".join("%s (%d)" % (n, len(e)) for n, e in st.session_state.gallery.items()))
    if st.sidebar.button("Forget all enrolled faces"):
        st.session_state.gallery = {}
        st.rerun()

st.title("Face Gate: detect → recognize → rule check → open")
tab1, tab2, tab3 = st.tabs(["1. Enroll + Recognize", "2. Gate demo", "3. Privacy mode"])

# ---------- tab 1: enroll and recognize ----------
with tab1:
    left, right = st.columns(2)
    with left:
        st.subheader("Enroll a person")
        st.caption("One clear face per photo. Add 2-3 photos per person for better results.")
        name = st.text_input("Name", key="enroll_name").strip()
        image = photo_input("enroll")
        if image is not None and st.button("Enroll this face", disabled=not name):
            detector, recognizer, lock = load_models()
            with lock:
                faces = detect_faces(detector, image)
                if len(faces) == 1:
                    embedding = face_embedding(recognizer, image, faces[0])
            if len(faces) != 1:
                st.error("Found %d faces. Please use a photo with exactly one face." % len(faces))
            else:
                st.session_state.gallery.setdefault(name, []).append(embedding)
                st.success("Enrolled %s (%d photo(s))." % (name, len(st.session_state.gallery[name])))
    with right:
        st.subheader("Recognize")
        image = photo_input("recognize")
        if image is not None:
            if not st.session_state.gallery:
                st.warning("Nobody is enrolled yet, so every face will be 'Unknown'.")
            results = recognize_all(image, threshold)
            show(draw_labels(image, results), "%d face(s) found" % len(results))
            for _, n, s in results:
                st.write("- **%s** (best similarity %.3f)" % (n, s))

# ---------- tab 2: gate demo ----------
with tab2:
    st.subheader("Automated gate")
    st.caption("Rules: exactly one face → similarity ≥ threshold → person on the allow-list → OPEN.")
    names = list(st.session_state.gallery.keys())
    allow_list = st.multiselect("Allow-list (who may enter)", names, default=names)
    image = photo_input("gate")
    if image is not None and st.button("Check at gate"):
        detector, recognizer, lock = load_models()
        with lock:
            decision = gate_decision(detector, recognizer, image, st.session_state.gallery,
                                     allow_list, threshold)
        add_to_log(st.session_state.log, decision)
        if decision["decision"] == "OPEN":
            st.success("✅ GATE OPEN - welcome, %s (similarity %.3f)" % (decision["name"], decision["score"]))
        else:
            st.error("⛔ DENIED - %s" % decision["reason"])
    if st.session_state.log:
        log_df = pd.DataFrame(st.session_state.log)
        st.dataframe(log_df.iloc[::-1], width="stretch", hide_index=True)
        st.download_button("Download log (CSV)", log_df.to_csv(index=False), "gate_log.csv", "text/csv")
        if st.button("Clear log"):
            st.session_state.log = []
            st.rerun()

# ---------- tab 3: privacy mode ----------
with tab3:
    st.subheader("Privacy mode: blur everyone who is not enrolled")
    st.caption("Useful before sharing a group photo: enrolled people stay visible, all other faces are blurred.")
    image = photo_input("privacy")
    if image is not None:
        results = recognize_all(image, threshold)
        blurred = image.copy()
        hidden = 0
        for box, n, _ in results:
            if n == "Unknown":
                blur_box(blurred, box)
                hidden += 1
        show(blurred, "%d face(s) found, %d blurred" % (len(results), hidden))
        ok, png = cv2.imencode(".png", blurred)
        if ok:
            st.download_button("Download blurred photo", png.tobytes(), "blurred.png", "image/png")
