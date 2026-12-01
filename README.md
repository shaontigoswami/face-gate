# Face Gate: face recognition for an automated gate

**Live demo:** (coming soon)

A small, CPU-only face recognition system with an automated gate:

**detect face → recognize → rule check → "gate opens" → log**

It also has a **privacy mode** that blurs every face that is not enrolled.

## The problem

Offices, labs and hostels often want a door that opens for known people without cards or keys.
To do this, a system must:
1. find the face in a camera image,
2. decide who it is, or that it is a **stranger**,
3. let in only allowed people, and log every attempt.

A false accept (a stranger gets in) is worse than a false reject (a known person has to try again).
So the system must be measured honestly, with the right metrics.

## Method

| Step | What happens | Tool |
|---|---|---|
| Detect | Find faces: box + 5 face points (eyes, nose, mouth corners) | OpenCV **YuNet** (0.2 MB ONNX model) |
| Align + embed | Straighten and crop the face to 112×112, turn it into 128 numbers (an *embedding*) | OpenCV **SFace** (37 MB ONNX model) |
| Recognize | Cosine similarity between the new face and every enrolled photo; best match wins | numpy |
| Rule check | Exactly one face → similarity ≥ threshold → person on the allow-list | `src/gate.py` |
| Decide + log | OPEN or DENIED, with time, name, score and reason | `src/gate.py`, app log (CSV download) |

No neural network is trained here. The one value learned from data is the **similarity threshold**.

### Honest evaluation (`train_eval.py`)
- Dataset: **LFW** (Labeled Faces in the Wild), downloaded with scikit-learn.
- **Split by person, not by photo.** People are split into a *tune* half, used only to choose the threshold, and a *test* half, used only to report results. No person is in both halves.
- **Enrolled people** have at least 5 photos in LFW. 3 photos go into the gallery and up to 5 other photos are used as probes (test photos).
- **Strangers** have only 1 photo in LFW. They are never enrolled, and the gate must keep them out.
- Threshold rule: the lowest threshold with **FAR ≤ 1%** on the tune people.

## Results (real run, LFW test people)

Test set: 212 enrolled people (636 gallery photos), 816 enrolled probes and 1000 stranger probes.
These people were not used to choose the threshold.

| Threshold | Accuracy | FAR (strangers let in) | FRR (enrolled kept out) | Wrong-person accepts |
|---|---|---|---|---|
| **0.45** (chosen on tune people) | **99.17%** | **0.40%** | **1.23%** | 0.12% |
| 0.363 (OpenCV's suggested value) | 80.67% | 34.80% | 0.12% | 0.25% |

- Rank-1 identification (is the best match the right person, ignoring the threshold): **99.63%**
- YuNet found a face in 4,899 of 4,899 evaluation photos (100%).
- CPU time per photo (detect + embed): about 7–21 ms on my laptop, depending on the run.
- Full numbers are in [results/metrics.json](results/metrics.json).

![Threshold curve](results/threshold_curve.png)
![Score histogram](results/score_histogram.png)

**Why OpenCV's 0.363 fails here:** that value was chosen for 1-to-1 checks ("are these two photos the same person?").
A gate compares a stranger with *every* enrolled photo and keeps the best score.
The more photos in the gallery, the higher a stranger's best score gets by chance.
On the test strangers, the share above 0.363 grows with the gallery size:

| Gallery photos | 3 | 30 | 150 | 636 |
|---|---|---|---|---|
| Share of strangers above 0.363 | 0.3% | 1.6% | 12.3% | 34.8% |

So the threshold must be measured for the gallery size you plan to use.

## Lesson from version 1

My first version trained a small CNN on webcam photos of 2 people: 1000 frames each from one session.
The frames were shuffled and split randomly, and the reported validation accuracy was **100%** (train accuracy 99%).
On separate photos, the same model still mixed up the two people.

The reason was **data leakage**. Neighbouring video frames are near-copies, so almost every test frame had a twin in the training set.
The test measured memory, not recognition.

A small experiment in the notebook shows this:
- A photo and a fake "next frame" (shifted 2 px, slightly brighter) have similarity **0.989**.
- Two *different* photos of the same person have similarity **0.743**.
- On 50 LFW people, a "leaky" gallery gave **100%** accuracy and an honest gallery gave **96%**.

Version 2 fixes this by splitting by person and using a public dataset.

## Privacy design

- No personal photos are used or published. Evaluation uses only the public LFW dataset, and it is not stored in this repo.
- The app processes photos **in memory only**. Nothing is written to disk.
- Enrolled faces are kept only as 128-number embeddings, in your browser session. Refreshing the page forgets them. There is also a "Forget all enrolled faces" button.
- The gate log stores time, decision, name, score and reason. It stores **no images**.
- **Privacy mode** blurs every face that is not enrolled. In my test photo, the blurred face could no longer even be detected.

## Limitations

- LFW is mostly clear, frontal news photos of public figures. A real gate camera (bad light, side angles, masks, motion blur) will be harder, so expect higher error rates.
- Some LFW people may also be in the data SFace was trained on, which can make the results look better than they are.
- **No liveness check:** a printed photo or a phone screen could fool the gate. Do not use this as real security.
- The threshold depends on the gallery size (see above). The app lets you adjust it.
- Accuracy across age, gender and skin tone was not measured. Face recognition systems are known to be uneven across groups.
- This is an educational demo, not a product.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python train_eval.py              # downloads LFW (~1 min) and the models, then evaluates (~2 min on CPU)
streamlit run app.py              # opens the web app
```

The model files are downloaded into `models/` on first use.
Python 3.12 or newer is needed (tested on 3.14).
On Streamlit Community Cloud, choose Python 3.12+ in "Advanced settings".

## Project files

```
src/detect.py      YuNet face detection
src/recognize.py   SFace embeddings, cosine similarity, threshold
src/gate.py        gate rules and log
train_eval.py      LFW evaluation, split by person -> results/
app.py             Streamlit app: Enroll + Recognize, Gate demo, Privacy mode
results/           metrics.json and plots from train_eval.py
```

## Credits

- **YuNet** face detector, OpenCV Zoo (MIT license). Wu et al., "YuNet: A Tiny Millisecond-level Face Detector", *Machine Intelligence Research*, 2023.
- **SFace** face recognizer, OpenCV Zoo (Apache 2.0 license). Zhong et al., "SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition", *IEEE Transactions on Image Processing*, 2021.
- **LFW** dataset. Huang, Ramesh, Berg and Learned-Miller, "Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments", University of Massachusetts Amherst, Technical Report 07-49, 2007. Downloaded with `sklearn.datasets.fetch_lfw_people`.
- Built with OpenCV, NumPy, pandas, scikit-learn, Matplotlib and Streamlit.
