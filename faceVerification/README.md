# Face Verification with Presentation-Attack (Liveness) Detection

A computer-vision project for biometric identity verification and
attendance logging. The implemented LFW module detects and aligns faces,
extracts ArcFace embeddings, compares identities using cosine
similarity, and supports an encrypted face gallery with enrolment,
deletion, and attendance records.

> **Current scope:** This repository documents the work completed on the
> first dataset, **Labeled Faces in the Wild (LFW)**. The CelebA-Spoof
> and LCC-FASD dataset requirements from the project brief are outside
> the scope of this implementation and are not claimed as completed.

## 1. Project purpose

A face-recognition-only attendance system can be vulnerable to
presentation attacks: an individual may attempt to impersonate someone
by showing a printed photograph or an image on a screen to the camera.

The intended system combines two checks:

1.  **Face verification --- "Who does this face match?"** Compare the
    captured face with enrolled identities.
2.  **Liveness / anti-spoofing --- "Is this a live person?"** Determine
    whether the camera is seeing a genuine live face or a presentation
    attack.

Access should be granted only when both checks pass. The LFW work in
this repository implements and evaluates the face-verification component
and builds the kiosk/database scaffolding. A trained liveness model is
**not yet integrated**; the demo currently contains a dummy placeholder
and must not be treated as spoof protection.

## 2. Implemented scope: LFW

The notebook uses the LFW DeepFunneled images and the official View 2
verification pairs.

  Dataset property                               Value
  -------------------- -------------------------------
  Face images                                   13,233
  Identities                                     5,749
  Verification pairs                             6,000
  Evaluation folds                                  10
  Pairs per fold         600 (300 same, 300 different)

The task is **face verification**, not closed-set face classification.
For each pair, the system predicts whether both images belong to the
same identity.

## 3. Pipeline

``` text
Input face image / webcam frame
             |
             v
     Face detection (YuNet)
             |
             v
  Five-point landmark alignment
             |
             v
  112 x 112 aligned face crop
             |
             v
 ArcFace embedding extraction
      (512-dimensional vector)
             |
             v
     Cosine similarity
             |
             v
 Compare with selected threshold
             |
       +-----+------+
       |            |
    Match        No match
       |            |
  Recognised     Unknown /
  identity       rejected
       |
       v
 Attendance event logging
```

For the eventual full anti-spoofing system, a trained liveness check
must also be run and both liveness and identity verification must pass
before granting access.

## 4. Techniques and components

  -----------------------------------------------------------------------
  Component               Technique /             Purpose
                          implementation          
  ----------------------- ----------------------- -----------------------
  Face detection          YuNet                   Detect face bounding
                                                  boxes and five facial
                                                  landmarks

  Detector baseline       Haar Cascade            Classical detector used
                                                  for comparison

  Face alignment          Five-point landmark     Normalize rotation,
                          alignment with a        scale, and position
                          similarity transform    

  Face embedding          ArcFace ResNet-50       Generate
                          (`w600k_r50`)           512-dimensional
                                                  identity features

  Lightweight embedding   ArcFace MobileFaceNet   Lower-cost embedding
  option                  (`w600k_mbf`)           extraction for kiosk
                                                  speed

  Similarity              Cosine similarity       Measure similarity
                                                  between two normalized
                                                  embeddings

  Verification threshold  10-fold                 Select threshold using
                          cross-validation        training folds and
                                                  evaluate on the
                                                  held-out fold

  Open-set evaluation     Gallery matching and    Reject identities not
                          rejection threshold     enrolled in the gallery

  Privacy                 Fernet encryption       Encrypt stored face
                                                  embeddings

  Attendance              CSV logging             Record ID, timestamp,
                                                  match score, liveness
                                                  score field, and
                                                  decision
  -----------------------------------------------------------------------

### Face alignment

YuNet returns five landmarks. The notebook estimates a similarity
transform to map those landmarks to a canonical 112 × 112 face template.
It also compares aligned and unaligned crops to measure the value of
alignment.

### ArcFace embeddings

The ArcFace model converts each aligned face into a 512-dimensional
feature vector. The vectors are L2-normalized. Similarity is calculated
using their dot product, which is equivalent to cosine similarity for
normalized vectors.

### Threshold-based verification

A pair is treated as a match when its cosine similarity is at or above
the selected threshold. The notebook uses 10-fold cross-validation: each
fold is evaluated using a threshold selected from the other nine folds.
The saved mean threshold for aligned verification is approximately
0.213.

### Open-set recognition

The gallery stores enrolled identity embeddings. A captured embedding is
compared with gallery embeddings; the highest-scoring identity is
accepted only if its score passes the configured threshold. Otherwise,
the person is rejected as unknown.

## 5. Results recorded in the notebook

### Face detector comparison

  Detector         Central-face detection rate   Mean time per image
  -------------- ----------------------------- ---------------------
  Haar Cascade                           98.5%               20.1 ms
  YuNet                                  99.9%                4.4 ms

### Alignment ablation and verification

  Evaluation                                      Result
  --------------------------------- --------------------
  Aligned verification accuracy       **99.83% ± 0.18%**
  Unaligned verification accuracy         98.68% ± 0.71%
  Aligned TAR at FAR = 1%             **99.80% ± 0.31%**
  Aligned mean threshold                           0.213
  Open-set DIR at 1% false alarm                  99.48%

### Runtime

  Measurement                                     Result
  ------------------------------------------- ----------
  Full face pipeline speed without liveness     18.1 FPS

The speed result was measured in the notebook environment on CPU and
excludes liveness inference. Re-measure it on the target laptop before
making a hardware-specific performance claim.

### Interpretation

-   YuNet was both faster and more accurate than the Haar baseline in
    the recorded LFW detector experiment.
-   Landmark-based alignment improved verification accuracy compared
    with unaligned face crops.
-   The aligned ArcFace pipeline exceeded the LFW View 2 accuracy and
    TAR targets stated in the project brief.
-   The open-set experiment rejected all 60 unknown test images in the
    recorded run.
-   These results apply to the LFW experiments and evaluation protocol
    described above. They do not establish performance against
    printed-photo or screen-replay attacks.

## 6. Kiosk and privacy features

The local webcam kiosk (`kiosk_demo.py`) includes:

-   Webcam capture at a requested 640 × 480 resolution.
-   YuNet face detection and alignment.
-   Face embedding extraction and gallery matching.
-   Enrolment using multiple captured samples (five samples in the
    demo).
-   Delete-my-data functionality, including removal of the person's
    attendance rows.
-   Timestamped CSV attendance logging.
-   Encrypted embedding gallery storage.

The database stores embeddings rather than original face images. The
encryption key is stored locally in `kiosk.key`, while the encrypted
gallery is stored in `gallery.enc`. Protect the key and local machine:
anyone who obtains both the key and encrypted database may be able to
decrypt the gallery.

### Important liveness limitation

The current `kiosk_demo.py` defines `dummy_liveness()` and returns a
constant spoof probability of `0.05`. This is only a placeholder that
simulates a live result. It does **not** detect photographs, screens, or
other presentation attacks.

Before using this as an actual secure attendance or access-control
system, replace the placeholder with a properly trained and validated
anti-spoofing model and connect its inference function to the kiosk. Do
not describe the current demo as having working liveness detection.

## 7. Repository files

``` text
.
├── README.md
├── kiosk_demo.py
└── notebook56ad230579.ipynb
```

-   `notebook56ad230579.ipynb` --- LFW dataset exploration, detector
    comparison, alignment, ArcFace embeddings, verification evaluation,
    open-set experiment, speed evaluation, and encrypted-gallery
    demonstration.
-   `kiosk_demo.py` --- local webcam kiosk and encrypted face database
    implementation.
-   `README.md` --- project overview, methods, scope, and recorded
    results.

## 8. Requirements

The local kiosk uses Python and the following packages:

``` bash
pip install numpy opencv-python onnxruntime cryptography
```

The notebook additionally uses:

``` bash
pip install pandas matplotlib scipy scikit-learn tqdm
```

The notebook was developed for a Kaggle environment with the LFW dataset
mounted under `/kaggle/input`. The kiosk script is intended to run
locally on a computer with a working webcam.

## 9. Running the notebook

1.  Open `notebook56ad230579.ipynb` in Kaggle or a compatible Jupyter
    environment.
2.  Attach the LFW DeepFunneled dataset at the path expected by the
    notebook, or update the `BASE` variable to its location.
3.  Enable internet access if the pretrained ONNX model files need to be
    downloaded.
4.  Run the notebook cells in order.
5.  Review the generated figures and `lfw_results.json` output.

The notebook caches extracted embeddings in its working directory so
that interrupted embedding extraction can be resumed.

## 10. Running the webcam kiosk

Run locally, not in Kaggle:

``` bash
python kiosk_demo.py
```

The script attempts to download the required YuNet and ArcFace ONNX
model files on first run. Allow webcam access.

Keyboard controls:

  Key   Action
  ----- ---------------------------------------------------
  `e`   Enrol the person currently in front of the camera
  `d`   Delete an identity and its attendance rows
  `q`   Quit the kiosk

Use consenting participants only. The current script uses the dummy
liveness placeholder described above; it is suitable only for testing
the face-verification flow, not for secure anti-spoofing.

## 11. Limitations and future work

-   Integrate a real trained liveness / presentation-attack detection
    model.
-   Evaluate presentation attacks using the appropriate anti-spoofing
    datasets and protocols before claiming anti-spoofing performance.
-   Test the complete pipeline on the target laptop, including liveness
    inference, to confirm the required real-time speed.
-   Validate thresholds on representative deployment data; LFW results
    may not generalize to a different camera, environment, or
    population.
-   Review model and dataset licences before redistribution or
    commercial deployment.

## 12. Model and data usage notice

The notebook comments identify the downloaded InsightFace pretrained
models as **non-commercial research use only**. Check and comply with
the applicable model, code, and dataset licences and terms before
publishing model weights, redistributing assets, or using the project
commercially.

Do not commit downloaded model weights, private face images, real
attendance records, encryption keys, or personal biometric data to
GitHub. Add local data and model directories to `.gitignore`.

## 13. Disclaimer

This is an academic / prototype project, not a certified security or
attendance product. The LFW verification results are not evidence of
liveness detection accuracy. A real deployment requires a trained
anti-spoofing component, robust testing, informed consent, secure key
management, and privacy review.
