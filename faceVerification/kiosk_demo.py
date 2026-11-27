"""
kiosk_demo.py  –  Live Face Verification + Liveness Kiosk
Run this on your laptop (NOT on Kaggle).
Requires: webcam + the models will be downloaded automatically the first time.
"""

import os, io, csv, time, zipfile, shutil, fnmatch, datetime, urllib.request, warnings
from pathlib import Path
import numpy as np
import cv2
import onnxruntime as ort
from cryptography.fernet import Fernet

warnings.filterwarnings("ignore")
ort.set_default_logger_severity(3)
np.random.seed(42)

# ============================================================
# 1. Local folders (everything stays on your machine)
# ============================================================
WORK = Path("./kiosk_workdir")          # models + encrypted gallery will be here
WORK.mkdir(exist_ok=True)
INPUT = WORK                            # we search here for models

# ============================================================
# 2. Model download helpers (same logic as notebook Cell 5)
# ============================================================
_CACHE = {}

def find_local(pattern, max_depth=6):
    if _CACHE.get(pattern) is not None:
        return _CACHE[pattern]
    for root in [str(WORK), str(INPUT)]:
        for dp, dn, fn in os.walk(root):
            if dp[len(root):].count(os.sep) >= max_depth:
                dn[:] = []
            for f in fn:
                if fnmatch.fnmatch(f, pattern):
                    _CACHE[pattern] = Path(dp) / f
                    return _CACHE[pattern]
    return None

def need(pattern, url=None):
    hit = find_local(pattern)
    if hit:
        return hit
    if url:
        try:
            dst = WORK / url.split("/")[-1]
            print(f"Downloading {url.split('/')[-1]} ...")
            urllib.request.urlretrieve(url, dst)
            _CACHE[pattern] = dst
            return dst
        except Exception as e:
            print("Download failed:", e)
    raise FileNotFoundError(f"'{pattern}' not found. Check your internet connection.")

def get_onnx(onnx_name, zip_name, zip_url):
    hit = find_local(onnx_name)
    if hit:
        return hit
    z = need(zip_name, zip_url)
    zipfile.ZipFile(z).extractall(WORK / zip_name.replace(".zip", ""))
    _CACHE.pop(onnx_name, None)
    return find_local(onnx_name)

# ============================================================
# 3. Face detector – YuNet (Cell 5)
# ============================================================
YUNET = need(
    "face_detection_yunet*.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
print("YuNet:", YUNET)

yunet = cv2.FaceDetectorYN.create(str(YUNET), "", (250, 250), 0.6, 0.3, 5000)

def _pick_central(boxes, w, h):
    d = [np.hypot(b[0] + b[2]/2 - w/2, b[1] + b[3]/2 - h/2) for b in boxes]
    return int(np.argmin(d))

def yunet_detect(img, largest=False):
    h, w = img.shape[:2]
    yunet.setInputSize((w, h))
    _, f = yunet.detect(img)
    if f is None:
        return None
    k = int(np.argmax(f[:, 2] * f[:, 3])) if largest else _pick_central(f[:, :4], w, h)
    return f[k, :4], f[k, 4:14].reshape(5, 2).astype(np.float32)

# ============================================================
# 4. 5-point alignment (Cell 7)
# ============================================================
ARC_DST = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041]
], dtype=np.float32)

def align_face(img, lmk, size=112):
    M, _ = cv2.estimateAffinePartial2D(lmk, ARC_DST, method=cv2.LMEDS)
    return cv2.warpAffine(img, M, (size, size), borderValue=0)

# ============================================================
# 5. ArcFace embedders (Cell 8)
# ============================================================
class Embedder:
    def __init__(self, path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count()
        so.log_severity_level = 3
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name

    def __call__(self, faces):
        blob = cv2.dnn.blobFromImages(
            faces, 1/127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        try:
            out = self.s.run(None, {self.inp: blob})[0]
        except Exception:
            out = np.concatenate([self.s.run(None, {self.inp: b[None]})[0] for b in blob])
        return out / np.linalg.norm(out, axis=1, keepdims=True)

# MobileFaceNet is preferred for real-time speed
try:
    MBF_ONNX = get_onnx(
        "w600k_mbf.onnx", "buffalo_s.zip",
        "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
    )
    emb_mbf = Embedder(MBF_ONNX)
    print("ArcFace MobileFaceNet loaded")
except Exception as e:
    print("MobileFaceNet failed, falling back to ResNet-50:", e)
    R50_ONNX = get_onnx(
        "w600k_r50.onnx", "buffalo_l.zip",
        "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
    )
    emb_mbf = Embedder(R50_ONNX)

# ============================================================
# 6. Encrypted FaceDB (Cell 19)
# ============================================================
class FaceDB:
    """Stores ONLY encrypted embeddings (never face images)."""
    def __init__(self, folder):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keyf = self.dir / "kiosk.key"
        self.dbf  = self.dir / "gallery.enc"
        self.logf = self.dir / "attendance.csv"

        if not self.keyf.exists():
            self.keyf.write_bytes(Fernet.generate_key())
        self.fer = Fernet(self.keyf.read_bytes())

        self.ids, self.E = [], np.zeros((0, 512), np.float32)
        if self.dbf.exists():
            z = np.load(io.BytesIO(self.fer.decrypt(self.dbf.read_bytes())), allow_pickle=False)
            self.ids = z["ids"].astype(str).tolist()
            self.E   = z["E"]

    def _save(self):
        b = io.BytesIO()
        np.savez(b, ids=np.array(self.ids, dtype=str), E=self.E)
        self.dbf.write_bytes(self.fer.encrypt(b.getvalue()))

    def enroll(self, pid, embeddings):
        e = np.mean(embeddings, 0)
        e = (e / np.linalg.norm(e)).astype(np.float32)
        if pid in self.ids:
            self.E[self.ids.index(pid)] = e
        else:
            self.ids.append(pid)
            self.E = np.vstack([self.E, e[None]])
        self._save()

    def identify(self, emb, thr):
        if not self.ids:
            return None, -1.0, False
        s = self.E @ emb
        k = int(s.argmax())
        return self.ids[k], float(s[k]), bool(s[k] >= thr)

    def log(self, pid, match_score, liveness_score, decision):
        new = not self.logf.exists()
        with open(self.logf, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["id", "timestamp", "match_score", "liveness_score", "decision"])
            w.writerow([
                pid,
                datetime.datetime.now().isoformat(timespec="seconds"),
                f"{match_score:.4f}",
                "" if liveness_score is None else f"{liveness_score:.4f}",
                decision
            ])

    def delete_my_data(self, pid):
        if pid in self.ids:
            k = self.ids.index(pid)
            self.ids.pop(k)
            self.E = np.delete(self.E, k, 0)
            self._save()
        if self.logf.exists():
            import pandas as pd
            d = pd.read_csv(self.logf, dtype=str)
            d[d["id"] != pid].to_csv(self.logf, index=False)
        return pid not in self.ids

    def wipe_all(self):
        shutil.rmtree(self.dir, ignore_errors=True)

# ============================================================
# 7. Kiosk function (Cell 20)
# ============================================================
def run_kiosk(db, embedder, liveness_fn=None, thr=0.35, live_thr=0.5,
              allow_no_liveness=False, cam=0):
    """
    thr          : cosine similarity threshold (typical good value ~0.30-0.40)
    live_thr     : spoof probability threshold (higher = more strict)
    allow_no_liveness : set True only for quick testing without a liveness model
    """
    cap = cv2.VideoCapture(cam)
    cap.set(3, 640)
    cap.set(4, 480)

    last_t, fps, frame_i = time.time(), 0.0, 0
    state = ("", (255, 255, 255))

    print("\n=== Kiosk started ===")
    print("Keys:  e = enrol   d = delete-my-data   q = quit")
    print("Press 'e' while looking at the camera to enrol yourself.\n")

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        frame_i += 1
        det = yunet_detect(frame, largest=True)

        if det is not None and frame_i % 5 == 0:          # every 5th frame → ≥10 FPS
            box, lmk = det
            face = align_face(frame, lmk)

            spoof = None if liveness_fn is None else float(liveness_fn(face))

            if liveness_fn is None and not allow_no_liveness:
                state = ("NO LIVENESS MODEL: access denied", (0, 0, 255))
            elif spoof is not None and spoof >= live_thr:
                state = (f"SPOOF ({spoof:.2f}): denied", (0, 0, 255))
                db.log("spoof", 0.0, spoof, "denied")
            else:
                pid, s, acc = db.identify(embedder([face])[0], thr)
                if acc:
                    state = (f"GRANTED {pid} ({s:.2f})", (0, 200, 0))
                    db.log(pid, s, spoof, "granted")
                else:
                    state = (f"UNKNOWN ({s:.2f}): denied", (0, 0, 255))
                    db.log("unknown", s, spoof, "denied")

        if det is not None:
            b = det[0].astype(int)
            cv2.rectangle(frame, (b[0], b[1]), (b[0]+b[2], b[1]+b[3]), state[1], 2)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6)
        last_t = now

        cv2.putText(frame,
                    f"{state[0]}  |  {fps:.1f} FPS  |  e=enrol d=delete q=quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, state[1], 1)

        cv2.imshow("Kiosk", frame)
        k = cv2.waitKey(1) & 0xFF

        if k == ord("q"):
            break

        if k == ord("e") and det is not None:
            pid = input("Enrol as ID (consenting team member only): ").strip()
            if pid:
                samples = []
                print("Capturing 5 samples...")
                for _ in range(5):
                    ok, fr = cap.read()
                    d = yunet_detect(fr, largest=True)
                    if ok and d is not None:
                        samples.append(embedder([align_face(fr, d[1])])[0])
                    time.sleep(0.15)
                if samples:
                    db.enroll(pid, np.array(samples))
                    print(f"✓ Enrolled '{pid}'")
                else:
                    print("✗ No faces captured")

        if k == ord("d"):
            pid = input("ID to delete (embedding + log rows): ").strip()
            print("Deleted:", db.delete_my_data(pid))

    cap.release()
    cv2.destroyAllWindows()
    print("Kiosk closed.")

# ============================================================
# 8. Main – start the kiosk
# ============================================================
if __name__ == "__main__":
    # ---- Liveness model (REQUIRED for the real project) ----
    # Replace this with your real CelebA-Spoof / anti-spoof model.
    # The function must take a BGR face image (112x112) and return
    # a spoof probability in [0, 1].

    def dummy_liveness(face_bgr):
        """Placeholder – always says 'live'. Replace with your real model!"""
        return 0.05          # low spoof probability → treated as live

    # For a real submission you MUST plug in a trained liveness model.
    # Example:
    #   liveness_model = ort.InferenceSession("your_antispoof.onnx")
    #   def my_liveness(face):
    #       ... preprocess ...
    #       return float(liveness_model.run(...)[0])

    db = FaceDB("kiosk_data")          # encrypted gallery folder

    run_kiosk(
        db,
        embedder=emb_mbf,
        liveness_fn=dummy_liveness,    # <-- replace with real model later
        thr=0.35,                      # cosine threshold (tune if needed)
        live_thr=0.5,
        allow_no_liveness=False,       # keep False for the real demo
        cam=0                          # change to 1 if you have multiple cameras
    )