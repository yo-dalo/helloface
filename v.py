#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Face Recognition - Raspberry Pi 3 (32-bit Raspberry Pi OS, kam RAM) version

Features:
  * Strict recognition (threshold + margin + multi-frame confirm + quality gate)
  * Confirm hone par image proof (frame + face crop + CSV log)
  * Har registered image ka embedding NumPy (.npy) cache mein save
  * Pi ke liye optimization:
      - detection chhote (320px) frame par, recognition full-res par
      - camera ek alag thread mein (hamesha latest frame, koi lag nahi)
      - ek camera mein ek hi (sabse bada) face process
      - numpy se fast matching, badi photos enrollment ke time resize
      - mpg123 (halka player) + internet na ho to espeak-ng fallback
      - GUI/window default mein band

DO CAMERAS:
  Camera 1 (--cam1)  ->  "Welcome, <naam>"
  Camera 2 (--cam2)  ->  "Goodbye, <naam>"
  Dono ke liye ek hi recognizer/database chalta hai (RAM kam lagti hai).

Chalane ke tareeke:
  python3 face_recognition_pi.py --list-cams                 # USB cameras ke index dekho
  python3 face_recognition_pi.py                             # cam1=USB 0 (welcome), cam2=USB 2 (goodbye)
  python3 face_recognition_pi.py --cam1 0 --cam2 2           # index khud chuno
  python3 face_recognition_pi.py --cam1 pi --cam2 0          # Pi Camera Module (welcome) + USB webcam (goodbye)
  python3 face_recognition_pi.py --cam2 none                 # ek hi camera: left=welcome, right=goodbye
  python3 face_recognition_pi.py --show           # camera window(s) dikhao (Q se band)
  python3 face_recognition_pi.py --rebuild        # NumPy cache dobara banao
  python3 face_recognition_pi.py --debug          # terminal mein score/status + ms dekho
  python3 face_recognition_pi.py --bench          # speed naapo (detect/recognize ms, confirm time)
"""

import os
import sys
import csv
import json
import time
import shutil
import queue
import hashlib
import importlib.util
import argparse
import threading
import subprocess
from collections import deque
from datetime import datetime

import cv2
import numpy as np

# gTTS ka import Pi par dheema hai (~1s), isliye sirf zarurat par hi import hoga
HAVE_GTTS = importlib.util.find_spec("gtts") is not None


# ==========================================
# ARGUMENTS
# ==========================================

parser = argparse.ArgumentParser(description="Face recognition (Raspberry Pi 3 optimized)")
parser.add_argument("--rebuild", action="store_true", help="NumPy embedding cache dobara banao")
parser.add_argument("--show", action="store_true", help="Camera window dikhao (default: nahi dikhti, isse speed zyada milti hai)")
parser.add_argument("--cam1", default="0",
                    help="Camera 1 = WELCOME. USB index (0,1,2..), 'pi' (Pi Camera Module) ya video file")
parser.add_argument("--cam2", default="2",
                    help="Camera 2 = GOODBYE. USB index, 'pi', video file, ya 'none' (ek hi camera: left=welcome, right=goodbye)")
parser.add_argument("--list-cams", action="store_true", help="Connected USB cameras ke index dikhao aur band ho jao")
parser.add_argument("--no-audio", action="store_true", help="Awaaz band (testing ke liye)")
parser.add_argument("--debug", action="store_true", help="Terminal mein detection status print karo")
parser.add_argument("--bench", action="store_true", help="Speed naapo (detect/recognize ms) aur band ho jao")
args = parser.parse_args()


if args.list_cams:
    # Ek USB webcam aksar 2 /dev/videoN banati hai (ek asli, ek metadata), isliye 2 webcam ke index 0 aur 2 hote hain
    print("USB cameras dhoondh raha hoon (index 0 se 9)...")
    _found = 0
    for _i in range(10):
        _cap = cv2.VideoCapture(_i, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(_i)
        if _cap.isOpened():
            _ok, _f = _cap.read()
            if _ok:
                print(f"  index {_i}: OK ({_f.shape[1]}x{_f.shape[0]})  ->  --cam1 {_i}  ya  --cam2 {_i}")
                _found += 1
            else:
                print(f"  index {_i}: khula, lekin frame nahi mila (metadata node?) - ise use mat karein")
        _cap.release()
    if not _found:
        print("  Koi camera nahi mila.")
    sys.exit(0)


# ==========================================
# PATHS (script ki folder ke hisaab se, taaki autostart mein bhi chale)
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def P(*parts):
    return os.path.join(BASE_DIR, *parts)


DETECTOR_MODEL = P("models", "yunet.onnx")
RECOGNIZER_MODEL = P("models", "sface.onnx")
FACES_DIR = P("faces")

AUDIO_CACHE_DIR = P("audio_cache")
CACHE_DIR = P("face_cache")                    # har image ka embedding .npy yahan
CACHE_META = os.path.join(CACHE_DIR, "meta.json")

PROOF_DIR = P("proof")
LOG_FILE = os.path.join(PROOF_DIR, "log.csv")

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

os.makedirs(AUDIO_CACHE_DIR, exist_ok=True)
os.makedirs(PROOF_DIR, exist_ok=True)

if not os.path.exists(DETECTOR_MODEL):
    raise FileNotFoundError(f"Model not found: {DETECTOR_MODEL}")
if not os.path.exists(RECOGNIZER_MODEL):
    raise FileNotFoundError(f"Model not found: {RECOGNIZER_MODEL}")
if not os.path.exists(FACES_DIR):
    raise FileNotFoundError(f"Faces folder not found: {FACES_DIR}")

if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
    raise RuntimeError(
        f"OpenCV {cv2.__version__} mein FaceDetectorYN / FaceRecognizerSF nahi hai.\n"
        "OpenCV 4.5.4 ya naya chahiye (sudo apt install python3-opencv  ya  "
        "pip3 install opencv-contrib-python-headless)."
    )


# ==========================================
# SETTINGS
# ==========================================

# --- Camera / speed (Pi 3 ke liye) ---
CAP_W, CAP_H = 1280, 720   # camera resolution (door ke face ke liye zyada pixels)
CAP_FPS = 10               # har camera ka fps (do cameras mein CPU/USB bachane ke liye kam rakha; processing waise bhi isse dheemi hai)
DETECT_WIDTH = 640         # detection is width par hogi (chhota = tez, bada = door tak)
MAX_FACES = 1              # ek frame mein sirf sabse bada face (recognition sabse bhaari kaam hai)

# --- Detection quality (pixels full-res frame ke hisaab se) ---
DETECT_CONF = 0.90         # YuNet detection confidence
MIN_FACE_SIZE = 36         # is se chhota face pehchana nahi ja sakta
MIN_SHARPNESS = 40.0       # blurry face ignore (112x112 crop par Laplacian variance)
EDGE_MARGIN = 5            # frame ke edge par kata hua face ignore

# --- Recognition strictness ---
STRICT_THRESHOLD = 0.50    # cosine score is se upar hona chahiye
MARGIN = 0.10              # best aur doosre person ke beech minimum gap
CONFIRM_FRAMES = 3         # itne lagatar processed frames mein same person verify ho
CONFIRM_AVG = 0.53         # in frames ka average score is se upar ho

# --- FAST confirm: bahut pakka match ho to sirf FAST_FRAMES frame mein hi confirm ---
# (score >= FAST_THRESHOLD aur doosre person se FAST_MARGIN aage, lagatar FAST_FRAMES baar)
# Pakka na ho (borderline score) to upar wala NORMAL confirm (CONFIRM_FRAMES) hi chalta hai.
FAST_THRESHOLD = 0.65
FAST_MARGIN = 0.20
FAST_FRAMES = 1            # 1 karne par sabse tez, lekin thoda kam safe
RESET_SECONDS = 4.0        # dobara announce karne se pehle gap

# --- Door ke face (6 ft se zyada) ---
FAR_FACE_PX = 90           # is se chhota face "door ka" maana jayega
FAR_SHARPNESS = 15.0       # chhota face bada karne par naram dikhta hai
FULL_SCAN_EVERY = 5        # baaki frames mein sirf pichle face ke aas-paas dhoondo (tez)

# --- Enrollment (faces/ folder) ---
ENROLL_CONF = 0.90         # sirf achhi registration photos use hon
ENROLL_MAX_SIDE = 800      # badi photo is size tak chhoti karke process (RAM bachti hai)

# --- Window ---
def display_available():
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


SHOW_WINDOW = args.show and display_available()   # default: koi GUI nahi
if args.show and not SHOW_WINDOW:
    print("[INFO] Display nahi mila, bina window ke chalega.")
print("[INFO] Bina window ke chal raha hai. Band karne ke liye Ctrl+C dabayein." if not SHOW_WINDOW
      else "[INFO] Window ke saath chal raha hai. Band karne ke liye Q dabayein.")

FONT = cv2.FONT_HERSHEY_SIMPLEX


def safe_name(name):
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)


# ==========================================
# AUDIO (BACKGROUND THREAD)
#   mp3 cache -> gTTS (internet) -> espeak-ng (offline fallback)
# ==========================================

AUDIO_ENABLED = not args.no_audio
audio_queue = queue.Queue()
audio_thread = None
PLAYER_CMD = None
ESPEAK_CMD = None
_tts_retry_after = 0.0      # internet fail hone par kuch der gTTS dobara try nahi karenge

if AUDIO_ENABLED:
    PLAYER_CMD = (
        shutil.which("mpg123")     # sabse halka, Pi par best
        or shutil.which("mpv")
        or shutil.which("ffplay")
        or shutil.which("cvlc")
    )
    ESPEAK_CMD = shutil.which("espeak-ng") or shutil.which("espeak")

    if not PLAYER_CMD and not ESPEAK_CMD:
        raise RuntimeError(
            "Koi audio player nahi mila. Terminal mein chalayein:\n"
            "  sudo apt install mpg123 espeak-ng"
        )
    if not HAVE_GTTS and not ESPEAK_CMD:
        print("[WARN] gTTS install nahi hai aur espeak-ng bhi nahi: awaaz nahi aayegi.")


def make_mp3(text, path):
    """gTTS se mp3 banata hai. Safe: adhoori file kabhi final naam par nahi rehti."""
    global _tts_retry_after

    if not HAVE_GTTS or time.time() < _tts_retry_after:
        return False

    tmp = f"{path}.{threading.get_ident()}.tmp"
    try:
        from gtts import gTTS
        gTTS(text=text, lang="en", slow=False).save(tmp)
        os.replace(tmp, path)
        return True
    except Exception as e:
        print("[AUDIO] gTTS fail (internet?):", e)
        _tts_retry_after = time.time() + 60
        if os.path.exists(tmp):
            os.remove(tmp)
        return False


def play_mp3(path):
    name = os.path.basename(PLAYER_CMD)

    if name == "mpg123":
        cmd = [PLAYER_CMD, "-q", path]
    elif name == "mpv":
        cmd = [PLAYER_CMD, "--no-video", "--really-quiet", path]
    elif name == "ffplay":
        cmd = [PLAYER_CMD, "-nodisp", "-autoexit", "-loglevel", "quiet", path]
    else:  # cvlc
        cmd = [PLAYER_CMD, "--play-and-exit", "--quiet", path]

    subprocess.run(cmd, check=False, stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def audio_worker():
    while True:
        item = audio_queue.get()

        if item is None:
            audio_queue.task_done()
            break

        text, path, play = item

        try:
            have_mp3 = os.path.exists(path) and os.path.getsize(path) > 0

            if not have_mp3:
                have_mp3 = make_mp3(text, path)

            if play:
                if have_mp3 and PLAYER_CMD:
                    play_mp3(path)
                elif ESPEAK_CMD:
                    subprocess.run([ESPEAK_CMD, text], check=False, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print("Audio Error:", e)

        audio_queue.task_done()


def enqueue_audio(text, path, play=True):
    if AUDIO_ENABLED:
        audio_queue.put((text, path, play))


if AUDIO_ENABLED:
    audio_thread = threading.Thread(target=audio_worker, daemon=True)
    audio_thread.start()


# ==========================================
# INIT MODELS
# ==========================================

detector = cv2.FaceDetectorYN.create(
    DETECTOR_MODEL, "", (DETECT_WIDTH, 240), DETECT_CONF, 0.3, 100,
    cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
)

recognizer = cv2.FaceRecognizerSF.create(
    RECOGNIZER_MODEL, "", cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
)


# ==========================================
# NUMPY EMBEDDING CACHE
# ==========================================
#   faces/Rahul/a.jpg           -> aapki photo
#   face_cache/Rahul/a.jpg.npy  -> us photo ka embedding (1x128 float32)
#   face_cache/meta.json        -> model signature
#
#   * Nayi image  -> sirf uska embedding banta hai aur .npy save hota hai
#   * Koi nayi image nahi -> sab kuch .npy se load (detection/recognition model nahi chalta)
#   * Image delete -> uska .npy bhi delete
#   * Model/settings badle -> cache khud dobara banta hai
#   * TIP: cache PC par bana ke face_cache/ folder Pi par copy kar sakte hain

def file_fingerprint(path):
    """Size + pehle 1MB ka hash (copy karne par mtime badal jata hai, isliye mtime nahi)."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read(1024 * 1024))
    return f"{os.path.getsize(path)}-{h.hexdigest()[:12]}"


def cache_signature():
    return {
        "recognizer": file_fingerprint(RECOGNIZER_MODEL),
        "detector": file_fingerprint(DETECTOR_MODEL),
        "enroll_conf": ENROLL_CONF,
        "enroll_max_side": ENROLL_MAX_SIDE,
        "far_copy": 48,
    }


def prepare_cache_dir():
    sig = cache_signature()

    if args.rebuild and os.path.isdir(CACHE_DIR):
        shutil.rmtree(CACHE_DIR)
        print("[CACHE] --rebuild: purana cache delete kiya.")

    if os.path.isdir(CACHE_DIR):
        old = None
        if os.path.exists(CACHE_META):
            try:
                with open(CACHE_META) as f:
                    old = json.load(f)
            except Exception:
                old = None

        if old != sig:
            shutil.rmtree(CACHE_DIR)
            print("[CACHE] Model/settings badle (ya pehli baar), cache dobara banega.")

    os.makedirs(CACHE_DIR, exist_ok=True)

    with open(CACHE_META, "w") as f:
        json.dump(sig, f)


def npy_path_for(person, filename):
    return os.path.join(CACHE_DIR, person, filename + ".npy")


def try_load_npy(path):
    try:
        arr = np.load(path)
        if arr.shape == (2, 128) and arr.dtype == np.float32:
            return arr
    except Exception:
        pass
    return None


def compute_embedding(image_path, enroll_detector):
    """Image se embedding banata hai. Fail hone par (None, reason)."""
    image = cv2.imread(image_path)
    if image is None:
        return None, "Image read nahi hui"

    h, w = image.shape[:2]
    longest = max(h, w)
    if longest > ENROLL_MAX_SIDE:
        s = ENROLL_MAX_SIDE / float(longest)
        image = cv2.resize(image, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]

    enroll_detector.setInputSize((w, h))
    _, faces = enroll_detector.detect(image)

    if faces is None or len(faces) == 0:
        return None, "No face found"

    if len(faces) > 1:
        return None, "Multiple faces found"

    if float(faces[0][14]) < ENROLL_CONF:
        return None, "Low quality face"

    aligned_face = recognizer.alignCrop(image, faces[0])
    feature = recognizer.feature(aligned_face).astype(np.float32)
    # door ke face jaisa dhundhla version bhi yaad rakho
    far = cv2.resize(cv2.resize(aligned_face, (48, 48), interpolation=cv2.INTER_AREA), (112, 112))
    far_feature = recognizer.feature(far).astype(np.float32)
    return np.vstack([feature, far_feature]), ""


def remove_stale_cache(valid_npy_paths):
    """Jo images faces/ se hata di, unke .npy (aur khaali folders) hatao."""
    removed = 0

    for person in os.listdir(CACHE_DIR):
        person_cache = os.path.join(CACHE_DIR, person)

        if not os.path.isdir(person_cache):
            continue

        if not os.path.isdir(os.path.join(FACES_DIR, person)):
            shutil.rmtree(person_cache)
            removed += 1
            continue

        for npy_name in os.listdir(person_cache):
            full = os.path.join(person_cache, npy_name)
            if full not in valid_npy_paths:
                os.remove(full)
                removed += 1

    return removed


def load_database():
    prepare_cache_dir()

    enroll_detector = cv2.FaceDetectorYN.create(
        DETECTOR_MODEL, "", (320, 320), ENROLL_CONF, 0.3, 100,
        cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
    )

    database = {}
    valid_npy_paths = set()
    from_cache = newly_made = skipped = 0

    print("\nLoading registered faces...\n")

    for person in sorted(os.listdir(FACES_DIR)):
        person_path = os.path.join(FACES_DIR, person)

        if not os.path.isdir(person_path):
            continue

        os.makedirs(os.path.join(CACHE_DIR, person), exist_ok=True)
        features = []

        for filename in sorted(os.listdir(person_path)):
            if not filename.lower().endswith(IMAGE_EXTS):
                continue

            image_path = os.path.join(person_path, filename)
            npy_path = npy_path_for(person, filename)
            valid_npy_paths.add(npy_path)

            feature = None

            # 1) Cache se (image badli nahi to)
            if os.path.exists(npy_path) and os.path.getmtime(npy_path) >= os.path.getmtime(image_path):
                feature = try_load_npy(npy_path)
                if feature is not None:
                    from_cache += 1

            # 2) Cache nahi / purana / kharab -> naya banao aur save karo
            if feature is None:
                feature, reason = compute_embedding(image_path, enroll_detector)

                if feature is None:
                    print(f"Skipped ({reason}): {image_path}")
                    valid_npy_paths.discard(npy_path)
                    if os.path.exists(npy_path):
                        os.remove(npy_path)
                    skipped += 1
                    continue

                np.save(npy_path, feature)
                newly_made += 1
                print(f"[NEW] Embedding saved: {npy_path}")

            features.append(feature)

        if features:
            database[person] = features
            print(f"Registered: {person} ({len(features)} images)")
            if len(features) < 3:
                print(f"  [TIP] {person} ki kam se kam 3-5 alag-alag angle ki photos rakhein.")

    removed = remove_stale_cache(valid_npy_paths)

    print(
        f"\n[CACHE] Cache se load: {from_cache} | Naye bane: {newly_made} | "
        f"Skip: {skipped} | Purane hataye: {removed}"
    )

    if not database:
        raise RuntimeError("No registered faces found!")

    print("Face database loaded successfully!\n")
    return database


database = load_database()


# ---- Fast matching: saare embeddings ek normalized matrix mein ----
# (OpenCV ka FR_COSINE bhi normalized dot-product hi hai)

def build_matrix(db):
    rows, slices, start = [], {}, 0

    for person, feats in db.items():
        count = 0
        for v in (row for f in feats for row in np.asarray(f, dtype=np.float32).reshape(-1, 128)):
            n = float(np.linalg.norm(v))
            if n < 1e-9:
                continue
            rows.append(v / n)
            count += 1
        if count:
            slices[person] = (start, start + count)
            start += count

    if not rows:
        raise RuntimeError("Koi valid embedding nahi mila!")

    return np.vstack(rows).astype(np.float32), slices


DB_MATRIX, DB_SLICES = build_matrix(database)

# Registered logon ke audio pehle se bana lo (alag thread mein, greeting ko rokta nahi)
def pregenerate_audio():
    for person in list(database):
        spoken = person.replace("_", " ")
        for event, word in (("welcome", "Welcome"), ("goodbye", "Goodbye")):
            path = os.path.join(AUDIO_CACHE_DIR, f"{event}_{safe_name(person)}.mp3")
            if not os.path.exists(path):
                make_mp3(f"{word}, {spoken}", path)


if AUDIO_ENABLED:
    threading.Thread(target=pregenerate_audio, daemon=True).start()


# ==========================================
# HELPERS
# ==========================================

def face_quality_ok(frame, face, width, height):
    """Detection ke baad quality gate: size, edge, blur."""
    x, y, w, h = face[:4].astype(int)

    if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
        return False, "Too small"

    if x < EDGE_MARGIN or y < EDGE_MARGIN or x + w > width - EDGE_MARGIN or y + h > height - EDGE_MARGIN:
        return False, "At edge"

    crop = frame[max(y, 0):y + h, max(x, 0):x + w]
    if crop.size == 0:
        return False, "Bad crop"

    gray = cv2.cvtColor(cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(gray, cv2.CV_64F).var() < (FAR_SHARPNESS if w < FAR_FACE_PX else MIN_SHARPNESS):
        return False, "Blurry"

    return True, ""


def identify(feature):
    """
    Har person ka best score, phir:
      1) best >= STRICT_THRESHOLD
      2) best aur second-best person ke beech MARGIN ka gap
    Returns: (name_or_None, best_score, status_text, margin)
    """
    v = np.asarray(feature, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return None, 0.0, "Unknown", 0.0

    scores = DB_MATRIX @ (v / n)

    ranked = sorted(
        ((person, float(scores[s:e].max())) for person, (s, e) in DB_SLICES.items()),
        key=lambda kv: kv[1], reverse=True
    )

    best_name, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else -1.0

    margin = best_score - second_score

    if best_score < STRICT_THRESHOLD:
        return None, best_score, "Unknown", margin

    if margin < MARGIN:
        return None, best_score, "Ambiguous", margin

    return best_name, best_score, "Verified", margin


def save_proof(frame, face_box, name, event, score):
    """Confirm hone par annotated full frame + face crop + CSV log save karta hai."""
    now = datetime.now()
    day_dir = os.path.join(PROOF_DIR, now.strftime("%Y-%m-%d"))
    os.makedirs(day_dir, exist_ok=True)

    base = f"{now.strftime('%H-%M-%S')}_{event}_{safe_name(name)}"
    jpg = [cv2.IMWRITE_JPEG_QUALITY, 85]

    proof = frame.copy()
    banner = f"{event.upper()} | {name} | score {score:.2f} | {now.strftime('%Y-%m-%d %H:%M:%S')}"
    cv2.rectangle(proof, (0, proof.shape[0] - 32), (proof.shape[1], proof.shape[0]), (0, 0, 0), -1)
    cv2.putText(proof, banner, (10, proof.shape[0] - 10), FONT, 0.55, (255, 255, 255), 1)

    frame_path = os.path.join(day_dir, base + "_frame.jpg")
    cv2.imwrite(frame_path, proof, jpg)

    x, y, w, h = face_box
    pad = int(0.2 * max(w, h))
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, frame.shape[1]), min(y + h + pad, frame.shape[0])
    crop = frame[y0:y1, x0:x1]
    face_path = os.path.join(day_dir, base + "_face.jpg")
    if crop.size:
        cv2.imwrite(face_path, crop, jpg)

    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["datetime", "name", "event", "score", "frame_image", "face_image"])
        writer.writerow([now.strftime("%Y-%m-%d %H:%M:%S"), name, event,
                         f"{score:.3f}", frame_path, face_path])

    print(f"[PROOF] {event} - {name} ({score:.2f}) -> {frame_path}")


# ==========================================
# DETECTION (chhote frame par, coordinates full-res par wapas)
# ==========================================

_det_state = {"size": None, "scale": 1.0, "dw": 0, "dh": 0}


def detect_faces(frame):
    """Chhote frame par detection. Sabse bade MAX_FACES face full-res coordinates mein deta hai."""
    h, w = frame.shape[:2]
    st = _det_state

    if st["size"] != (w, h):
        st["size"] = (w, h)
        st["scale"] = min(1.0, DETECT_WIDTH / float(w))
        st["dw"], st["dh"] = int(round(w * st["scale"])), int(round(h * st["scale"]))
        detector.setInputSize((st["dw"], st["dh"]))

    small = frame
    if st["scale"] < 1.0:
        small = cv2.resize(frame, (st["dw"], st["dh"]), interpolation=cv2.INTER_AREA)

    _, faces = detector.detect(small)

    if faces is None or len(faces) == 0:
        return []

    faces = faces.copy()
    if st["scale"] < 1.0:
        faces[:, :14] /= st["scale"]
    order = np.argsort(-(faces[:, 2] * faces[:, 3]))[:MAX_FACES]
    return faces[order]


# ==========================================
# CAMERA (har camera ka alag thread: hamesha latest frame, buffer lag nahi)
# ==========================================

class ThreadedCamera:
    """Background thread camera se lagatar padhta hai; poll() hamesha sabse naya frame deta hai."""

    def __init__(self, read_fn, release_fn):
        self._read_fn = read_fn
        self._release_fn = release_fn
        self._lock = threading.Lock()
        self._frame = None
        self._fid = 0
        self._stop = False
        self.failed = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        fails = 0
        while not self._stop:
            frame = self._read_fn()
            if frame is None:
                fails += 1
                if fails > 100:              # ~5 second tak frame nahi aaya
                    self.failed = True
                    return
                time.sleep(0.05)
                continue
            fails = 0
            with self._lock:
                self._frame = frame          # naya array aata hai, purana kabhi modify nahi hota
                self._fid += 1

    def poll(self, last_fid):
        """Naya frame ho to (frame, fid), warna (None, last_fid). Block nahi karta."""
        with self._lock:
            if self._frame is not None and self._fid != last_fid:
                return self._frame, self._fid
        return None, last_fid

    def read(self, last_fid):
        """Naye frame ka intezaar karta hai (bench ke liye)."""
        while True:
            frame, fid = self.poll(last_fid)
            if frame is not None or self.failed:
                return frame, fid
            time.sleep(0.004)

    def release(self):
        self._stop = True
        self._thread.join(timeout=1.5)
        try:
            self._release_fn()
        except Exception:
            pass


class FileCamera:
    """Video file (testing) - frame by frame, koi frame skip nahi."""

    def __init__(self, path):
        self.failed = False
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Video file khul nahi payi: {path}")

    def poll(self, last_fid):
        ok, frame = self.cap.read()
        if not ok:
            self.failed = True               # video khatam
            return None, last_fid
        return frame, last_fid + 1

    def read(self, last_fid):
        return self.poll(last_fid)

    def release(self):
        self.cap.release()


def open_camera(spec, label):
    """spec: USB index (0, 1, 2...), 'pi' (Pi Camera Module) ya video file ka path."""
    spec = str(spec).strip()

    if spec.lower() in ("pi", "picam", "picamera", "picamera2"):
        try:
            from picamera2 import Picamera2
        except ImportError:
            raise RuntimeError(
                "Picamera2 nahi mila. Chalayein: sudo apt install python3-picamera2\n"
                "(virtualenv use kar rahe hain to usse --system-site-packages ke saath banayein)"
            )

        picam = Picamera2()
        # Picamera2 ka "RGB888" format memory mein B,G,R order deta hai = OpenCV ka BGR
        cfg = picam.create_preview_configuration(main={"size": (CAP_W, CAP_H), "format": "RGB888"})
        picam.configure(cfg)
        picam.start()

        def release_picam():
            picam.stop()
            picam.close()

        return ThreadedCamera(lambda: picam.capture_array(), release_picam)

    if not spec.isdigit():
        return FileCamera(spec)

    index = int(spec)
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(index)

    if not cap.isOpened():
        raise RuntimeError(
            f"{label}: USB camera '{index}' khul nahi payi.\n"
            "  Connected cameras ke sahi number dekhne ke liye chalayein:\n"
            "  python3 face_recognition_pi.py --list-cams"
        )

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # USB bandwidth aur CPU load kam
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_H)
    cap.set(cv2.CAP_PROP_FPS, CAP_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read_usb():
        ok, frame = cap.read()
        return frame if ok else None

    return ThreadedCamera(read_usb, cap.release)


class CamContext:
    """Ek camera ki saari state: role (welcome/goodbye), streaks, last-seen, fps..."""

    def __init__(self, label, role, cam, window):
        self.label = label           # "CAMERA 1"
        self.role = role             # "welcome" / "goodbye" / "split" (ek camera: left/right)
        self.cam = cam
        self.window = window
        self.last_fid = -1
        self.roi = None              # pichle face ke aas-paas ka area
        self.tick = 0
        self.dead = False
        self.active = False          # abhi is camera mein koi face dikh raha hai?
        self.idle_ticks = 0
        self.last_seen = {}          # name -> last confirmed time
        self.streak = {}             # name -> lagatar verified frames
        self.strong = {}             # name -> lagatar "pakke" (FAST) frames
        self.first_seen = {}         # name -> face pehli baar kab dikha (timing ke liye)
        self.scores = {}             # name -> deque of recent scores
        self.fps = 0.0
        self.t_prev = time.time()
        self.last_debug = 0.0


def open_all_cameras():
    spec1, spec2 = str(args.cam1).strip(), str(args.cam2).strip()
    single = spec2.lower() in ("none", "off", "no", "")

    if not single and spec1 == spec2:
        raise RuntimeError("Camera 1 aur Camera 2 alag honi chahiye (--cam1 aur --cam2 alag rakhein).")

    ctxs = []
    try:
        if single:
            ctxs.append(CamContext("CAMERA", "split", open_camera(spec1, "Camera"), "AI Face Recognition"))
        else:
            ctxs.append(CamContext("CAMERA 1", "welcome", open_camera(spec1, "Camera 1"), "CAMERA 1 - WELCOME"))
            ctxs.append(CamContext("CAMERA 2", "goodbye", open_camera(spec2, "Camera 2"), "CAMERA 2 - GOODBYE"))
    except Exception:
        for c in ctxs:
            c.cam.release()
        raise

    return ctxs


contexts = open_all_cameras()


# ==========================================
# BENCH (sirf Camera 1 par)
# ==========================================

def run_bench():
    """Speed naapo: camera ke saamne face rakhein. Detect/recognize ka average time batata hai."""
    cam = contexts[0].cam
    print("[BENCH] Camera 1 ke saamne face rakhein (max 20 frame ya 25 second)...")
    dets, feats = [], []
    last = -1
    t_end = time.time() + 25

    while len(feats) < 20 and time.time() < t_end:
        frame, last = cam.read(last)
        if frame is None:
            break

        t0 = time.perf_counter()
        faces = detect_faces(frame)
        dets.append((time.perf_counter() - t0) * 1000.0)

        if len(faces) == 0:
            continue

        ok, _ = face_quality_ok(frame, faces[0], frame.shape[1], frame.shape[0])
        if not ok:
            continue

        t1 = time.perf_counter()
        identify(recognizer.feature(recognizer.alignCrop(frame, faces[0])))
        feats.append((time.perf_counter() - t1) * 1000.0)

    if not feats:
        print("[BENCH] Koi achha (bada, sharp) face nahi mila. Camera ke paas aakar dobara try karein.")
        return

    d = sum(dets) / len(dets)
    f = sum(feats) / len(feats)
    per_frame = d + f
    print(f"[BENCH] detect {d:.0f} ms | recognize {f:.0f} ms | ek frame {per_frame:.0f} ms (~{1000.0 / per_frame:.1f} FPS)")
    print(f"[BENCH] FAST confirm   ({FAST_FRAMES} frame): ~{FAST_FRAMES * per_frame:.0f} ms")
    print(f"[BENCH] NORMAL confirm ({CONFIRM_FRAMES} frame): ~{CONFIRM_FRAMES * per_frame:.0f} ms")
    if len(contexts) > 1:
        print("[BENCH] Do cameras ke saath, jis camera mein face ho wo har round mein process hota hai, "
              "aur khaali camera ka detection thoda extra time leta hai.")
    if FAST_FRAMES * per_frame > 1000:
        print("[BENCH] FAST bhi 1 second se zyada hai: FAST_FRAMES = 1 karke dekhein.")


if args.bench:
    try:
        run_bench()
    finally:
        for _c in contexts:
            _c.cam.release()
    sys.exit(0)


def detect_tracked(ctx, frame):
    """Face mil chuka ho to agle frames mein sirf uske aas-paas detect karo (Pi par kaafi tez)."""
    ctx.tick += 1
    if ctx.roi is not None and ctx.tick % FULL_SCAN_EVERY:
        x0, y0, x1, y1 = ctx.roi
        faces = detect_faces(frame[y0:y1, x0:x1])
        if len(faces):
            faces[:, [0, 4, 6, 8, 10, 12]] += x0
            faces[:, [1, 5, 7, 9, 11, 13]] += y0
    else:
        faces = []

    if len(faces) == 0:
        faces = detect_faces(frame)

    ctx.roi = None
    if len(faces):
        x, y, w, h = faces[0][:4].astype(int)
        side = max(320, 3 * max(w, h))
        cx, cy = x + w // 2, y + h // 2
        ctx.roi = (max(cx - side // 2, 0), max(cy - side // 2, 0),
                   min(cx + side // 2, frame.shape[1]), min(cy + side // 2, frame.shape[0]))
    return faces


# ==========================================
# EK FRAME KA POORA KAAM (kisi bhi camera ke liye)
# ==========================================

def process_frame(ctx, frame):
    """Ek camera ke ek frame par detection + recognition + confirm + greeting + proof.
    Window ke liye canvas wapas deta hai (bina window ke None)."""
    height, width = frame.shape[:2]
    mid_x = width // 2

    t_frame = time.time()
    t0 = time.perf_counter()
    faces = detect_tracked(ctx, frame)
    t_det = (time.perf_counter() - t0) * 1000.0

    now = time.time()

    # ---- Pass 1: har face ko analyse karo (recognition full-res frame par) ----
    results = []
    t_feat = 0.0

    for face in faces:
        x, y, w, h = face[:4].astype(int)

        ok, reason = face_quality_ok(frame, face, width, height)
        if not ok:
            results.append({"box": (x, y, w, h), "name": None, "score": 0.0,
                            "status": reason, "strong": False})
            continue

        t1 = time.perf_counter()
        feature = recognizer.feature(recognizer.alignCrop(frame, face))
        t_feat += (time.perf_counter() - t1) * 1000.0

        name, score, status, margin = identify(feature)
        strong = name is not None and score >= FAST_THRESHOLD and margin >= FAST_MARGIN
        results.append({"box": (x, y, w, h), "name": name, "score": score,
                        "status": status, "strong": strong})

    # ---- Ek frame mein ek person sirf ek face par: jiska score best ho ----
    best_for_person = {}
    for i, r in enumerate(results):
        if r["name"] is None:
            continue
        cur = best_for_person.get(r["name"])
        if cur is None or r["score"] > results[cur]["score"]:
            best_for_person[r["name"]] = i

    for i, r in enumerate(results):
        if r["name"] is not None and best_for_person[r["name"]] != i:
            r["name"] = None
            r["status"] = "Duplicate"
            r["strong"] = False

    verified_now = {r["name"] for r in results if r["name"] is not None}

    # ---- Pass 2: streak update (ek bhi galat frame = streak reset), har camera ki apni ----
    for person in list(ctx.streak.keys()):
        if person not in verified_now:
            ctx.streak[person] = 0
            ctx.strong[person] = 0
            ctx.scores[person].clear()
            ctx.first_seen.pop(person, None)

    for r in results:
        name = r["name"]
        r["confirmed"] = False

        if name is None:
            continue

        if ctx.streak.get(name, 0) == 0:
            ctx.first_seen[name] = t_frame          # is baar face pehli baar dikha

        ctx.streak[name] = ctx.streak.get(name, 0) + 1
        ctx.strong[name] = (ctx.strong.get(name, 0) + 1) if r["strong"] else 0
        ctx.scores.setdefault(name, deque(maxlen=CONFIRM_FRAMES)).append(r["score"])

        avg_score = sum(ctx.scores[name]) / len(ctx.scores[name])

        if ctx.strong[name] >= FAST_FRAMES:
            # FAST: lagatar FAST_FRAMES frame bahut pakke match
            recent = list(ctx.scores[name])[-FAST_FRAMES:]
            r["confirmed"] = True
            r["avg"] = sum(recent) / len(recent)
            r["how"] = "fast"
        elif ctx.streak[name] >= CONFIRM_FRAMES and avg_score >= CONFIRM_AVG:
            # NORMAL: borderline score, zyada frames chahiye
            r["confirmed"] = True
            r["avg"] = avg_score
            r["how"] = "normal"

    ctx.active = len(results) > 0

    # ---- FPS (is camera ka) ----
    dt = now - ctx.t_prev
    ctx.t_prev = now
    if dt > 0:
        ctx.fps = (1.0 / dt) if ctx.fps == 0.0 else (0.9 * ctx.fps + 0.1 * (1.0 / dt))

    # ---- Pass 3: announce + proof + (window ho to) draw ----
    canvas = frame.copy() if SHOW_WINDOW else None

    if canvas is not None:
        if ctx.role == "split":
            cv2.line(canvas, (mid_x, 0), (mid_x, height), (255, 255, 0), 2)
            cv2.putText(canvas, "LEFT: WELCOME", (10, 30), FONT, 0.6, (255, 255, 0), 2)
            cv2.putText(canvas, "RIGHT: GOODBYE", (mid_x + 10, 30), FONT, 0.6, (255, 255, 0), 2)
        else:
            cv2.putText(canvas, f"{ctx.label}: {ctx.role.upper()}", (10, 30), FONT, 0.7, (255, 255, 0), 2)
        cv2.putText(canvas, f"FPS {ctx.fps:.1f}", (10, height - 10), FONT, 0.5, (255, 255, 255), 1)

    to_save = []

    for r in results:
        x, y, w, h = r["box"]
        name = r["name"]

        if r["confirmed"]:
            color = (0, 255, 0)
            label = f"{name} ({r['avg']:.2f}) VERIFIED"

            if now - ctx.last_seen.get(name, 0) > RESET_SECONDS:
                spoken_name = name.replace("_", " ")

                if ctx.role == "split":
                    event = "welcome" if x + (w // 2) < mid_x else "goodbye"
                else:
                    event = ctx.role                      # Camera 1 = welcome, Camera 2 = goodbye

                text = f"Welcome, {spoken_name}" if event == "welcome" else f"Goodbye, {spoken_name}"

                enqueue_audio(text, os.path.join(AUDIO_CACHE_DIR, f"{event}_{safe_name(name)}.mp3"))
                to_save.append((name, event, r["avg"], (x, y, w, h)))

                took = (time.time() - ctx.first_seen.get(name, t_frame)) * 1000.0
                print(f"[TIMING] {ctx.label} ({event}) {name}: face dikhne se confirm tak {took:.0f} ms ({r['how']}) | "
                      f"is frame mein detect {t_det:.0f} ms, recognize {t_feat:.0f} ms")

            ctx.last_seen[name] = now

        elif name is not None:
            color = (0, 255, 255)
            label = f"Confirming {name}... ({ctx.streak[name]}/{CONFIRM_FRAMES})"
        elif r["status"] in ("Unknown", "Ambiguous", "Duplicate"):
            color = (0, 0, 255)
            label = f"{r['status']} ({r['score']:.2f})"
        else:
            color = (128, 128, 128)
            label = f"Ignored: {r['status']}"

        if canvas is not None:
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
            cv2.putText(canvas, label, (x, max(25, y - 10)), FONT, 0.55, color, 2)

    # Proof sirf confirm hone ke us ek moment par save hota hai (bina drawing wala frame)
    for name, event, score, box in to_save:
        save_proof(frame, box, name, event, score)

    if args.debug and now - ctx.last_debug > 0.5:
        ctx.last_debug = now
        summary = ", ".join(f"{r['name'] or r['status']}:{r['score']:.2f}" for r in results) or "no face"
        print(f"[DEBUG] {ctx.label} fps={ctx.fps:.1f} | detect {t_det:.0f} ms, recognize {t_feat:.0f} ms | {summary}")

    return canvas


# ==========================================
# MAIN LOOP (dono cameras baari-baari)
# ==========================================

IDLE_EVERY = 3     # ek camera mein face ho to doosri (khaali) camera har 3rd round mein hi check hogi (CPU bachta hai)

print("AI Face Recognition (Raspberry Pi, STRICT + CACHED) Started!")
for _c in contexts:
    _what = "ek camera: left = Welcome, right = Goodbye" if _c.role == "split" else _c.role.capitalize()
    print(f"  {_c.label}: {_what}")
print("Ctrl+C se exit.\n")

try:
    while True:
        did_work = False

        for ctx in contexts:
            if ctx.dead:
                continue

            # Doosri camera mein face hai aur ye camera khaali hai: ise kam baar check karo
            if not ctx.active and any(o.active for o in contexts if o is not ctx and not o.dead):
                ctx.idle_ticks += 1
                if ctx.idle_ticks % IDLE_EVERY:
                    continue

            frame, ctx.last_fid = ctx.cam.poll(ctx.last_fid)

            if frame is None:
                if ctx.cam.failed:
                    ctx.dead = True
                    print(f"[WARN] {ctx.label}: camera se frame nahi mil raha / video khatam. Ye camera band.")
                continue

            canvas = process_frame(ctx, frame)
            did_work = True

            if SHOW_WINDOW and canvas is not None:
                try:
                    cv2.imshow(ctx.window, canvas)
                except cv2.error as e:
                    print("[INFO] Window nahi khul sakti, bina window ke chal raha hai:", e)
                    SHOW_WINDOW = False

        if all(c.dead for c in contexts):
            print("Saari cameras band ho gayin.")
            break

        if SHOW_WINDOW:
            try:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error:
                SHOW_WINDOW = False

        if not did_work:
            time.sleep(0.004)

except KeyboardInterrupt:
    pass

finally:
    for _c in contexts:
        _c.cam.release()
    if SHOW_WINDOW:
        cv2.destroyAllWindows()
    if audio_thread is not None:
        audio_queue.put(None)
        audio_thread.join(timeout=2)
    print("\nAI Face Recognition Stopped!")