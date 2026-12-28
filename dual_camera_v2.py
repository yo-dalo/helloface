#!/usr/bin/env python3
"""Local-first dual-camera face recognition with adaptive detection and spoken events.

Usage:
  python3 dual_camera_v2.py --welcome-camera 0 --goodbye-camera 1
  python3 dual_camera_v2.py --self-test
  python3 dual_camera_v2.py --enrollment-check
  python3 dual_camera_v2.py --video-test sample.mp4 --expected-name adarsh

Only original, well-lit, single-face enrollment photos belong in faces/. Proof images
are written separately to proof_dual_v2/ with private permissions and retention cleanup.
Processing is local by default. Network gTTS is used only when --online-tts is explicit.
Piper can provide offline neural speech when piper and --piper-model are available.
"""

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime

try:
    import cv2
    import numpy as np
except ImportError as exc:
    raise SystemExit("OpenCV and NumPy are required: pip3 install opencv-contrib-python numpy") from exc


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DETECTOR_MODEL = os.path.join(BASE_DIR, "models", "yunet.onnx")
RECOGNIZER_MODEL = os.path.join(BASE_DIR, "models", "sface.onnx")
FACES_DIR = os.path.join(BASE_DIR, "faces")
CACHE_DIR = os.path.join(BASE_DIR, "face_cache_v2")
CACHE_META = os.path.join(CACHE_DIR, "meta.json")
AUDIO_CACHE_DIR = os.path.join(BASE_DIR, "audio_cache")
OFFLINE_AUDIO_CACHE_DIR = os.path.join(BASE_DIR, "audio_cache_v2")
PROOF_DIR = os.path.join(BASE_DIR, "proof_dual_v2")
LOG_FILE = os.path.join(PROOF_DIR, "log.csv")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

CAP_W, CAP_H = 640, 480
CAP_FPS = 15
PROCESS_FPS = 10
PROCESS_INTERVAL = 1.0 / PROCESS_FPS
DETECT_WIDTHS = (320, 480)
FAR_FACE_HEIGHT = 42
RECOGNITION_SIZE = 192
DETECT_CONF = 0.85
MIN_FACE_HEIGHT = 12
MIN_FACE_WIDTH = 12
MIN_SHARPNESS = 25.0
TARGET_FACE_RATIO = 0.55
MIN_CROP_SIDE = 64
MAX_UPSCALE = 4.0
MAX_FACES = 1
ROI_MARGIN = 1.6
TRACKER_MAX_MISS = 5
RECOGNIZE_INTERVAL = 3

STRICT_THRESHOLD = 0.50
MARGIN = 0.10
CONFIRM_FRAMES = 4
CONFIRM_AVG = 0.55
FAST_THRESHOLD = 0.65
FAST_MARGIN = 0.20
FAST_FRAMES = 2
RESET_SECONDS = 4.0
GLOBAL_COOLDOWN = 2.0
PERSON_COOLDOWN = 5.0
ENROLL_CONF = 0.90
ENROLL_MAX_SIDE = 800
ENROLL_MIN_PHOTOS = 3
ENROLL_RECOMMENDED_PHOTOS = 5
ENROLL_MAX_RECOMMENDED_PHOTOS = 10
CACHE_MTIME_TOLERANCE = 5.0
CACHE_VERSION = 2
RECONNECT_SECONDS = 2.0
DEFAULT_PROOF_RETENTION_DAYS = 30

HAVE_GTTS = importlib.util.find_spec("gtts") is not None
FONT = cv2.FONT_HERSHEY_SIMPLEX


def safe_name(name):
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)


def ensure_private_dir(path):
    os.makedirs(path, mode=0o700, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def make_private_file(path):
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def file_fingerprint(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"{os.path.getsize(path)}-{digest.hexdigest()[:16]}"


def cache_signature():
    return {
        "version": CACHE_VERSION,
        "recognizer": file_fingerprint(RECOGNIZER_MODEL),
        "detector": file_fingerprint(DETECTOR_MODEL),
        "enroll_conf": ENROLL_CONF,
        "enroll_max_side": ENROLL_MAX_SIDE,
    }


def try_load_npy(path):
    try:
        arr = np.load(path, allow_pickle=False)
        if arr.shape == (1, 128) and arr.dtype == np.float32:
            return arr
    except Exception:
        pass
    return None


def frame_signature(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 24), interpolation=cv2.INTER_AREA)
    return hashlib.blake2b(small.tobytes(), digest_size=8).digest()


def expanded_roi(box, frame_shape, margin=ROI_MARGIN):
    height, width = frame_shape[:2]
    x, y, w, h = [float(v) for v in box[:4]]
    center_x = x + w / 2.0
    center_y = y + h / 2.0
    roi_w = min(width, max(96, int(round(w * margin))))
    roi_h = min(height, max(96, int(round(h * margin))))
    left = int(round(center_x - roi_w / 2.0))
    top = int(round(center_y - roi_h / 2.0))
    left = max(0, min(left, width - roi_w))
    top = max(0, min(top, height - roi_h))
    return left, top, left + roi_w, top + roi_h


def adaptive_face_crop(frame, face, output_size=RECOGNITION_SIZE):
    height, width = frame.shape[:2]
    x, y, face_w, face_h = [float(v) for v in face[:4]]
    center_x = x + face_w / 2.0
    center_y = y + face_h / 2.0
    crop_w = max(MIN_CROP_SIDE, int(round(face_w / TARGET_FACE_RATIO)))
    crop_h = max(MIN_CROP_SIDE, int(round(face_h / TARGET_FACE_RATIO)))
    crop_w = max(1, min(crop_w, width))
    crop_h = max(1, min(crop_h, height))
    left = int(round(center_x - crop_w / 2.0))
    top = int(round(center_y - crop_h / 2.0))
    left = max(0, min(left, width - crop_w))
    top = max(0, min(top, height - crop_h))
    crop = frame[top:top + crop_h, left:left + crop_w]
    if crop_w >= crop_h:
        resized_w = output_size
        resized_h = max(1, int(round(output_size * crop_h / crop_w)))
    else:
        resized_h = output_size
        resized_w = max(1, int(round(output_size * crop_w / crop_h)))
    interpolation = cv2.INTER_AREA if crop_w > resized_w or crop_h > resized_h else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (resized_w, resized_h), interpolation=interpolation)
    scale_x = resized_w / float(crop_w)
    scale_y = resized_h / float(crop_h)
    zoom_face = face.copy()
    zoom_face[0] = (face[0] - left) * scale_x
    zoom_face[1] = (face[1] - top) * scale_y
    zoom_face[2] = face[2] * scale_x
    zoom_face[3] = face[3] * scale_y
    for index in range(4, 14, 2):
        zoom_face[index] = (face[index] - left) * scale_x
        zoom_face[index + 1] = (face[index + 1] - top) * scale_y
    return resized, zoom_face, min(scale_x, scale_y)


def face_quality_ok(image, face):
    height, width = image.shape[:2]
    x, y, w, h = [int(v) for v in face[:4]]
    if w < 20 or h < 20:
        return False, "Face too small after zoom"
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        return False, "Face outside crop"
    crop = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(gray, cv2.CV_64F).var() < MIN_SHARPNESS:
        return False, "Blurry face"
    return True, ""


class FaceTracker:
    def __init__(self):
        self.box = None
        self.misses = 0
        self.last_signature = None
        self.frames_since_recognition = RECOGNIZE_INTERVAL
        self.last_recognition = None

    def is_duplicate(self, frame):
        signature = frame_signature(frame)
        if signature == self.last_signature:
            return True
        self.last_signature = signature
        return False

    def roi(self, frame):
        if self.box is None or self.misses >= TRACKER_MAX_MISS:
            return None
        return expanded_roi(self.box, frame.shape)

    def note_detection(self, face):
        self.box = np.asarray(face[:4], dtype=np.float32).copy()
        self.misses = 0

    def note_miss(self):
        self.misses += 1
        if self.misses >= TRACKER_MAX_MISS:
            self.box = None

    def should_recognize(self, face, confirming):
        self.frames_since_recognition += 1
        moved = False
        if self.box is not None:
            old = self.box
            new = np.asarray(face[:4], dtype=np.float32)
            moved = bool(
                abs(float(new[0]) - float(old[0])) > 8
                or abs(float(new[1]) - float(old[1])) > 8
                or abs(float(new[2]) - float(old[2])) > max(8.0, float(old[2]) * 0.15)
                or abs(float(new[3]) - float(old[3])) > max(8.0, float(old[3]) * 0.15)
            )
        if self.last_recognition is None or confirming or moved or self.frames_since_recognition >= RECOGNIZE_INTERVAL:
            self.frames_since_recognition = 0
            return True
        return False

    def note_recognition(self, result):
        self.last_recognition = dict(result)
        self.frames_since_recognition = 0


class GlobalEventController:
    def __init__(self, global_cooldown=GLOBAL_COOLDOWN, person_cooldown=PERSON_COOLDOWN):
        self.global_cooldown = global_cooldown
        self.person_cooldown = person_cooldown
        self.lock = threading.Lock()
        self.last_global = float("-inf")
        self.last_person = {}
        self.last_person_event = {}

    def try_acquire(self, name, event, now):
        with self.lock:
            if now - self.last_global < self.global_cooldown:
                return "global"
            same_event = self.last_person_event.get(name) == event
            if same_event and now - self.last_person.get(name, float("-inf")) < self.person_cooldown:
                return "person"
            self.last_global = now
            self.last_person[name] = now
            self.last_person_event[name] = event
            return None


class FaceEngine:
    def __init__(self, acceleration="cpu"):
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError("OpenCV with FaceDetectorYN and FaceRecognizerSF is required")
        self.requested_acceleration = acceleration
        self.acceleration = "cpu"
        self.backend = cv2.dnn.DNN_BACKEND_OPENCV
        self.target = cv2.dnn.DNN_TARGET_CPU
        if acceleration == "openvino":
            if hasattr(cv2.dnn, "DNN_BACKEND_OPENVINO"):
                self.backend = cv2.dnn.DNN_BACKEND_OPENVINO
                self.acceleration = "openvino"
            else:
                print("[ACCELERATION] OpenVINO backend unavailable; using CPU")
        try:
            self.create_models()
        except Exception as exc:
            if self.acceleration == "cpu":
                raise
            print("[ACCELERATION] OpenVINO initialization failed; using CPU:", exc)
            self.acceleration = "cpu"
            self.backend = cv2.dnn.DNN_BACKEND_OPENCV
            self.target = cv2.dnn.DNN_TARGET_CPU
            self.create_models()
        self._input_size = None
        self.last_detection_width = DETECT_WIDTHS[0]

    def create_models(self):
        self.detector = cv2.FaceDetectorYN.create(
            DETECTOR_MODEL, "", (DETECT_WIDTHS[0], 240), DETECT_CONF, 0.3, 100,
            self.backend, self.target
        )
        self.recognizer = cv2.FaceRecognizerSF.create(
            RECOGNIZER_MODEL, "", self.backend, self.target
        )

    def create_detector(self, input_size, confidence):
        return cv2.FaceDetectorYN.create(
            DETECTOR_MODEL, "", input_size, confidence, 0.3, 100,
            self.backend, self.target
        )

    def detect_on_image(self, image, detection_width):
        height, width = image.shape[:2]
        scale = min(1.0, detection_width / float(width))
        detect_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        if self._input_size != detect_size:
            self.detector.setInputSize(detect_size)
            self._input_size = detect_size
        small = image if scale == 1.0 else cv2.resize(image, detect_size, interpolation=cv2.INTER_AREA)
        _, faces = self.detector.detect(small)
        if faces is None or len(faces) == 0:
            return []
        faces = faces.copy()
        if scale < 1.0:
            faces[:, :14] /= scale
        self.last_detection_width = detection_width
        return faces

    def detect(self, frame, roi=None, high_resolution=False):
        image = frame
        offset_x = offset_y = 0
        if roi is not None:
            left, top, right, bottom = roi
            image = frame[top:bottom, left:right]
            offset_x, offset_y = left, top
        faces = self.detect_on_image(image, DETECT_WIDTHS[0])
        if high_resolution and (
            not len(faces)
            or max(float(face[3]) for face in faces) < FAR_FACE_HEIGHT
        ):
            far_faces = self.detect_on_image(image, DETECT_WIDTHS[1])
            if len(far_faces) > len(faces):
                faces = far_faces
            elif len(far_faces) == 1 and len(faces) == 1 and far_faces[0][3] > faces[0][3]:
                faces = far_faces
        if roi is not None and len(faces):
            faces[:, 0] += offset_x
            faces[:, 1] += offset_y
            for index in range(4, 14, 2):
                faces[:, index] += offset_x
                faces[:, index + 1] += offset_y
        if faces is None or len(faces) == 0:
            return []
        order = np.argsort(-(faces[:, 2] * faces[:, 3]))[:MAX_FACES]
        return faces[order]

    def prepare(self, frame, face):
        zoom_frame, zoom_face, scale = adaptive_face_crop(frame, face)
        if scale > MAX_UPSCALE:
            return None, None, scale, "Face too far for safe upscaling"
        ok, reason = face_quality_ok(zoom_frame, zoom_face)
        if not ok:
            return None, None, scale, reason
        return zoom_frame, zoom_face, scale, ""

    def recognize_prepared(self, zoom_frame, zoom_face):
        aligned = self.recognizer.alignCrop(zoom_frame, zoom_face)
        return self.recognizer.feature(aligned)

    def recognize(self, frame, face):
        zoom_frame, zoom_face, scale, reason = self.prepare(frame, face)
        if reason:
            return None, reason, scale, zoom_frame, zoom_face
        feature = self.recognize_prepared(zoom_frame, zoom_face)
        return feature, "", scale, zoom_frame, zoom_face


class FaceDatabase:
    def __init__(self, engine, rebuild=False):
        self.engine = engine
        self.rebuild = rebuild
        self.matrix = None
        self.slices = None
        self.names = []
        self.issues = []

    def compute_embedding(self, image_path, enroll_detector):
        image = cv2.imread(image_path)
        if image is None:
            return None, "Image read failed"
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest > ENROLL_MAX_SIDE:
            ratio = ENROLL_MAX_SIDE / float(longest)
            image = cv2.resize(
                image,
                (int(round(width * ratio)), int(round(height * ratio))),
                interpolation=cv2.INTER_AREA,
            )
            height, width = image.shape[:2]
        enroll_detector.setInputSize((width, height))
        _, faces = enroll_detector.detect(image)
        if faces is None or len(faces) == 0:
            return None, "No face found"
        if len(faces) != 1:
            return None, "Multiple faces found"
        if float(faces[0][14]) < ENROLL_CONF:
            return None, "Low face confidence"
        aligned = self.engine.recognizer.alignCrop(image, faces[0])
        feature = self.engine.recognizer.feature(aligned).astype(np.float32)
        return feature, ""

    def prepare_cache(self):
        signature = cache_signature()
        old = None
        if os.path.exists(CACHE_META):
            try:
                with open(CACHE_META) as handle:
                    old = json.load(handle)
            except Exception:
                old = None
        if self.rebuild or old != signature:
            if os.path.isdir(CACHE_DIR):
                shutil.rmtree(CACHE_DIR)
            ensure_private_dir(CACHE_DIR)
            temporary = CACHE_META + ".tmp"
            with open(temporary, "w") as handle:
                json.dump(signature, handle)
            os.replace(temporary, CACHE_META)
            make_private_file(CACHE_META)
        else:
            ensure_private_dir(CACHE_DIR)

    def load(self):
        self.prepare_cache()
        enroll_detector = self.engine.create_detector((320, 320), ENROLL_CONF)
        database = {}
        self.issues = []
        for person in sorted(os.listdir(FACES_DIR)):
            person_dir = os.path.join(FACES_DIR, person)
            if not os.path.isdir(person_dir):
                continue
            person_cache = os.path.join(CACHE_DIR, person)
            ensure_private_dir(person_cache)
            features = []
            image_count = 0
            for filename in sorted(os.listdir(person_dir)):
                if not filename.lower().endswith(IMAGE_EXTS):
                    continue
                image_count += 1
                image_path = os.path.join(person_dir, filename)
                npy_path = os.path.join(person_cache, filename + ".npy")
                feature = None if self.rebuild else try_load_npy(npy_path)
                if feature is not None and os.path.exists(npy_path):
                    age = os.path.getmtime(image_path) - os.path.getmtime(npy_path)
                    if age > CACHE_MTIME_TOLERANCE:
                        feature = None
                if feature is None:
                    feature, reason = self.compute_embedding(image_path, enroll_detector)
                    if feature is None:
                        self.issues.append(f"{person}/{filename}: {reason}")
                        continue
                    np.save(npy_path, feature)
                    make_private_file(npy_path)
                features.append(feature)
            if image_count < ENROLL_MIN_PHOTOS:
                self.issues.append(f"{person}: only {image_count} photos; add at least {ENROLL_MIN_PHOTOS}")
            elif image_count < ENROLL_RECOMMENDED_PHOTOS:
                self.issues.append(f"{person}: {image_count} photos; {ENROLL_RECOMMENDED_PHOTOS}-{ENROLL_MAX_RECOMMENDED_PHOTOS} recommended")
            elif image_count > ENROLL_MAX_RECOMMENDED_PHOTOS:
                self.issues.append(f"{person}: {image_count} photos; more than {ENROLL_MAX_RECOMMENDED_PHOTOS} may increase startup load")
            if features:
                database[person] = features
                print("[REGISTERED]", person, len(features), "valid images")
        if not database:
            raise RuntimeError("No registered faces found in faces/")
        rows = []
        slices = {}
        start = 0
        for person, person_features in database.items():
            count = 0
            for feature in person_features:
                vector = np.asarray(feature, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(vector))
                if norm < 1e-9:
                    continue
                rows.append(vector / norm)
                count += 1
            if count:
                slices[person] = (start, start + count)
                start += count
        if not rows:
            raise RuntimeError("No valid face embeddings found")
        self.matrix = np.vstack(rows).astype(np.float32)
        self.slices = slices
        self.names = list(slices)
        return self

    def identify(self, feature):
        vector = np.asarray(feature, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if norm < 1e-9:
            return None, 0.0, "Unknown", 0.0
        scores = self.matrix @ (vector / norm)
        ranked = sorted(
            ((person, float(scores[start:end].max())) for person, (start, end) in self.slices.items()),
            key=lambda item: item[1],
            reverse=True,
        )
        best_name, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else -1.0
        margin = best_score - second_score
        if best_score < STRICT_THRESHOLD:
            return None, best_score, "Unknown", margin
        if margin < MARGIN:
            return None, best_score, "Ambiguous", margin
        return best_name, best_score, "Verified", margin


class AudioAnnouncer:
    def __init__(self, enabled=True, online_tts=False, piper_model=None):
        self.enabled = enabled
        self.online_tts = online_tts
        self.piper_model = piper_model
        self.queue = queue.PriorityQueue()
        self.counter = itertools.count()
        self.thread = None
        self.retry_after = 0.0
        self.players = {}
        self.espeak = None
        self.piper = None
        if not enabled:
            return
        for name in ("mpg123", "mpv", "ffplay", "cvlc"):
            path = shutil.which(name)
            if path:
                self.players[name] = path
        self.espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        self.piper = shutil.which("piper")
        if not self.players and not self.espeak:
            print("[AUDIO] No audio player found; speech disabled")
            self.enabled = False
            return
        os.makedirs(AUDIO_CACHE_DIR, exist_ok=True)
        ensure_private_dir(OFFLINE_AUDIO_CACHE_DIR)
        if not self.piper_model and self.piper:
            print("[AUDIO] Piper found but no model; use --piper-model for offline neural speech")
        if not self.online_tts and not (self.piper and self.piper_model):
            print("[AUDIO] Local mode: cached audio, Piper, or espeak fallback; network TTS disabled")
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def text_for(self, event, name):
        word = "Welcome" if event == "welcome" else "Goodbye"
        return f"{word}, {name.replace('_', ' ')}"

    def paths_for(self, event, name):
        filename = f"{event}_{safe_name(name)}"
        return (
            os.path.join(AUDIO_CACHE_DIR, filename + ".mp3"),
            os.path.join(OFFLINE_AUDIO_CACHE_DIR, filename + ".wav"),
        )

    def make_mp3(self, text, path):
        if not self.online_tts or not HAVE_GTTS or time.time() < self.retry_after:
            return False
        temporary = f"{path}.{threading.get_ident()}.tmp"
        try:
            from gtts import gTTS
            gTTS(text=text, lang="en", tld="com", slow=False).save(temporary)
            os.replace(temporary, path)
            make_private_file(path)
            return True
        except Exception as exc:
            print("[AUDIO] gTTS failed:", exc)
            self.retry_after = time.time() + 60
            if os.path.exists(temporary):
                os.remove(temporary)
            return False

    def make_piper_wav(self, text, path):
        if not self.piper or not self.piper_model:
            return False
        temporary = f"{path}.{threading.get_ident()}.tmp.wav"
        try:
            result = subprocess.run(
                [self.piper, "--model", self.piper_model, "--output_file", temporary],
                input=text.encode("utf-8"), stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=30, check=False,
            )
            if result.returncode != 0 or not os.path.exists(temporary):
                if os.path.exists(temporary):
                    os.remove(temporary)
                return False
            os.replace(temporary, path)
            make_private_file(path)
            return True
        except Exception as exc:
            print("[AUDIO] Piper failed:", exc)
            if os.path.exists(temporary):
                os.remove(temporary)
            return False

    def play_audio(self, path):
        extension = os.path.splitext(path)[1].lower()
        names = ["mpg123"] if extension == ".mp3" else []
        names += ["ffplay", "mpv", "cvlc"]
        for name in names:
            if name not in self.players:
                continue
            player = self.players[name]
            if name == "mpg123":
                command = [player, "-q", path]
            elif name == "mpv":
                command = [player, "--no-video", "--really-quiet", path]
            elif name == "ffplay":
                command = [player, "-nodisp", "-autoexit", "-loglevel", "quiet", path]
            else:
                command = [player, "--play-and-exit", "--quiet", path]
            result = subprocess.run(command, check=False, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if result.returncode == 0:
                return True
        return False

    def ensure_audio(self, text, event, name):
        mp3_path, wav_path = self.paths_for(event, name)
        if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
            return mp3_path
        if os.path.exists(wav_path) and os.path.getsize(wav_path) > 0:
            return wav_path
        if self.make_piper_wav(text, wav_path):
            return wav_path
        if self.make_mp3(text, mp3_path):
            return mp3_path
        return None

    def _worker(self):
        while True:
            item = self.queue.get()
            try:
                if item[2] is None:
                    return
                _, _, text, event, name, play = item
                path = self.ensure_audio(text, event, name)
                if not play:
                    continue
                if path and self.play_audio(path):
                    continue
                if self.espeak:
                    subprocess.run(
                        [self.espeak, text], check=False, stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
            except Exception as exc:
                print("[AUDIO]", exc)
            finally:
                self.queue.task_done()

    def say(self, event, name):
        if not self.enabled:
            return
        self.queue.put((0, next(self.counter), self.text_for(event, name), event, name, True))

    def prewarm(self, names):
        if not self.enabled:
            return
        if not self.online_tts and not (self.piper and self.piper_model):
            return
        for name in names:
            for event in ("welcome", "goodbye"):
                self.queue.put((1, next(self.counter), self.text_for(event, name), event, name, False))

    def close(self):
        if self.thread is not None:
            self.queue.put((float("inf"), next(self.counter), None))
            self.thread.join(timeout=2)


class ProofWriter:
    def __init__(self, enabled=True, retention_days=DEFAULT_PROOF_RETENTION_DAYS):
        self.enabled = enabled
        self.retention_days = retention_days
        self.queue = queue.Queue(maxsize=32)
        self.thread = None
        if not enabled:
            return
        ensure_private_dir(PROOF_DIR)
        self.apply_retention()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def apply_retention(self):
        if self.retention_days <= 0:
            return
        cutoff = time.time() - self.retention_days * 86400
        for root, _, files in os.walk(PROOF_DIR):
            for filename in files:
                if not filename.lower().endswith((".jpg", ".jpeg")):
                    continue
                path = os.path.join(root, filename)
                try:
                    if os.path.getmtime(path) < cutoff:
                        os.remove(path)
                except OSError:
                    pass

    def save(self, frame, face_crop, name, event, camera, score, scale):
        if not self.enabled:
            return
        item = (
            frame.copy(), None if face_crop is None else face_crop.copy(),
            name, event, camera, score, scale, datetime.now(),
        )
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            print("[PROOF] Queue full; proof dropped to protect recognition latency")

    def write_item(self, item):
        frame, face_crop, name, event, camera, score, scale, now = item
        base = f"{now.strftime('%Y-%m-%d_%H-%M-%S')}_{event}_{safe_name(name)}_{camera}"
        frame_path = os.path.join(PROOF_DIR, base + "_frame.jpg")
        face_path = os.path.join(PROOF_DIR, base + "_face.jpg")
        cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        make_private_file(frame_path)
        if face_crop is not None:
            cv2.imwrite(face_path, face_crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            make_private_file(face_path)
        new_file = not os.path.exists(LOG_FILE)
        with open(LOG_FILE, "a", newline="") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(["datetime", "camera", "name", "event", "score", "scale", "frame_image", "face_image"])
            writer.writerow([
                now.strftime("%Y-%m-%d %H:%M:%S"), camera, name, event, f"{score:.3f}",
                f"{scale:.3f}", frame_path, face_path,
            ])
        make_private_file(LOG_FILE)

    def _worker(self):
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    return
                self.write_item(item)
            except Exception as exc:
                print("[PROOF]", exc)
            finally:
                self.queue.task_done()

    def close(self):
        if self.thread is not None:
            self.queue.put(None)
            self.thread.join(timeout=2)
            self.apply_retention()


class ThreadedCamera:
    def __init__(self, source, label):
        self.source = str(source)
        self.label = label
        self.file_source = not self.source.isdigit()
        self.cap = None
        self._lock = threading.Lock()
        self._frame = None
        self._fid = 0
        self._stop = False
        self._ended = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def open(self):
        try:
            if self.source.isdigit():
                index = int(self.source)
                if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
                    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
                else:
                    cap = cv2.VideoCapture(index)
            else:
                cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                cap.release()
                return None
            if not self.file_source and sys.platform.startswith("linux"):
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_W)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_H)
                cap.set(cv2.CAP_PROP_FPS, CAP_FPS)
                if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        except Exception:
            return None

    @property
    def ended(self):
        with self._lock:
            return self._ended

    def _loop(self):
        while not self._stop:
            if self.cap is None:
                self.cap = self.open()
                if self.cap is None:
                    if self.file_source:
                        with self._lock:
                            self._ended = True
                        return
                    print(f"[{self.label}] Camera unavailable; retrying in {RECONNECT_SECONDS:.0f}s")
                    time.sleep(RECONNECT_SECONDS)
                    continue
                print(f"[{self.label}] Camera connected")
            try:
                ok, frame = self.cap.read()
            except Exception:
                ok, frame = False, None
            if ok and frame is not None:
                with self._lock:
                    self._frame = frame
                    self._fid += 1
                if self.file_source:
                    time.sleep(1.0 / CAP_FPS)
                continue
            if self.file_source:
                with self._lock:
                    self._ended = True
                return
            old_cap = self.cap
            self.cap = None
            if old_cap is not None:
                old_cap.release()
            print(f"[{self.label}] Camera disconnected; reconnecting")
            time.sleep(RECONNECT_SECONDS)

    def read_latest(self, last_fid):
        with self._lock:
            if self._frame is not None and self._fid != last_fid:
                return self._frame, self._fid
        return None, last_fid

    def release(self):
        self._stop = True
        self._thread.join(timeout=1.5)
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class CameraMonitor:
    def __init__(self, event, camera_name, camera, engine, database, announcer, events, proof):
        self.event = event
        self.camera_name = camera_name
        self.camera = camera
        self.engine = engine
        self.database = database
        self.announcer = announcer
        self.events = events
        self.proof = proof
        self.last_fid = -1
        self.last_process = 0.0
        self.streak = {}
        self.strong = {}
        self.scores = {}
        self.missing = {}
        self.announced = set()
        self.last_debug = 0.0
        self.miss_streak = 0
        self.tracker = FaceTracker()

    def reset_person(self, person):
        self.streak[person] = 0
        self.strong[person] = 0
        self.scores[person] = deque(maxlen=CONFIRM_FRAMES)
        self.announced.discard(person)

    def update_states(self, name, score, strong, now):
        verified = {name} if name is not None else set()
        for person in list(self.streak):
            if person in verified:
                self.missing.pop(person, None)
                continue
            self.missing.setdefault(person, now)
            if now - self.missing[person] >= RESET_SECONDS:
                self.reset_person(person)
                self.missing.pop(person, None)
        if name is None:
            return None
        self.missing.pop(name, None)
        if self.streak.get(name, 0) == 0:
            self.scores[name] = deque(maxlen=CONFIRM_FRAMES)
        self.streak[name] = self.streak.get(name, 0) + 1
        self.strong[name] = self.strong.get(name, 0) + 1 if strong else 0
        self.scores[name].append(score)
        average = sum(self.scores[name]) / len(self.scores[name])
        if self.strong[name] >= FAST_FRAMES:
            return average
        if self.streak[name] >= CONFIRM_FRAMES and average >= CONFIRM_AVG:
            return average
        return None

    def process(self, frame, now):
        started = time.perf_counter()
        result = {
            "box": None, "name": None, "score": 0.0, "status": "no human",
            "scale": 0.0, "crop": None, "detect_ms": 0.0, "recognize_ms": 0.0,
        }
        if self.tracker.is_duplicate(frame):
            result["status"] = "duplicate frame"
            self.update_states(None, 0.0, False, now)
            return result
        roi = self.tracker.roi(frame)
        faces = self.engine.detect(frame, roi=roi, high_resolution=self.miss_streak >= 2)
        if len(faces) == 0 and roi is not None:
            faces = self.engine.detect(frame, roi=None, high_resolution=True)
        result["detect_ms"] = (time.perf_counter() - started) * 1000.0
        if len(faces) == 0:
            self.miss_streak += 1
            self.tracker.note_miss()
            self.update_states(None, 0.0, False, now)
            return result
        face = faces[0]
        x, y, w, h = [int(v) for v in face[:4]]
        result["box"] = (x, y, w, h)
        if w < MIN_FACE_WIDTH or h < MIN_FACE_HEIGHT:
            result["status"] = "face too far"
            self.miss_streak += 1
            self.tracker.note_miss()
            self.update_states(None, 0.0, False, now)
            return result
        if h < FAR_FACE_HEIGHT or w < FAR_FACE_HEIGHT:
            self.miss_streak += 1
        else:
            self.miss_streak = 0
        recognition_started = time.perf_counter()
        zoom_frame, zoom_face, scale, reason = self.engine.prepare(frame, face)
        result["scale"] = scale
        result["crop"] = zoom_frame
        if reason:
            result["status"] = reason
            self.miss_streak += 1
            self.tracker.note_miss()
            self.update_states(None, 0.0, False, now)
            return result
        confirming = any(0 < value < CONFIRM_FRAMES for value in self.streak.values())
        should_recognize = self.tracker.should_recognize(face, confirming)
        self.tracker.note_detection(face)
        if h >= FAR_FACE_HEIGHT and w >= FAR_FACE_HEIGHT:
            self.miss_streak = 0
        if not should_recognize:
            cached = self.tracker.last_recognition or {}
            result["name"] = cached.get("name")
            result["score"] = cached.get("score", 0.0)
            result["status"] = "Tracking"
            result["recognize_ms"] = 0.0
            return result
        try:
            feature = self.engine.recognize_prepared(zoom_frame, zoom_face)
        except Exception as exc:
            result["status"] = f"Recognition error: {exc}"
            self.update_states(None, 0.0, False, now)
            return result
        result["recognize_ms"] = (time.perf_counter() - recognition_started) * 1000.0
        name, score, status, margin = self.database.identify(feature)
        result.update({"name": name, "score": score, "status": status})
        strong = name is not None and score >= FAST_THRESHOLD and margin >= FAST_MARGIN
        average = self.update_states(name, score, strong, now)
        if average is not None and name is not None and name not in self.announced:
            reason = self.events.try_acquire(name, self.event, now)
            if reason is None:
                self.announced.add(name)
                self.announcer.say(self.event, name)
                self.proof.save(frame, zoom_frame, name, self.event, self.camera_name, average, scale)
                result["status"] = "Announced"
            elif reason == "person":
                self.announced.add(name)
                result["status"] = "Duplicate suppressed"
            else:
                result["status"] = "Confirmed; waiting global cooldown"
        elif average is None and name is not None and status == "Verified":
            result["status"] = "Confirming"
        self.tracker.note_recognition(result)
        return result


def display_available():
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def draw_result(frame, result, event, camera_name):
    canvas = frame.copy()
    height, _ = canvas.shape[:2]
    cv2.putText(canvas, f"{camera_name}: {event.upper()}", (10, 28), FONT, 0.6, (255, 255, 0), 2)
    if result["scale"]:
        cv2.putText(canvas, f"face scale {result['scale']:.2f}x", (10, 54), FONT, 0.5, (255, 255, 255), 1)
    box = result["box"]
    if box is not None:
        x, y, w, h = box
        color = (0, 255, 0) if result["status"] in ("Verified", "Announced") else (0, 255, 255)
        if result["name"] is None and result["status"] not in ("no human", "face too far"):
            color = (0, 0, 255)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        label = result["name"] or result["status"]
        if result["name"]:
            label += f" {result['score']:.2f}"
        cv2.putText(canvas, label, (x, max(75, y - 10)), FONT, 0.55, color, 2)
    cv2.putText(canvas, result["status"], (10, height - 12), FONT, 0.5, (255, 255, 255), 1)
    return canvas


def parse_args():
    parser = argparse.ArgumentParser(description="Local-first dual-camera adaptive face recognition")
    parser.add_argument("--welcome-camera", default="0", help="Camera/video source for welcome, default: 0")
    parser.add_argument("--goodbye-camera", default="1", help="Camera/video source for goodbye, default: 1")
    parser.add_argument("--show", action="store_true", help="Show both camera windows")
    parser.add_argument("--no-audio", action="store_true", help="Disable spoken greetings")
    parser.add_argument("--no-proof", action="store_true", help="Disable proof image/CSV writing")
    parser.add_argument("--debug", action="store_true", help="Print detection and recognition timings")
    parser.add_argument("--rebuild-cache", action="store_true", help="Rebuild registered face embeddings")
    parser.add_argument("--acceleration", choices=("cpu", "openvino"), default="cpu", help="OpenCV DNN acceleration backend")
    parser.add_argument("--online-tts", action="store_true", help="Allow network gTTS; default is local-only audio")
    parser.add_argument("--piper-model", help="Local Piper ONNX voice model for offline neural speech")
    parser.add_argument("--proof-retention-days", type=int, default=DEFAULT_PROOF_RETENTION_DAYS, help="Delete proof images older than this many days; 0 disables cleanup")
    parser.add_argument("--self-test", action="store_true", help="Run logic regression tests")
    parser.add_argument("--enrollment-check", action="store_true", help="Validate faces/ photos and embedding cache")
    parser.add_argument("--video-test", help="Run detection/recognition latency regression on a video")
    parser.add_argument("--expected-name", help="Expected registered name for --video-test")
    args = parser.parse_args()
    if args.proof_retention_days < 0:
        parser.error("--proof-retention-days cannot be negative")
    return args


def run_self_tests():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def face(x, y, w, h):
        return np.array([x, y, w, h] + [0] * 10 + [0.9], dtype=np.float32)

    _, _, far_scale = adaptive_face_crop(frame, face(100, 100, 20, 20))
    _, _, close_scale = adaptive_face_crop(frame, face(100, 100, 200, 200))
    assert far_scale > close_scale
    _, huge_box, huge_scale = adaptive_face_crop(frame, face(0, 0, 630, 470))
    assert huge_box[2] <= 192 and huge_box[3] <= 144 and huge_scale < 1.0
    tracker = FaceTracker()
    assert not tracker.is_duplicate(frame)
    assert tracker.is_duplicate(frame)
    monitor = object.__new__(CameraMonitor)
    monitor.streak = {}
    monitor.strong = {}
    monitor.scores = {}
    monitor.missing = {}
    monitor.announced = set()
    assert monitor.update_states("adarsh", 0.8, True, 0.0) is None
    assert monitor.update_states("adarsh", 0.8, True, 0.1) == 0.8
    monitor.update_states(None, 0.0, False, 5.0)
    monitor.update_states(None, 0.0, False, 9.1)
    assert monitor.streak["adarsh"] == 0
    events = GlobalEventController(global_cooldown=2.0, person_cooldown=5.0)
    assert events.try_acquire("adarsh", "welcome", 0.0) is None
    assert events.try_acquire("other", "goodbye", 1.0) == "global"
    assert events.try_acquire("adarsh", "welcome", 3.0) == "person"
    assert events.try_acquire("adarsh", "goodbye", 3.0) is None
    assert events.try_acquire("other", "goodbye", 6.0) is None
    print("dual_camera_v2 self-tests: PASS")


def run_video_test(path, expected_name, acceleration, engine=None, database=None):
    engine = engine or FaceEngine(acceleration)
    database = database or FaceDatabase(engine).load()
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    monitor = CameraMonitor(
        "welcome", "video", None, engine, database,
        AudioAnnouncer(enabled=False), GlobalEventController(), ProofWriter(enabled=False),
    )
    detections = recognitions = 0
    detect_times = recognize_times = 0.0
    seen_names = set()
    frame_count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_count += 1
            result = monitor.process(frame, time.time())
            detections += bool(result["box"])
            recognitions += result["recognize_ms"] > 0 and result["status"] != "duplicate frame"
            detect_times += result["detect_ms"]
            recognize_times += result["recognize_ms"]
            if result["name"]:
                seen_names.add(result["name"])
    finally:
        capture.release()
    if expected_name and expected_name not in seen_names:
        raise AssertionError(f"Expected {expected_name!r}; seen {sorted(seen_names)}")
    print(
        f"[VIDEO TEST] frames={frame_count} detections={detections} recognitions={recognitions} "
        f"avg_detect={detect_times / max(1, frame_count):.1f}ms "
        f"avg_recognize={recognize_times / max(1, frame_count):.1f}ms names={sorted(seen_names)}"
    )
    print("video regression: PASS" if not expected_name or expected_name in seen_names else "video regression: FAIL")


def check_required_paths():
    for path in (DETECTOR_MODEL, RECOGNIZER_MODEL, FACES_DIR):
        if not os.path.exists(path):
            raise FileNotFoundError(path)


def main():
    args = parse_args()
    if args.self_test:
        run_self_tests()
        return
    check_required_paths()
    engine = FaceEngine(args.acceleration)
    if args.enrollment_check:
        database = FaceDatabase(engine, rebuild=args.rebuild_cache).load()
        for issue in database.issues:
            print("[ENROLLMENT]", issue)
        if not database.issues:
            print("[ENROLLMENT] All checks passed")
        return
    if args.video_test:
        database = FaceDatabase(engine, rebuild=args.rebuild_cache).load()
        run_video_test(args.video_test, args.expected_name, args.acceleration, engine, database)
        return
    database = FaceDatabase(engine, rebuild=args.rebuild_cache).load()
    for issue in database.issues:
        print("[ENROLLMENT]", issue)
    events = GlobalEventController()
    proof = ProofWriter(enabled=not args.no_proof, retention_days=args.proof_retention_days)
    announcer = AudioAnnouncer(
        enabled=not args.no_audio, online_tts=args.online_tts, piper_model=args.piper_model,
    )
    announcer.prewarm(database.names)
    show = args.show and display_available()
    if args.show and not show:
        print("[INFO] No display found; running headless")
    cameras = []
    try:
        welcome_camera = ThreadedCamera(args.welcome_camera, "welcome")
        cameras.append(welcome_camera)
        goodbye_camera = ThreadedCamera(args.goodbye_camera, "goodbye")
        cameras.append(goodbye_camera)
        monitors = [
            CameraMonitor("welcome", "camera0", welcome_camera, engine, database, announcer, events, proof),
            CameraMonitor("goodbye", "camera1", goodbye_camera, engine, database, announcer, events, proof),
        ]
        print(f"[INFO] camera0=welcome, camera1=goodbye, acceleration={engine.acceleration}; Ctrl+C to stop")
        running = True
        while running:
            received = False
            for monitor in monitors:
                frame, fid = monitor.camera.read_latest(monitor.last_fid)
                if frame is None:
                    continue
                received = True
                monitor.last_fid = fid
                now = time.time()
                if now - monitor.last_process < PROCESS_INTERVAL:
                    time.sleep(0.002)
                    continue
                monitor.last_process = now
                result = monitor.process(frame, now)
                if show:
                    try:
                        cv2.imshow(f"HelloFace v2 {monitor.camera_name}", draw_result(frame, result, monitor.event, monitor.camera_name))
                    except cv2.error:
                        show = False
                if args.debug and now - monitor.last_debug >= 0.5:
                    monitor.last_debug = now
                    print(
                        f"[DEBUG] {monitor.camera_name} {monitor.event} | "
                        f"detect {result['detect_ms']:.0f} ms | recognize {result['recognize_ms']:.0f} ms | "
                        f"{result['status']} {result['name'] or ''}"
                    )
            if show:
                try:
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        running = False
                except cv2.error:
                    show = False
            if cameras and all(camera.file_source and camera.ended for camera in cameras):
                running = False
            if not received:
                time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        for camera in cameras:
            camera.release()
        announcer.close()
        proof.close()
        if show:
            cv2.destroyAllWindows()
        print("[INFO] Stopped")


if __name__ == "__main__":
    main()
