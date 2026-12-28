#!/usr/bin/env python3
"""Dual-camera face recognition with adaptive face zoom and spoken greetings."""

import argparse
import csv
import importlib.util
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
CACHE_DIR = os.path.join(BASE_DIR, "face_cache")
AUDIO_CACHE_DIR = os.path.join(BASE_DIR, "audio_cache")
PROOF_DIR = os.path.join(BASE_DIR, "proof_dual")
LOG_FILE = os.path.join(PROOF_DIR, "log.csv")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

CAP_W, CAP_H = 640, 480
CAP_FPS = 15
PROCESS_FPS = 10
PROCESS_INTERVAL = 1.0 / PROCESS_FPS
DETECT_WIDTH = 320
RECOGNITION_SIZE = 192
DETECT_CONF = 0.85
MIN_FACE_HEIGHT = 12
MIN_FACE_WIDTH = 12
MIN_SHARPNESS = 25.0
TARGET_FACE_RATIO = 0.55
MIN_CROP_SIDE = 64
MAX_FACES = 1

STRICT_THRESHOLD = 0.50
MARGIN = 0.10
CONFIRM_FRAMES = 4
CONFIRM_AVG = 0.55
FAST_THRESHOLD = 0.65
FAST_MARGIN = 0.20
FAST_FRAMES = 2
RESET_SECONDS = 4.0
ENROLL_CONF = 0.90
ENROLL_MAX_SIDE = 800
CACHE_MTIME_TOLERANCE = 5.0

HAVE_GTTS = importlib.util.find_spec("gtts") is not None
FONT = cv2.FONT_HERSHEY_SIMPLEX


def safe_name(name):
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)


def try_load_npy(path):
    try:
        arr = np.load(path, allow_pickle=False)
        if arr.shape == (1, 128) and arr.dtype == np.float32:
            return arr
    except Exception:
        pass
    return None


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


class FaceEngine:
    def __init__(self):
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError("OpenCV with FaceDetectorYN and FaceRecognizerSF is required")
        self.detector = cv2.FaceDetectorYN.create(
            DETECTOR_MODEL, "", (DETECT_WIDTH, 240), DETECT_CONF, 0.3, 100,
            cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
        )
        self.recognizer = cv2.FaceRecognizerSF.create(
            RECOGNIZER_MODEL, "", cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
        )
        self._input_size = None

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, DETECT_WIDTH / float(width))
        detect_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        if self._input_size != detect_size:
            self.detector.setInputSize(detect_size)
            self._input_size = detect_size
        small = frame if scale == 1.0 else cv2.resize(frame, detect_size, interpolation=cv2.INTER_AREA)
        _, faces = self.detector.detect(small)
        if faces is None or len(faces) == 0:
            return []
        faces = faces.copy()
        if scale < 1.0:
            faces[:, :14] /= scale
        order = np.argsort(-(faces[:, 2] * faces[:, 3]))[:MAX_FACES]
        return faces[order]

    def recognize(self, frame, face):
        zoom_frame, zoom_face, scale = adaptive_face_crop(frame, face)
        ok, reason = face_quality_ok(zoom_frame, zoom_face)
        if not ok:
            return None, reason, scale, zoom_frame, zoom_face
        aligned = self.recognizer.alignCrop(zoom_frame, zoom_face)
        feature = self.recognizer.feature(aligned)
        return feature, "", scale, zoom_frame, zoom_face


class FaceDatabase:
    def __init__(self, engine, rebuild=False):
        self.engine = engine
        self.rebuild = rebuild
        self.matrix = None
        self.slices = None
        self.names = []

    def compute_embedding(self, image_path, enroll_detector):
        image = cv2.imread(image_path)
        if image is None:
            return None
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
        if faces is None or len(faces) != 1 or float(faces[0][14]) < ENROLL_CONF:
            return None
        aligned = self.engine.recognizer.alignCrop(image, faces[0])
        return self.engine.recognizer.feature(aligned).astype(np.float32)

    def load(self):
        os.makedirs(CACHE_DIR, exist_ok=True)
        if self.rebuild and os.path.isdir(CACHE_DIR):
            for entry in os.listdir(CACHE_DIR):
                path = os.path.join(CACHE_DIR, entry)
                if os.path.isdir(path):
                    shutil.rmtree(path)
        enroll_detector = cv2.FaceDetectorYN.create(
            DETECTOR_MODEL, "", (320, 320), ENROLL_CONF, 0.3, 100,
            cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU
        )
        database = {}
        for person in sorted(os.listdir(FACES_DIR)):
            person_dir = os.path.join(FACES_DIR, person)
            if not os.path.isdir(person_dir):
                continue
            person_cache = os.path.join(CACHE_DIR, person)
            os.makedirs(person_cache, exist_ok=True)
            features = []
            for filename in sorted(os.listdir(person_dir)):
                if not filename.lower().endswith(IMAGE_EXTS):
                    continue
                image_path = os.path.join(person_dir, filename)
                npy_path = os.path.join(person_cache, filename + ".npy")
                feature = None if self.rebuild else try_load_npy(npy_path)
                if feature is not None and os.path.exists(npy_path):
                    age = os.path.getmtime(image_path) - os.path.getmtime(npy_path)
                    if age > CACHE_MTIME_TOLERANCE:
                        feature = None
                if feature is None:
                    feature = self.compute_embedding(image_path, enroll_detector)
                    if feature is None:
                        print("[CACHE] Skipped:", image_path)
                        continue
                    np.save(npy_path, feature)
                features.append(feature)
            if features:
                database[person] = features
                print("[REGISTERED]", person, len(features), "images")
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
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.queue = queue.Queue()
        self.thread = None
        self.retry_after = 0.0
        self.player = None
        self.espeak = None
        if not enabled:
            return
        self.player = (
            shutil.which("mpg123")
            or shutil.which("mpv")
            or shutil.which("ffplay")
            or shutil.which("cvlc")
        )
        self.espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        if not self.player and not self.espeak:
            print("[AUDIO] No audio player found; speech disabled")
            self.enabled = False
            return
        os.makedirs(AUDIO_CACHE_DIR, exist_ok=True)
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def make_mp3(self, text, path):
        if not HAVE_GTTS or time.time() < self.retry_after:
            return False
        temporary = f"{path}.{threading.get_ident()}.tmp"
        try:
            from gtts import gTTS
            gTTS(text=text, lang="en", tld="com", slow=False).save(temporary)
            os.replace(temporary, path)
            return True
        except Exception as exc:
            print("[AUDIO] gTTS failed:", exc)
            self.retry_after = time.time() + 60
            if os.path.exists(temporary):
                os.remove(temporary)
            return False

    def play_mp3(self, path):
        name = os.path.basename(self.player)
        if name == "mpg123":
            command = [self.player, "-q", path]
        elif name == "mpv":
            command = [self.player, "--no-video", "--really-quiet", path]
        elif name == "ffplay":
            command = [self.player, "-nodisp", "-autoexit", "-loglevel", "quiet", path]
        else:
            command = [self.player, "--play-and-exit", "--quiet", path]
        subprocess.run(command, check=False, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _worker(self):
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    return
                text, path = item
                have_mp3 = os.path.exists(path) and os.path.getsize(path) > 0
                if not have_mp3:
                    have_mp3 = self.make_mp3(text, path)
                if have_mp3 and self.player:
                    self.play_mp3(path)
                elif self.espeak:
                    subprocess.run(
                        [self.espeak, text], check=False, stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
            except Exception as exc:
                print("[AUDIO]", exc)
            finally:
                self.queue.task_done()

    def say(self, event, name):
        if not self.enabled:
            return
        spoken_name = name.replace("_", " ")
        word = "Welcome" if event == "welcome" else "Goodbye"
        text = f"{word}, {spoken_name}"
        path = os.path.join(AUDIO_CACHE_DIR, f"{event}_{safe_name(name)}.mp3")
        self.queue.put((text, path))

    def close(self):
        if self.thread is not None:
            self.queue.put(None)
            self.thread.join(timeout=2)


class ThreadedCamera:
    def __init__(self, source, label):
        self.label = label
        self.file_source = not str(source).isdigit()
        self.cap = self.open(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open {label} camera: {source}")
        if str(source).isdigit() and sys.platform.startswith("linux"):
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_H)
            self.cap.set(cv2.CAP_PROP_FPS, CAP_FPS)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame = None
        self._fid = 0
        self._stop = False
        self._failed = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def open(source):
        source = str(source)
        if source.isdigit():
            index = int(source)
            if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2"):
                return cv2.VideoCapture(index, cv2.CAP_V4L2)
            return cv2.VideoCapture(index)
        return cv2.VideoCapture(source)

    @property
    def failed(self):
        with self._lock:
            return self._failed

    def _loop(self):
        failures = 0
        while not self._stop:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                failures += 1
                if failures >= 150:
                    with self._lock:
                        self._failed = True
                    return
                time.sleep(0.03)
                continue
            failures = 0
            with self._lock:
                self._frame = frame
                self._fid += 1
            if self.file_source:
                time.sleep(1.0 / CAP_FPS)

    def read_latest(self, last_fid):
        with self._lock:
            if self._failed:
                return None, last_fid
            if self._frame is not None and self._fid != last_fid:
                return self._frame, self._fid
        return None, last_fid

    def release(self):
        self._stop = True
        self._thread.join(timeout=1.5)
        self.cap.release()


def save_proof(frame, face_crop, name, event, camera, score, scale):
    os.makedirs(PROOF_DIR, exist_ok=True)
    now = datetime.now()
    base = f"{now.strftime('%Y-%m-%d_%H-%M-%S')}_{event}_{safe_name(name)}_{camera}"
    frame_path = os.path.join(PROOF_DIR, base + "_frame.jpg")
    face_path = os.path.join(PROOF_DIR, base + "_face.jpg")
    cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if face_crop is not None:
        cv2.imwrite(face_path, face_crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["datetime", "camera", "name", "event", "score", "scale", "frame_image", "face_image"])
        writer.writerow([
            now.strftime("%Y-%m-%d %H:%M:%S"), camera, name, event, f"{score:.3f}",
            f"{scale:.3f}", frame_path, face_path,
        ])


class CameraMonitor:
    def __init__(self, event, camera_name, camera, engine, database, announcer):
        self.event = event
        self.camera_name = camera_name
        self.camera = camera
        self.engine = engine
        self.database = database
        self.announcer = announcer
        self.last_fid = -1
        self.last_process = 0.0
        self.streak = {}
        self.strong = {}
        self.scores = {}
        self.missing = {}
        self.announced = set()
        self.last_debug = 0.0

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
        confirmed = False
        if self.strong[name] >= FAST_FRAMES:
            confirmed = True
        elif self.streak[name] >= CONFIRM_FRAMES and average >= CONFIRM_AVG:
            confirmed = True
        if confirmed and name not in self.announced:
            self.announced.add(name)
            return average
        return None

    def process(self, frame, now):
        started = time.perf_counter()
        result = {
            "box": None, "name": None, "score": 0.0, "status": "no human",
            "scale": 0.0, "crop": None, "detect_ms": 0.0, "recognize_ms": 0.0,
        }
        faces = self.engine.detect(frame)
        result["detect_ms"] = (time.perf_counter() - started) * 1000.0
        if len(faces) == 0:
            self.update_states(None, 0.0, False, now)
            return result
        face = faces[0]
        x, y, w, h = [int(v) for v in face[:4]]
        result["box"] = (x, y, w, h)
        if w < MIN_FACE_WIDTH or h < MIN_FACE_HEIGHT:
            result["status"] = "face too far"
            self.update_states(None, 0.0, False, now)
            return result
        recognition_started = time.perf_counter()
        feature, reason, scale, crop, _ = self.engine.recognize(frame, face)
        result["recognize_ms"] = (time.perf_counter() - recognition_started) * 1000.0
        result["scale"] = scale
        result["crop"] = crop
        if feature is None:
            result["status"] = reason
            self.update_states(None, 0.0, False, now)
            return result
        name, score, status, margin = self.database.identify(feature)
        result.update({"name": name, "score": score, "status": status})
        strong = name is not None and score >= FAST_THRESHOLD and margin >= FAST_MARGIN
        average = self.update_states(name, score, strong, now)
        if average is None and name is not None and status == "Verified":
            result["status"] = "Confirming"
        if average is not None:
            self.announcer.say(self.event, name)
            save_proof(frame, crop, name, self.event, self.camera_name, average, scale)
            result["status"] = "Announced"
        return result


def display_available():
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def draw_result(frame, result, event, camera_name):
    canvas = frame.copy()
    height, width = canvas.shape[:2]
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
    parser = argparse.ArgumentParser(description="Dual-camera adaptive face recognition")
    parser.add_argument("--welcome-camera", default="0", help="Camera/video source for welcome, default: 0")
    parser.add_argument("--goodbye-camera", default="1", help="Camera/video source for goodbye, default: 1")
    parser.add_argument("--show", action="store_true", help="Show both camera windows")
    parser.add_argument("--no-audio", action="store_true", help="Disable spoken greetings")
    parser.add_argument("--debug", action="store_true", help="Print detection and recognition timings")
    parser.add_argument("--rebuild-cache", action="store_true", help="Rebuild registered face embeddings")
    return parser.parse_args()


def main():
    args = parse_args()
    for path in (DETECTOR_MODEL, RECOGNIZER_MODEL, FACES_DIR):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    show = args.show and display_available()
    if args.show and not show:
        print("[INFO] No display found; running headless")
    engine = FaceEngine()
    database = FaceDatabase(engine, rebuild=args.rebuild_cache).load()
    announcer = AudioAnnouncer(enabled=not args.no_audio)
    cameras = []
    try:
        welcome_camera = ThreadedCamera(args.welcome_camera, "welcome")
        cameras.append(welcome_camera)
        goodbye_camera = ThreadedCamera(args.goodbye_camera, "goodbye")
        cameras.append(goodbye_camera)
        monitors = [
            CameraMonitor("welcome", "camera0", welcome_camera, engine, database, announcer),
            CameraMonitor("goodbye", "camera1", goodbye_camera, engine, database, announcer),
        ]
        print("[INFO] camera0=welcome, camera1=goodbye; Ctrl+C to stop")
        running = True
        while running:
            received = False
            for monitor in monitors:
                frame, fid = monitor.camera.read_latest(monitor.last_fid)
                if monitor.camera.failed:
                    raise RuntimeError(f"{monitor.camera_name} camera stopped")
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
                        cv2.imshow(f"HelloFace {monitor.camera_name}", draw_result(frame, result, monitor.event, monitor.camera_name))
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
            if not received:
                time.sleep(0.005)
    except KeyboardInterrupt:
        pass
    finally:
        for camera in cameras:
            camera.release()
        announcer.close()
        if show:
            cv2.destroyAllWindows()
        print("[INFO] Stopped")


if __name__ == "__main__":
    main()
