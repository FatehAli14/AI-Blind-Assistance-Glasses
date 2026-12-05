from collections import Counter, deque
import os
import threading
import time
import cv2
import numpy as np
import pyttsx3

ESP32_STREAM_URL = "http://10.62.252.95:81/stream"
DATASET_DIR = "dataset"
MEMBERS = ["Ali", "Shashank", "Tanish", "Subhamoy"]
TARGET_SAMPLES = 15
CONFIDENCE_THRESHOLD = 75.0  # Balanced for lighting/place shifts
VOTE_WINDOW = 5
CONFIRM_FRAMES = 2
CALLOUT_INTERVAL = 6.0
DISPLAY_WIDTH = 960
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
recognizer = cv2.face.LBPHFaceRecognizer_create()
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

_created_windows = set()
_tts_lock = threading.Lock()
_last_speak_time = -1e9
_speaking = False
_speak_started_at = 0.0
MAX_SPEAK_SECONDS = 4.0


def _speak_worker(phrase: str):
    global _speaking
    engine = None
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
        engine.say(phrase)
        engine.runAndWait()
    except Exception:
        pass
    finally:
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
        with _tts_lock:
            _speaking = False


def speak_callout(phrase: str):
    global _last_speak_time, _speaking, _speak_started_at
    now = time.monotonic()

    with _tts_lock:
        if _speaking and (now - _speak_started_at) > MAX_SPEAK_SECONDS:
            _speaking = False
        if _speaking:
            return
        if (now - _last_speak_time) < CALLOUT_INTERVAL:
            return
        _speaking = True
        _speak_started_at = now

    _last_speak_time = now
    threading.Thread(target=_speak_worker, args=(phrase,), daemon=True).start()


def open_esp_stream(url: str = ESP32_STREAM_URL):
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(url)
    return cap


def read_stream_frame(cap, url: str = ESP32_STREAM_URL):
    ret, frame = cap.read()
    if ret and frame is not None and frame.size > 0:
        return cap, frame

    time.sleep(0.15)
    cap.release()
    new_cap = open_esp_stream(url)
    ret, frame = new_cap.read()
    if ret and frame is not None and frame.size > 0:
        return new_cap, frame
    return new_cap, None


def preprocess_face(gray_img, rect=None):
    if rect is not None:
        x, y, w, h = rect
        roi = gray_img[y:y + h, x:x + w]
    else:
        roi = gray_img
    resized = cv2.resize(roi, (200, 200))
    return _clahe.apply(resized)


def draw_clamped_text(frame, text: str, x: int, y: int, color, scale: float = 0.7, thickness: int = 2):
    h_img, w_img = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    tx = max(10, min(x, w_img - tw - 10))
    ty = y if y > th + 12 else min(h_img - 10, y + th + 24)
    cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def show_frame(win_name: str, frame):
    h, w = frame.shape[:2]
    disp_w = DISPLAY_WIDTH
    disp_h = max(1, int(round(h * (disp_w / float(w)))))
    resized = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

    if win_name not in _created_windows:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, disp_w, disp_h)
        _created_windows.add(win_name)

    cv2.imshow(win_name, resized)


def capture_samples(cap, person_name: str, target_count: int = TARGET_SAMPLES):
    person_dir = os.path.join(DATASET_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)
    existing = len([
        f for f in os.listdir(person_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])
    if existing >= target_count:
        return cap

    win_name = f"ESP32 Capture - {person_name}"
    print(f"[INFO] Capturing ESP32-CAM samples for '{person_name}'. Press 's' save, 'n' next, 'q' quit.")
    saved = existing

    while saved < target_count:
        cap, frame = read_stream_frame(cap, ESP32_STREAM_URL)
        if frame is None:
            key = cv2.waitKey(30) & 0xFF
            if key == ord("n"):
                break
            if key == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                raise SystemExit(0)
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=6, minSize=(70, 70)
        )

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 180, 0), 2)
            draw_clamped_text(
                frame,
                f"{person_name}: {saved}/{target_count} ['s' save | 'n' next]",
                x,
                y - 10,
                (255, 180, 0),
                scale=0.65,
                thickness=2,
            )

        show_frame(win_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") and len(faces) > 0:
            face_roi = preprocess_face(gray, faces[0])
            saved += 1
            cv2.imwrite(os.path.join(person_dir, f"{saved}.jpg"), face_roi)
            print(f"[INFO] Saved sample {saved}/{target_count} for {person_name}")
        elif key == ord("n"):
            break
        elif key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            raise SystemExit(0)

    if win_name in _created_windows:
        cv2.destroyWindow(win_name)
        _created_windows.discard(win_name)

    return cap


def load_dataset():
    images, labels, label_to_name = [], [], {}
    os.makedirs(DATASET_DIR, exist_ok=True)
    next_id = 0

    for person_name in sorted(os.listdir(DATASET_DIR)):
        person_dir = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue

        person_images = []
        for fname in sorted(os.listdir(person_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img_path = os.path.join(person_dir, fname)
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue

            detected = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
            )
            if len(detected) > 0:
                best_rect = max(detected, key=lambda r: r[2] * r[3])
                roi = preprocess_face(gray, best_rect)
            else:
                roi = preprocess_face(gray, None)

            person_images.append(roi)

        if person_images:
            label_to_name[next_id] = person_name
            for roi in person_images:
                images.append(roi)
                labels.append(next_id)
            next_id += 1

    return images, np.array(labels, dtype=np.int32), label_to_name


def run_recognition(cap, label_to_name: dict):
    win_name = "ESP32 Face Recognition"
    vote_history = deque(maxlen=VOTE_WINDOW)
    print("[INFO] Live ESP32-CAM recognition started. Press 'q' to quit.")

    while True:
        cap, frame = read_stream_frame(cap, ESP32_STREAM_URL)
        if frame is None:
            if (cv2.waitKey(30) & 0xFF) == ord("q"):
                break
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=7, minSize=(80, 80)
        )

        if len(faces) == 0:
            vote_history.clear()
            show_frame(win_name, frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
            continue

        for (x, y, w, h) in faces:
            roi = preprocess_face(gray, (x, y, w, h))
            label_id, confidence = recognizer.predict(roi)

            if confidence < CONFIDENCE_THRESHOLD and label_id in label_to_name:
                candidate = label_to_name[label_id]
                match_pct = max(0, min(100, int(100 - confidence)))
            else:
                candidate = "Unknown"
                match_pct = 0

            vote_history.append(candidate)
            counts = Counter(vote_history)

            known_counts = {
                name: cnt for name, cnt in counts.items() if name != "Unknown"
            }
            if known_counts:
                top_known, top_cnt = max(known_counts.items(), key=lambda item: item[1])
                stable_name = top_known if top_cnt >= CONFIRM_FRAMES else "Unknown"
            else:
                stable_name = "Unknown"

            if stable_name != "Unknown":
                label_text = (
                    f"{stable_name} ({match_pct}%)"
                    if candidate == stable_name
                    else stable_name
                )
                color = (0, 220, 0)
                speak_callout(f"I see {stable_name}")
            else:
                label_text = "Unknown"
                color = (0, 140, 255)
                speak_callout("I see an unregistered face")

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            draw_clamped_text(frame, label_text, x, y - 10, color, scale=0.75, thickness=2)

        show_frame(win_name, frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    cap = open_esp_stream(ESP32_STREAM_URL)
    if not cap.isOpened():
        print(f"[ERROR] Could not open ESP32-CAM stream: {ESP32_STREAM_URL}")
        raise SystemExit(1)

    try:
        for member in MEMBERS:
            if member.strip():
                cap = capture_samples(cap, member.strip(), target_count=TARGET_SAMPLES)

        images, labels, label_to_name = load_dataset()
        if len(images) == 0:
            print("[ERROR] No training images found in dataset/.")
            raise SystemExit(1)

        recognizer.train(images, labels)
        print(f"[INFO] Trained on {len(images)} samples for: {list(label_to_name.values())}")
        run_recognition(cap, label_to_name)
    finally:
        cap.release()
        cv2.destroyAllWindows()