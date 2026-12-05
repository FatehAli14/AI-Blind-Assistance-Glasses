import queue
import threading
import time
import cv2
import pyttsx3
from inference_sdk import InferenceConfiguration, InferenceHTTPClient

# --- Configuration ---
ROBOFLOW_API_KEY = "J8QZgGSLf9Akt8AD8hdR"
ROBOFLOW_MODEL_ID = "american-sign-language-letters-gxpdm/4"
ROBOFLOW_API_URL = "https://serverless.roboflow.com"

ESP32_IP = "10.62.252.95"
STREAM_URL = f"http://{ESP32_IP}:81/stream"

INFER_WIDTH = 480
INFER_HEIGHT = 360

GESTURE_WIDTH = 320
GESTURE_HEIGHT = 240

CONFIDENCE_THRESHOLD = 0.45
MIN_CONSECUTIVE_MATCHES = 2
MIN_REQUEST_INTERVAL = 0.45
MIN_ANY_SPEECH_INTERVAL_SEC = 1.1  # Minimum gap between any two spoken callouts
SAME_PHRASE_COOLDOWN_SEC = 1.8     # Cooldown before repeating the exact same phrase

VALID_ASL_LETTERS = {
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y",
}

# --- Initialize Roboflow Client ---
client = InferenceHTTPClient(
    api_url=ROBOFLOW_API_URL,
    api_key=ROBOFLOW_API_KEY,
)
client.configure(InferenceConfiguration(api_key_transport="header"))

# --- Shared State & Speech Queue ---
state_lock = threading.Lock()
latest_raw_frame = None
latest_infer_frame = None
latest_predictions = []
is_inferring = False
running = True

speech_lock = threading.Lock()
speech_queue = queue.Queue()
last_spoken_text = None
last_spoken_timestamp = 0.0


def speak_once(text: str):
    """Create a fresh pyttsx3 engine per utterance to avoid Windows SAPI thread hangs."""
    engine = None
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 190)
        engine.say(text)
        engine.runAndWait()
    except Exception as exc:
        print(f"TTS error: {exc}")
    finally:
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass


def speech_worker():
    while running or not speech_queue.empty():
        try:
            text = speech_queue.get(timeout=0.15)
        except queue.Empty:
            continue

        while not speech_queue.empty():
            try:
                text = speech_queue.get_nowait()
                speech_queue.task_done()
            except queue.Empty:
                break

        speak_once(text)
        speech_queue.task_done()


def maybe_speak(text: str):
    global last_spoken_text, last_spoken_timestamp
    now = time.time()

    with speech_lock:
        elapsed = now - last_spoken_timestamp
        if elapsed < MIN_ANY_SPEECH_INTERVAL_SEC:
            return

        if text == last_spoken_text and elapsed < SAME_PHRASE_COOLDOWN_SEC:
            return

        last_spoken_text = text
        last_spoken_timestamp = now
        print(f"[SPEAK] {text}")
        speech_queue.put(text)


def open_stream(url):
    cap = cv2.VideoCapture(url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def stream_reader_worker():
    """Continuously grabs the latest frame from the ESP32-CAM stream without blocking UI/gestures."""
    global latest_raw_frame

    cap = open_stream(STREAM_URL)
    if not cap.isOpened():
        print(f"Error: Could not open ESP32-CAM stream at {STREAM_URL}")
        return

    print(f"Connected to {STREAM_URL}")
    failed_reads = 0

    try:
        while running:
            ret, frame = cap.read()
            if not ret or frame is None:
                failed_reads += 1
                if failed_reads % 25 == 1:
                    print(f"Warning: Stream read failed from {STREAM_URL}, retrying...")
                time.sleep(0.05)
                if failed_reads >= 60:
                    cap.release()
                    time.sleep(0.5)
                    cap = open_stream(STREAM_URL)
                    failed_reads = 0
                continue

            failed_reads = 0
            with state_lock:
                latest_raw_frame = frame
    finally:
        cap.release()


class ActionGestureDetector:
    """
    Lag-tolerant motion detector on downscaled frames:
    - 'Hello': dominant horizontal back-and-forth hand wave
    - 'Bye': dominant vertical up-and-down hand wave
    """

    def __init__(self):
        self.prev_gray = None
        self.motion_points = []
        self.frame_tick = 0

    def _get_motion_centroid(self, gray, gh, gw):
        diff = cv2.absdiff(self.prev_gray, gray)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        thresh[: int(gh * 0.15), :] = 0

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_DILATE, kernel, iterations=1)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < (gw * gh) * 0.012:
            return None

        x, y, bw, bh = cv2.boundingRect(largest)
        return (x + bw / 2.0) / gw, (y + bh / 2.0) / gh

    def _count_turns(self, values, min_step=0.025):
        turns = 0
        last_dir = 0
        for i in range(1, len(values)):
            delta = values[i] - values[i - 1]
            if abs(delta) < min_step:
                continue
            direction = 1 if delta > 0 else -1
            if last_dir != 0 and direction != last_dir:
                turns += 1
            last_dir = direction
        return turns

    def update(self, bgr_frame):
        self.frame_tick += 1
        if self.frame_tick % 2 != 0:
            return None

        now = time.time()
        small = cv2.resize(bgr_frame, (GESTURE_WIDTH, GESTURE_HEIGHT))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (11, 11), 0)

        if self.prev_gray is None:
            self.prev_gray = gray
            return None

        centroid = self._get_motion_centroid(gray, GESTURE_HEIGHT, GESTURE_WIDTH)
        self.prev_gray = gray

        if centroid is None:
            return None

        cx, cy = centroid
        self.motion_points.append((now, cx, cy))
        self.motion_points = [pt for pt in self.motion_points if now - pt[0] <= 1.40]

        if len(self.motion_points) < 4:
            return None

        xs = [pt[1] for pt in self.motion_points]
        ys = [pt[2] for pt in self.motion_points]

        x_span = max(xs) - min(xs)
        y_span = max(ys) - min(ys)

        x_turns = self._count_turns(xs, min_step=0.025)
        y_turns = self._count_turns(ys, min_step=0.025)

        if x_span > 0.10 and x_turns >= 2 and x_span > (y_span * 1.25):
            self.motion_points.clear()
            return "Hello"

        if y_span > 0.10 and y_turns >= 2 and y_span > (x_span * 1.25):
            self.motion_points.clear()
            return "Bye"

        return None


def inference_worker():
    global latest_predictions, is_inferring
    last_call_time = 0.0
    candidate_label = None
    match_count = 0

    while running:
        frame_to_send = None
        now = time.time()

        with state_lock:
            if latest_infer_frame is not None and not is_inferring and (now - last_call_time >= MIN_REQUEST_INTERVAL):
                frame_to_send = latest_infer_frame.copy()
                is_inferring = True
                last_call_time = now

        if frame_to_send is None:
            time.sleep(0.01)
            continue

        try:
            resized = cv2.resize(frame_to_send, (INFER_WIDTH, INFER_HEIGHT))
            result = client.infer(resized, model_id=ROBOFLOW_MODEL_ID)
            preds = result.get("predictions", [])

            asl_preds = [
                p for p in preds
                if str(p.get("class", "")).strip().upper() in VALID_ASL_LETTERS
                and float(p.get("confidence", 0.0)) >= CONFIDENCE_THRESHOLD
            ]

            if asl_preds:
                summary = [(str(p.get("class")).strip().upper(), round(float(p.get("confidence", 0.0)), 2)) for p in asl_preds]
                print("ASL Predictions:", summary)

                best = max(asl_preds, key=lambda p: float(p.get("confidence", 0.0)))
                raw_label = str(best.get("class", "")).strip().upper()

                if raw_label == candidate_label:
                    match_count += 1
                else:
                    candidate_label = raw_label
                    match_count = 1

                if match_count >= MIN_CONSECUTIVE_MATCHES:
                    maybe_speak(raw_label)
            else:
                candidate_label = None
                match_count = 0

            with state_lock:
                latest_predictions = asl_preds
        except Exception as exc:
            print(f"Inference error: {exc}")
        finally:
            with state_lock:
                is_inferring = False


def draw_predictions(frame, predictions):
    frame_h, frame_w = frame.shape[:2]
    scale_x = frame_w / INFER_WIDTH
    scale_y = frame_h / INFER_HEIGHT

    for pred in predictions:
        conf = float(pred.get("confidence", 0.0))
        label = str(pred.get("class", "")).strip().upper()
        if label not in VALID_ASL_LETTERS or conf < CONFIDENCE_THRESHOLD:
            continue

        if all(k in pred for k in ("x", "y", "width", "height")):
            x_center = float(pred["x"]) * scale_x
            y_center = float(pred["y"]) * scale_y
            w = float(pred["width"]) * scale_x
            h = float(pred["height"]) * scale_y

            x1 = max(0, int(x_center - w / 2))
            y1 = max(0, int(y_center - h / 2))
            x2 = min(frame_w - 1, int(x_center + w / 2))
            y2 = min(frame_h - 1, int(y_center + h / 2))

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f"{label} ({conf:.2f})"
            cv2.putText(
                frame,
                text,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
            )


def main():
    global latest_infer_frame, running

    window_name = "Blind Assistant Sign Language (ESP32-CAM)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    gesture_detector = ActionGestureDetector()
    reader_thread = threading.Thread(target=stream_reader_worker, daemon=True)
    tts_thread = threading.Thread(target=speech_worker, daemon=True)
    infer_thread = threading.Thread(target=inference_worker, daemon=True)

    reader_thread.start()
    tts_thread.start()
    infer_thread.start()

    print("Starting ESP32-CAM sign & action detector. Press 'q' to quit.")

    try:
        while True:
            with state_lock:
                frame = None if latest_raw_frame is None else latest_raw_frame.copy()
                if frame is not None:
                    latest_infer_frame = frame
                current_preds = list(latest_predictions)

            if frame is None:
                time.sleep(0.02)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            action_trigger = gesture_detector.update(frame)
            if action_trigger:
                maybe_speak(action_trigger)

            draw_predictions(frame, current_preds)
            cv2.imshow(window_name, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        running = False
        reader_thread.join(timeout=1.0)
        infer_thread.join(timeout=1.0)
        tts_thread.join(timeout=1.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()