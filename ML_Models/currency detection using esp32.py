r"""Indian Currency Note & Coin Detection + Voice Callout for VS Code & ESP32-CAM
=============================================================================
Features & Improvements in this version:
  1. Restored Instant Rs. 100 Note Detection:
       - Lowered the confidence floor on `100_Rupees` from 0.65 to 0.42 (matching all other
         banknotes) so Rs. 100 notes are recognized easily on the ESP32-CAM feed.
       - Dropped the 2-frame delay: `100_Rupees` now responds INSTANTLY on 1 single frame!
       - Relaxed the skin filter from 22% to 45% so holding a note with your fingers
         visible never blocks the note.
  2. Maintained Zero False-Alarm Guards:
       - Face & head overlap prevention (`overlaps_user_head`) keeps your face blocked.
       - Blank white paper rejection stays active.
       - Rs. 50 note wood/furniture filter prevents spurious 50 Rs triggers.
       - 1 Rs coin 75% confidence gate & 3-frame confirmation prevents 1 Rs coin triggers.
  3. Default ESP32-CAM IP Stream URL:
       - Defaulted to `http://10.62.252.95:81/stream` so you can launch directly with
         `python -u C:\Users\syedf\indian_currency_detector_vscode.py`.

Required packages (run in VS Code terminal):
  pip install opencv-python numpy pyttsx3
"""

import argparse
import base64
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor

print("[STARTUP] Initializing Indian Currency Note & Coin Detector in VS Code...", flush=True)

import cv2
import numpy as np

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
PROFILE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_profileface.xml"
)

# Optional imports handled gracefully
try:
    import pyttsx3
    HAS_TTS = True
except ImportError:
    HAS_TTS = False
    print("[WARNING] `pyttsx3` not installed. Voice callout disabled (run `pip install pyttsx3`).", flush=True)

try:
    import serial
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False


SPOKEN_LABELS = {
    "1_Rupee_Coin": "1 Rupee coin detected",
    "2_Rupee_Coin": "2 Rupee coin detected",
    "5_Rupee_Coin": "5 Rupee coin detected",
    "10_Rupee_Coin": "10 Rupee coin detected",
    "20_Rupee_Coin": "20 Rupee coin detected",
    "5_Rupees": "5 Rupee note detected",
    "10_Rupees": "10 Rupee note detected",
    "20_Rupees": "20 Rupee note detected",
    "50_Rupees": "50 Rupee note detected",
    "100_Rupees": "100 Rupee note detected",
    "200_Rupees": "200 Rupee note detected",
    "500_Rupees": "500 Rupee note detected",
    "2000_Rupees": "2000 Rupee note detected",
}

NOTE_COLORS_BGR = {
    "1_Rupee_Coin": (210, 210, 210),   # Silver
    "2_Rupee_Coin": (210, 210, 210),   # Silver
    "5_Rupee_Coin": (40, 195, 245),    # Brass/Gold
    "10_Rupee_Coin": (0, 215, 255),    # Bi-metallic Gold/Silver
    "20_Rupee_Coin": (45, 190, 230),   # Brass/Copper
    "5_Rupees": (60, 160, 60),         # Green
    "10_Rupees": (42, 82, 165),        # Chocolate brown
    "20_Rupees": (50, 205, 154),       # Greenish yellow
    "50_Rupees": (235, 206, 135),      # Fluorescent blue
    "100_Rupees": (219, 112, 147),     # Lavender
    "200_Rupees": (0, 140, 255),       # Bright yellow/orange
    "500_Rupees": (128, 128, 128),     # Stone grey
    "2000_Rupees": (180, 105, 255),    # Magenta
    "Background": (80, 80, 80),
}


def compute_flesh_skin_ratio(roi_bgr: np.ndarray) -> float:
    """Computes fraction of pixels matching red-dominant live human skin in YCrCb."""
    if roi_bgr.size == 0:
        return 0.0
    rh, rw = roi_bgr.shape[:2]
    if rh < 10 or rw < 10:
        return 0.0

    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1].astype(np.int16)
    cb = ycrcb[:, :, 2].astype(np.int16)

    flesh_mask = (
        (cr >= 140)
        & (cr <= 176)
        & (cb >= 78)
        & (cb <= 124)
        & ((cr - cb) >= 26)
    )
    return float(np.count_nonzero(flesh_mask)) / float(flesh_mask.size)


def compute_warm_wood_ratio(roi_bgr: np.ndarray) -> float:
    """Computes fraction of pixels with warm brown/wood/red tones in HSV and YCrCb."""
    if roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    cr = ycrcb[:, :, 1].astype(np.int16)
    cb = ycrcb[:, :, 2].astype(np.int16)

    warm_mask = (
        ((hue <= 25) | (hue >= 168))
        & (sat >= 35)
        & ((cr - cb) >= 12)
    )
    return float(np.count_nonzero(warm_mask)) / float(warm_mask.size)


class LiveHeadTracker:
    """Tracks the user's live human head across frames with a 3.0-second rolling memory."""

    def __init__(self, memory_sec: float = 3.0):
        self.memory_sec = memory_sec
        self.last_heads: list[tuple[int, int, int, int]] = []
        self.last_seen_time = 0.0
        self._lock = threading.Lock()

    def update(self, frame_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)

        min_w, min_h = int(w * 0.16), int(h * 0.18)
        raw_faces = []

        if not FACE_CASCADE.empty():
            det = FACE_CASCADE.detectMultiScale(
                gray_eq, scaleFactor=1.12, minNeighbors=5, minSize=(min_w, min_h)
            )
            for fx, fy, fw, fh in det:
                raw_faces.append((int(fx), int(fy), int(fw), int(fh)))

        if not raw_faces and not PROFILE_CASCADE.empty():
            det_p = PROFILE_CASCADE.detectMultiScale(
                gray_eq, scaleFactor=1.12, minNeighbors=5, minSize=(min_w, min_h)
            )
            for fx, fy, fw, fh in det_p:
                raw_faces.append((int(fx), int(fy), int(fw), int(fh)))

        verified_heads = []
        for fx, fy, fw, fh in raw_faces:
            x1, y1 = max(0, fx), max(0, fy)
            x2, y2 = min(w, fx + fw), min(h, fy + fh)
            roi = frame_bgr[y1:y2, x1:x2]
            if compute_flesh_skin_ratio(roi) >= 0.20:
                px, py_top, py_bot = int(fw * 0.15), int(fh * 0.18), int(fh * 0.25)
                hx1 = max(0, x1 - px)
                hy1 = max(0, y1 - py_top)
                hx2 = min(w, x2 + px)
                hy2 = min(h, y2 + py_bot)
                verified_heads.append((hx1, hy1, hx2, hy2))

        now = time.time()
        with self._lock:
            if verified_heads:
                self.last_heads = verified_heads
                self.last_seen_time = now
            elif (now - self.last_seen_time) > self.memory_sec:
                self.last_heads = []
            return list(self.last_heads)

    def get_active_heads(self) -> list[tuple[int, int, int, int]]:
        with self._lock:
            if (time.time() - self.last_seen_time) <= self.memory_sec:
                return list(self.last_heads)
            return []


def overlaps_user_head(
    bbox: tuple[int, int, int, int] | None,
    heads: list[tuple[int, int, int, int]],
    is_coin: bool,
    flesh_ratio: float,
) -> bool:
    if bbox is None or not heads:
        return False

    bx1, by1, bx2, by2 = bbox
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    b_area = float(bw * bh)
    bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0

    for hx1, hy1, hx2, hy2 in heads:
        hw, hh = max(1, hx2 - hx1), max(1, hy2 - hy1)
        h_area = float(hw * hh)

        ix1, iy1 = max(bx1, hx1), max(by1, hy1)
        ix2, iy2 = min(bx2, hx2), min(by2, hy2)
        inter = float(max(0, ix2 - ix1) * max(0, iy2 - iy1))
        overlap_min = inter / float(min(b_area, h_area))
        overlap_head = inter / h_area

        if is_coin:
            if (hx1 <= bcx <= hx2 and hy1 <= bcy <= hy2) or overlap_min >= 0.20:
                return True
        else:
            if overlap_head >= 0.35 and flesh_ratio >= 0.25:
                return True

    return False


def normalize_currency_label(raw_label: str, is_coin_model: bool = False) -> str:
    """Normalizes class strings from Roboflow to `<N>_Rupees` or `<N>_Rupee_Coin`."""
    cleaned = str(raw_label).strip().lower()
    if not cleaned or any(
        neg in cleaned for neg in ("none", "background", "blank", "empty", "null")
    ):
        return "Background"

    is_coin = is_coin_model or ("coin" in cleaned)

    for denom in ("2000", "500", "200", "100", "50", "20", "10", "5", "2", "1"):
        if re.search(rf"(?<!\d){denom}(?!\d)", cleaned):
            if is_coin and denom in ("1", "2", "5", "10", "20"):
                return f"{denom}_Rupee_Coin"
            if denom in ("1", "2"):
                return f"{denom}_Rupee_Coin"
            return f"{denom}_Rupees"

    word_map = [
        ("two thousand", "2000"),
        ("five hundred", "500"),
        ("two hundred", "200"),
        ("one hundred", "100"),
        ("hundred", "100"),
        ("fifty", "50"),
        ("twenty", "20"),
        ("ten", "10"),
        ("five", "5"),
        ("two", "2"),
        ("one", "1"),
    ]
    for word, denom in word_map:
        if word in cleaned:
            if is_coin and denom in ("1", "2", "5", "10", "20"):
                return f"{denom}_Rupee_Coin"
            if denom in ("1", "2"):
                return f"{denom}_Rupee_Coin"
            return f"{denom}_Rupees"

    return "Background"


def verify_note_roi(
    frame_bgr: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    label: str,
    heads: list[tuple[int, int, int, int]],
) -> tuple[bool, str]:
    """
    High-Accuracy Note Verifier:
      - Cleanly allows genuine notes (including Rs 100 notes held in fingers on ESP32-CAM).
      - Blocks user head overlap, pure blank white paper, and bare skin.
      - Specifically prevents random `50_Rupees` triggers on warm wood/brown furniture.
    """
    h, w = frame_bgr.shape[:2]
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        roi = frame_bgr[y1:y2, x1:x2]
    else:
        mx, my = int(w * 0.12), int(h * 0.12)
        roi = frame_bgr[my : h - my, mx : w - mx]

    rh, rw = roi.shape[:2]
    if rh < 24 or rw < 28:
        return False, "Note too small"

    ix1, iy1 = int(rw * 0.10), int(rh * 0.10)
    ix2, iy2 = int(rw * 0.90), int(rh * 0.90)
    inner = roi[iy1:iy2, ix1:ix2]
    if inner.size == 0:
        inner = roi

    flesh_ratio = compute_flesh_skin_ratio(inner)
    if overlaps_user_head(bbox, heads, is_coin=False, flesh_ratio=flesh_ratio):
        return False, "User Face Ignored"

    # For any note, if > 50% of the inner box is bare flesh skin, it's a bare face/hand
    if flesh_ratio >= 0.50:
        return False, "Bare Face/Skin Ignored"

    # SPECIFIC GUARD ON `50_Rupees`:
    # A real Mahatma Gandhi New Series Rs 50 note is Fluorescent Blue/Cyan.
    if label == "50_Rupees":
        if flesh_ratio >= 0.20:
            return False, "Flesh skin ignored (Not Rs50)"
        warm_wood = compute_warm_wood_ratio(inner)
        if warm_wood >= 0.42:
            return False, f"Warm wood/furniture ignored (Not Rs50 cyan, warm={warm_wood*100:.0f}%)"

    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)

    sat_mean = float(np.mean(hsv[:, :, 1]))
    val_mean = float(np.mean(hsv[:, :, 2]))
    gray_std = float(np.std(gray))

    edges = cv2.Canny(gray, 40, 120)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)

    # Reject pure blank white paper
    if sat_mean < 15.0 and val_mean > 160.0 and edge_density < 0.018:
        return False, "Blank White Paper Rejected"

    if gray_std < 8.0 and edge_density < 0.008:
        return False, "Plain Wall Rejected"

    return True, "OK"


def verify_coin_roi(
    frame_bgr: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    label: str,
    confidence: float,
    heads: list[tuple[int, int, int, int]],
) -> tuple[bool, str]:
    if bbox is None:
        return False, "No coin box"

    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

    if overlaps_user_head(bbox, heads, is_coin=True, flesh_ratio=1.0):
        return False, "Face Ignored (Coin on Head)"

    if bw < 16 or bh < 16:
        return False, "Coin too small"
    area_ratio = float(bw * bh) / float(w * h)
    if area_ratio > 0.095 or bw > int(w * 0.34) or bh > int(h * 0.38):
        return False, "Box too large for coin"

    aspect = float(bw) / float(max(bh, 1))
    if not (0.45 <= aspect <= 2.20):
        return False, f"Not coin shaped (aspect={aspect:.2f})"

    if label == "1_Rupee_Coin":
        if confidence < 0.75:
            return False, f"1 Rs coin conf too low ({confidence*100:.0f}% < 75%)"
        if not (w * 0.20 <= cx <= w * 0.80 and h * 0.16 <= cy <= h * 0.84):
            return False, "1 Rs coin ignored (outside center zone)"
        if not (0.70 <= aspect <= 1.45):
            return False, f"1 Rs coin not round (aspect={aspect:.2f})"

        roi = frame_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if float(np.std(gray)) < 15.0:
            return False, "1 Rs coin flat texture (not metallic)"
        if compute_flesh_skin_ratio(roi) >= 0.22:
            return False, "1 Rs coin on skin ignored"
    elif label == "10_Rupee_Coin":
        if confidence < 0.50:
            return False, f"10 Rs coin conf low ({confidence*100:.0f}% < 50%)"
        roi = frame_bgr[y1:y2, x1:x2]
        if compute_flesh_skin_ratio(roi) >= 0.25:
            return False, "10 Rs coin on skin ignored"
    else:
        if confidence < 0.30:
            return False, f"Coin conf low ({confidence*100:.0f}% < 30%)"

    return True, "OK"


def open_camera_stream(stream_url: str) -> cv2.VideoCapture:
    """Opens laptop webcam (DirectShow on Windows) or ESP32-CAM MJPEG URL."""
    is_webcam = str(stream_url).isdigit()
    source = int(stream_url) if is_webcam else stream_url

    if is_webcam and os.name == "nt":
        print(f"[CAMERA] Opening Windows laptop webcam (index {source}) via DirectShow...", flush=True)
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        print("[CAMERA] DirectShow fallback to default backend...", flush=True)

    print(f"[CAMERA] Connecting to video source: {source}...", flush=True)
    return cv2.VideoCapture(source)


class VoiceAnnouncer:
    """Non-blocking Text-to-Speech announcer with cooldown deduplication."""

    def __init__(self, cooldown_sec: float = 4.0):
        self.cooldown_sec = cooldown_sec
        self.last_spoken_label = None
        self.last_spoken_time = 0.0
        self._lock = threading.Lock()

    def announce(self, label: str, confidence: float):
        if label == "Background":
            return
        now = time.time()
        if (
            label == self.last_spoken_label
            and (now - self.last_spoken_time) < self.cooldown_sec
        ):
            return

        self.last_spoken_label = label
        self.last_spoken_time = now
        spoken_text = SPOKEN_LABELS.get(label, f"{label.replace('_', ' ')} detected")

        timestamp = time.strftime("%H:%M:%S")
        print(
            f"[{timestamp}] >>> [DETECTED] {spoken_text} "
            f"(Confidence: {confidence * 100:.1f}%) <<<",
            flush=True,
        )

        if HAS_TTS:
            threading.Thread(
                target=self._speak_worker, args=(spoken_text,), daemon=True
            ).start()

    def _speak_worker(self, text: str):
        with self._lock:
            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", 165)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception as exc:
                print(f"[TTS Warning] Audio callout failed: {exc}", file=sys.stderr, flush=True)


class AsyncCloudCurrencyDetector:
    """
    Non-blocking background worker:
      - Multi-scale banknote inference (Full Frame + Central 75% Crop).
      - Upscaled 640x640 center crop for coins.
      - Rs 100 notes trigger instantly on 1 frame down to 42% confidence.
    """

    def __init__(
        self,
        provider: str,
        api_key: str,
        head_tracker: LiveHeadTracker,
        roboflow_notes_model: str = "detect-indian-currency/1",
        roboflow_coins_model: str = "indian_coin_detection-8ns8a/1",
        confidence_threshold: float = 0.42,
        enable_coins: bool = True,
        interval_sec: float = 0.45,
    ):
        self.provider = provider
        self.api_key = api_key
        self.head_tracker = head_tracker
        self.roboflow_notes_model = roboflow_notes_model
        self.roboflow_coins_model = roboflow_coins_model
        self.confidence_threshold = confidence_threshold
        self.enable_coins = enable_coins
        self.interval_sec = interval_sec

        self._latest_frame = None
        self._frame_lock = threading.Lock()
        self._history = deque(maxlen=3)
        self.current_label = "Background"
        self.current_conf = 0.0
        self.current_box = None
        self.api_status = "Connecting to API..."
        self._request_count = 0
        self._running = True
        self._pool = ThreadPoolExecutor(max_workers=3)

        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def submit_frame(self, frame_bgr: np.ndarray):
        with self._frame_lock:
            self._latest_frame = frame_bgr.copy()

    def stop(self):
        self._running = False
        self._pool.shutdown(wait=False)

    def _loop(self):
        while self._running:
            frame = None
            with self._frame_lock:
                if self._latest_frame is not None:
                    frame = self._latest_frame
                    self._latest_frame = None

            if frame is None:
                time.sleep(0.04)
                continue

            try:
                if self.provider == "roboflow":
                    self._query_roboflow(frame)
                else:
                    self._query_gemini(frame)
            except urllib.error.HTTPError as http_err:
                err_body = http_err.read().decode("utf-8", errors="ignore")
                self.api_status = f"API HTTP {http_err.code} Error"
                print(
                    f"[API ERROR] HTTP {http_err.code} from {self.provider}: {err_body}",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as exc:
                self.api_status = f"API Error: {type(exc).__name__}"
                print(
                    f"[API Warning] {self.provider} request error: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

            time.sleep(self.interval_sec)

    def _call_roboflow_endpoint(
        self, model_id: str, b64_img: bytes, min_conf_pct: int = 25
    ) -> list[dict]:
        url = (
            f"https://detect.roboflow.com/{model_id}"
            f"?api_key={urllib.parse.quote(self.api_key)}&confidence={min_conf_pct}"
        )
        req = urllib.request.Request(
            url,
            data=b64_img,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload.get("predictions", [])

    @staticmethod
    def _extract_bbox(
        pred: dict,
        offset_x: int = 0,
        offset_y: int = 0,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> tuple[int, int, int, int] | None:
        cx = float(pred.get("x", 0)) * scale_x + offset_x
        cy = float(pred.get("y", 0)) * scale_y + offset_y
        bw = float(pred.get("width", 0)) * scale_x
        bh = float(pred.get("height", 0)) * scale_y
        if bw > 0 and bh > 0:
            return (
                int(cx - bw / 2),
                int(cy - bh / 2),
                int(cx + bw / 2),
                int(cy + bh / 2),
            )
        return None

    def _query_roboflow(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        heads = self.head_tracker.update(frame_bgr)

        # 1. Full Frame for Notes
        ok_full, buf_full = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok_full:
            return
        b64_full = base64.b64encode(buf_full.tobytes())

        # 2. Central 75% Crop for Notes: gives high pixel resolution on ESP32-CAM video
        nx1, ny1 = int(w * 0.12), int(h * 0.10)
        nx2, ny2 = int(w * 0.88), int(h * 0.90)
        note_zoom = frame_bgr[ny1:ny2, nx1:nx2]
        ok_nz, buf_nz = cv2.imencode(".jpg", note_zoom, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        b64_note_zoom = base64.b64encode(buf_nz.tobytes()) if ok_nz else b64_full

        # 3. Center 60% Crop upscaled to 640x640 for Coins
        cx1, cy1 = int(w * 0.20), int(h * 0.16)
        cx2, cy2 = int(w * 0.80), int(h * 0.84)
        coin_crop_raw = frame_bgr[cy1:cy2, cx1:cx2]
        crop_h, crop_w = coin_crop_raw.shape[:2]
        target_size = 640
        coin_crop_upscaled = cv2.resize(
            coin_crop_raw, (target_size, target_size), interpolation=cv2.INTER_CUBIC
        )
        scale_x = float(crop_w) / float(target_size)
        scale_y = float(crop_h) / float(target_size)

        ok_crop, buf_crop = cv2.imencode(
            ".jpg", coin_crop_upscaled, [int(cv2.IMWRITE_JPEG_QUALITY), 86]
        )
        b64_crop = base64.b64encode(buf_crop.tobytes()) if ok_crop else b64_full

        fut_notes_full = self._pool.submit(
            self._call_roboflow_endpoint, self.roboflow_notes_model, b64_full, 30
        )
        fut_notes_zoom = self._pool.submit(
            self._call_roboflow_endpoint, self.roboflow_notes_model, b64_note_zoom, 30
        )
        fut_coins = (
            self._pool.submit(
                self._call_roboflow_endpoint, self.roboflow_coins_model, b64_crop, 25
            )
            if self.enable_coins
            else None
        )

        try:
            note_preds_full = fut_notes_full.result(timeout=6)
        except Exception:
            note_preds_full = []

        try:
            note_preds_zoom = fut_notes_zoom.result(timeout=6)
        except Exception:
            note_preds_zoom = []

        coin_preds = []
        if fut_coins is not None:
            try:
                coin_preds.extend(fut_coins.result(timeout=6))
            except Exception:
                coin_preds = []

        self._request_count += 1
        if self._request_count == 1:
            print(
                f"[API CONNECTED] Multi-Scale Notes Model ({self.roboflow_notes_model}) + "
                f"Coins Model ({self.roboflow_coins_model}) ACTIVE!",
                flush=True,
            )

        last_reject_reason = ""

        # --- EVALUATE MULTI-SCALE BANKNOTE PREDICTIONS ---
        all_note_candidates = []
        for p in note_preds_full:
            conf = float(p.get("confidence", 0.0))
            label = normalize_currency_label(p.get("class", ""), is_coin_model=False)
            if label != "Background":
                bbox = self._extract_bbox(p, 0, 0, 1.0, 1.0)
                all_note_candidates.append((conf, label, bbox))

        for p in note_preds_zoom:
            conf = float(p.get("confidence", 0.0))
            label = normalize_currency_label(p.get("class", ""), is_coin_model=False)
            if label != "Background":
                bbox = self._extract_bbox(p, nx1, ny1, 1.0, 1.0)
                all_note_candidates.append((conf, label, bbox))

        all_note_candidates.sort(key=lambda item: item[0], reverse=True)

        valid_notes = []
        for conf, label, bbox in all_note_candidates:
            # Equalized confidence floor: all notes (including 100_Rupees) need only 0.42!
            # Only 50_Rupees keeps a 0.58 guard to block warm furniture
            min_note_conf = 0.58 if label == "50_Rupees" else self.confidence_threshold

            if conf < min_note_conf:
                last_reject_reason = f"{label} low conf ({conf*100:.0f}%)"
                continue

            is_valid, reason = verify_note_roi(frame_bgr, bbox, label, heads)
            if is_valid:
                valid_notes.append((conf, label, bbox))
                break
            else:
                last_reject_reason = reason

        # --- EVALUATE COIN PREDICTIONS ---
        valid_coins = []
        raw_coin_items = []
        for p in coin_preds:
            conf = float(p.get("confidence", 0.0))
            label = normalize_currency_label(p.get("class", ""), is_coin_model=True)
            if label != "Background":
                raw_coin_items.append((conf, label, p))

        raw_coin_items.sort(key=lambda item: item[0], reverse=True)
        for conf, label, pred in raw_coin_items:
            bbox = self._extract_bbox(pred, cx1, cy1, scale_x, scale_y)
            is_valid, reason = verify_coin_roi(frame_bgr, bbox, label, conf, heads)
            if is_valid:
                valid_coins.append((conf, label, bbox))
                break
            else:
                last_reject_reason = reason

        # --- DECISION: NOTES VS COINS ---
        if valid_notes:
            best_conf, best_label, best_bbox = valid_notes[0]
            self._update_verified_detection(best_label, best_conf, best_bbox)
            return

        if valid_coins:
            best_conf, best_label, best_bbox = valid_coins[0]
            self._update_verified_detection(best_label, best_conf, best_bbox)
            return

        self._history.append("Background")
        self.current_label = "Background"
        self.current_conf = 0.0
        self.current_box = None
        if last_reject_reason:
            self.api_status = f"Check #{self._request_count}: {last_reject_reason}"
        else:
            self.api_status = f"Scanning #{self._request_count}: Clear"

    def _update_verified_detection(
        self,
        label: str,
        conf: float,
        bbox: tuple[int, int, int, int] | None,
    ):
        """
        - ALL notes (10, 20, 50, 100, 200, 500, 2000) and coins (2, 5, 10, 20)
          now respond INSTANTLY on 1 single valid frame!
        - Only `1_Rupee_Coin` requires 3 consecutive matching frames to permanently kill random 1 Rs triggers.
        """
        self._history.append(label)

        needed_frames = 3 if label == "1_Rupee_Coin" else 1

        if needed_frames == 1:
            self.current_label = label
            self.current_conf = conf
            self.current_box = bbox
            self.api_status = f"Detected #{self._request_count}: {label} ({conf*100:.0f}%)"
        else:
            recent = list(self._history)[-needed_frames:]
            if len(recent) == needed_frames and all(l == label for l in recent):
                self.current_label = label
                self.current_conf = conf
                self.current_box = bbox
                self.api_status = f"Verified #{self._request_count}: {label} ({conf*100:.0f}%)"
            else:
                self.current_label = "Background"
                self.current_conf = 0.0
                self.current_box = bbox
                self.api_status = f"Confirming {label} ({conf*100:.0f}%)... hold steady"

    def _query_gemini(self, frame_bgr: np.ndarray):
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return
        b64_str = base64.b64encode(buf.tobytes()).decode("utf-8")

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={urllib.parse.quote(self.api_key)}"
        )
        prompt = (
            "Identify if a real Indian Rupee currency note (10, 20, 50, 100, 200, 500, 2000) "
            "or Indian Rupee coin (1, 2, 5, 10, 20) is clearly held in the foreground. "
            "Ignore human faces, hands, blank paper, or walls and return 'Background'. "
            "Respond ONLY with valid JSON: "
            '{"label": "5_Rupee_Coin" or "100_Rupees" or "Background", "confidence": 0.95}'
        )
        body = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64_str}},
                    ]
                }
            ],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        self._request_count += 1
        text_resp = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "{}")
        )
        parsed = json.loads(text_resp)
        raw_label = parsed.get("label", "Background")
        is_coin = "coin" in str(raw_label).lower()
        self.current_label = normalize_currency_label(raw_label, is_coin_model=is_coin)
        self.current_conf = float(parsed.get("confidence", 0.0))
        self.current_box = None
        self.api_status = f"Gemini #{self._request_count}: {self.current_label}"


def draw_hud(
    frame: np.ndarray,
    label: str,
    confidence: float,
    fps: float,
    threshold: float,
    bbox: tuple[int, int, int, int] | None = None,
    heads: list[tuple[int, int, int, int]] | None = None,
    api_status: str = "",
) -> np.ndarray:
    """Draws Center Coin/Note Box, denomination banner, and FPS."""
    h, w = frame.shape[:2]
    annotated = frame.copy()

    box_color = (
        NOTE_COLORS_BGR.get(label, (0, 255, 0))
        if (label != "Background")
        else (100, 100, 100)
    )

    if heads:
        for hx1, hy1, hx2, hy2 in heads:
            cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), (200, 180, 0), 1)
            cv2.putText(
                annotated,
                "Head Zone Ignored",
                (hx1 + 4, max(72, hy1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 180, 0),
                1,
                cv2.LINE_AA,
            )

    cx1, cy1 = int(w * 0.20), int(h * 0.16)
    cx2, cy2 = int(w * 0.80), int(h * 0.84)
    cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), (130, 130, 130), 1)

    if bbox is not None and label != "Background":
        x1, y1, x2, y2 = bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 3)

    # Top status banner
    cv2.rectangle(annotated, (0, 0), (w, 58), (20, 20, 20), -1)
    if label != "Background":
        display_name = label.replace("_", " ")
        status_text = f"DETECTED: Rs. {display_name} ({confidence * 100:.1f}%)"
        text_color = (80, 255, 120)
    else:
        status_text = "Hold Note or Coin inside center box..."
        text_color = (220, 220, 220)

    cv2.putText(
        annotated,
        status_text,
        (16, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        text_color,
        2,
        cv2.LINE_AA,
    )

    # Bottom status bar
    cv2.rectangle(annotated, (0, h - 34), (w, h), (20, 20, 20), -1)
    footer = (
        f"{fps:.1f} FPS | {api_status} | Press 'q' to quit"
        if api_status
        else f"Camera Feed | {fps:.1f} FPS | Press 'q' to quit"
    )
    cv2.putText(
        annotated,
        footer,
        (12, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return annotated


def run_api_mode(
    stream_url: str,
    provider: str,
    api_key: str,
    roboflow_notes_model: str,
    roboflow_coins_model: str,
    confidence_threshold: float,
    enable_coins: bool,
    cooldown_sec: float,
):
    if not api_key:
        env_var = "ROBOFLOW_API_KEY" if provider == "roboflow" else "GEMINI_API_KEY"
        api_key = os.environ.get(env_var, "")
    if not api_key:
        print(
            f"[ERROR] Missing API key for '{provider}'. Pass `--api-key YOUR_KEY`.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)

    cap = open_camera_stream(stream_url)
    if not cap.isOpened():
        print(
            f"[ERROR] Could not open camera '{stream_url}'. Check that the ESP32-CAM is powered, "
            "or test `http://10.202.1.141:81/stream` in your web browser.",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(1)

    print(
        f"[READY] Camera opened! Launching live window & connecting to {provider.upper()} API...",
        flush=True,
    )

    announcer = VoiceAnnouncer(cooldown_sec=cooldown_sec)
    head_tracker = LiveHeadTracker(memory_sec=3.0)
    detector = AsyncCloudCurrencyDetector(
        provider=provider,
        api_key=api_key,
        head_tracker=head_tracker,
        roboflow_notes_model=roboflow_notes_model,
        roboflow_coins_model=roboflow_coins_model,
        confidence_threshold=confidence_threshold,
        enable_coins=enable_coins,
    )

    window_name = f"ESP32-CAM Note & Coin Detector [{provider.upper()} API] (VS Code)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass

    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-4)
        prev_time = now

        detector.submit_frame(frame)
        label = detector.current_label
        confidence = detector.current_conf
        bbox = detector.current_box
        active_heads = head_tracker.get_active_heads()

        if label != "Background":
            announcer.announce(label, confidence)

        annotated = draw_hud(
            frame,
            label,
            confidence,
            fps,
            confidence_threshold,
            bbox,
            active_heads,
            detector.api_status,
        )
        cv2.imshow(window_name, annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    detector.stop()
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="ESP32-CAM Indian Currency Note & Coin Detector for VS Code"
    )
    parser.add_argument(
        "--mode",
        choices=["api"],
        default="api",
        help="Cloud API mode (Multi-Scale Notes + 640x640 Coins + Head Lock)",
    )
    parser.add_argument(
        "--api-provider",
        choices=["roboflow", "gemini"],
        default="roboflow",
        help="Cloud API provider ('roboflow' or 'gemini')",
    )
    parser.add_argument(
        "--api-key",
        default="J8QZgGSLf9Akt8AD8hdR",
        help="API key for Roboflow or Google Gemini",
    )
    parser.add_argument(
        "--roboflow-model",
        default="detect-indian-currency/1",
        help="Primary Roboflow Notes model ID (`detect-indian-currency/1`)",
    )
    parser.add_argument(
        "--roboflow-coins-model",
        default="indian_coin_detection-8ns8a/1",
        help="Primary Roboflow Coins model ID (`indian_coin_detection-8ns8a/1`)",
    )
    parser.add_argument(
        "--no-coins",
        action="store_true",
        help="Disable coin detection and detect paper currency notes only",
    )
    parser.add_argument(
        "--stream",
        default="http://10.62.252.95:81/stream",
        help="ESP32-CAM MJPEG stream URL (default: http://10.62.252.95:81/stream)",
    ) 
    parser.add_argument(
        "--conf",
        type=float,
        default=0.42,
        help="Minimum confidence threshold for notes (default: 0.42)",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=4.0,
        help="Seconds between repeated voice callouts of the same note/coin",
    )
    args = parser.parse_args()

    run_api_mode(
        stream_url=args.stream,
        provider=args.api_provider,
        api_key=args.api_key,
        roboflow_notes_model=args.roboflow_model,
        roboflow_coins_model=args.roboflow_coins_model,
        confidence_threshold=args.conf,
        enable_coins=not args.no_coins,
        cooldown_sec=args.cooldown,
    )


if __name__ == "__main__":
    main()