import os
import re
import time
import urllib.request
import cv2
import numpy as np
import pytesseract
import pyttsx3

# ==========================================
# SET YOUR ESP32-CAM IP ADDRESS ONLY HERE
# ==========================================
ESP32_IP = "10.62.252.95"
STREAM_PORT = 81
STREAM_PATH = "/stream"
STREAM_URL = f"http://{ESP32_IP}:{STREAM_PORT}{STREAM_PATH}"

# OCR & speech settings
ALLOW_NUMBERS = False
MIN_CONFIDENCE = 60


def configure_tesseract():
    candidate_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            r"Programs\Tesseract-OCR\tesseract.exe",
        ),
    ]
    for path in candidate_paths:
        if path and os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            return path
    return None


def speak(text: str):
    engine = pyttsx3.init()
    engine.setProperty("rate", 165)
    engine.say(text)
    engine.runAndWait()
    engine.stop()


def iter_mjpeg_frames(url: str):
    """Yields decoded BGR frames from an ESP32-CAM MJPEG HTTP stream."""
    while True:
        stream = None
        try:
            stream = urllib.request.urlopen(url, timeout=10)
            buffer = bytearray()

            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                buffer.extend(chunk)

                start = buffer.find(b"\xff\xd8")  # JPEG SOI
                end = buffer.find(b"\xff\xd9")    # JPEG EOI

                if start != -1 and end != -1 and end > start:
                    jpg = bytes(buffer[start : end + 2])
                    del buffer[: end + 2]

                    frame = cv2.imdecode(
                        np.frombuffer(jpg, dtype=np.uint8),
                        cv2.IMREAD_COLOR,
                    )
                    if frame is not None:
                        yield frame
        except Exception as exc:
            print(f"Stream interrupted ({exc}). Reconnecting in 2s...")
            time.sleep(2.0)
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


def get_center_roi(frame):
    h, w, _ = frame.shape
    box_w = int(w * 0.70)
    box_h = int(h * 0.45)
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def preprocess_roi(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    return gray


def extract_confident_text(processed_img) -> str:
    data = pytesseract.image_to_data(
        processed_img,
        config="--psm 6",
        output_type=pytesseract.Output.DICT,
    )

    confident_words = []
    n_boxes = len(data["text"])

    for i in range(n_boxes):
        raw_word = data["text"][i].strip()
        if not raw_word:
            continue

        try:
            conf = float(data["conf"][i])
        except (ValueError, TypeError):
            continue

        if conf < MIN_CONFIDENCE:
            continue

        pattern = r"[^A-Za-z0-9']+" if ALLOW_NUMBERS else r"[^A-Za-z']+"
        word = re.sub(pattern, "", raw_word).strip("'")

        if not word:
            continue

        if not ALLOW_NUMBERS and word.isdigit():
            continue

        if len(word) == 1 and word.lower() not in ("a", "i"):
            continue

        confident_words.append(word)

    sentence = " ".join(confident_words)
    sentence = re.sub(r"\s+", " ", sentence).strip()
    return sentence


def main():
    found_path = configure_tesseract()
    if not found_path:
        raise FileNotFoundError(
            "Tesseract-OCR is not installed yet. Download tesseract-ocr-w64-setup-*.exe "
            "from UB-Mannheim on GitHub and install it first."
        )
    print(f"Using Tesseract at: {found_path}")
    print(f"Connecting to ESP32-CAM stream: {STREAM_URL}")

    last_spoken = ""
    last_spoken_time = 0.0
    cooldown_seconds = 2.5

    print("Text Reader ready -> Put text in green box & press [SPACE] | [Q] to quit")

    for frame in iter_mjpeg_frames(STREAM_URL):
        roi, (x1, y1, x2, y2) = get_center_roi(frame)

        display_frame = frame.copy()
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            display_frame,
            "Text Reader | SPACE: Read | Q: Quit",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Text Reader", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        if key == ord(" "):
            processed = preprocess_roi(roi)
            text = extract_confident_text(processed)

            now = time.time()
            if len(text) >= 2 and (
                text != last_spoken or now - last_spoken_time > cooldown_seconds
            ):
                print(f"Detected: {text}")
                last_spoken = text
                last_spoken_time = now
                speak(text)
            else:
                print("No confident text detected.")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()