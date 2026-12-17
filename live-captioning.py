import cv2
import sys
import threading, queue, time

import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from deepface import DeepFace  # improved emotion recognition

"""webcam_multi_annotator.py — live caption ✚ DeepFace emotion ✚ multi‑signal focus

Dependencies
~~~~~~~~~~~~
    pip install opencv-python pillow transformers torch deepface

 * Two background threads so the UI never freezes.
 * Caption via BLIP‑base (replace with a lighter model if needed).
 * Emotions via **DeepFace** (ArcFace backend by default).
 * Focus = (face centred **and** head upright **and** engaged emotion).
"""

# ---------------- Configuration ---------------- #
WEBCAM_ID          = 0    # default webcam
CAPTION_INTERVAL   = 45   # frames per caption (~1.5 s @30 fps)
EMOTION_INTERVAL   = 30   # frames per emotion check
IMG_SIZE           = 320  # square fed to BLIP
FOCUS_TOLERANCE    = 0.15 # centre tolerance (15 % of width)
DISTRACTED_EMOTIONS = {"neutral", "fear", "disgust"}

# -------------- Model init --------------------- #
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Running on: {DEVICE}")

processor  = BlipProcessor.from_pretrained("../models/blip-base")
blip_model = BlipForConditionalGeneration.from_pretrained("../models/blip-base").to(DEVICE)
blip_model.eval()

# -------------- Caption worker ----------------- #

def _caption_worker(q_in: "queue.Queue[cv2.typing.MatLike]", latest: dict, stop_evt: threading.Event):
    while not stop_evt.is_set():
        try:
            frame = q_in.get(timeout=0.1)
        except queue.Empty:
            continue

        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        pil   = Image.fromarray(small)

        inputs = processor(images=pil, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = blip_model.generate(**inputs, max_length=50)
        latest["caption"] = processor.decode(out[0], skip_special_tokens=True)
        q_in.task_done()

# -------------- Emotion & focus worker ---------- #

def _emotion_worker(q_in: "queue.Queue[cv2.typing.MatLike]", latest: dict, stop_evt: threading.Event):
    while not stop_evt.is_set():
        try:
            frame = q_in.get(timeout=0.1)
        except queue.Empty:
            continue

        try:
            analysis = DeepFace.analyze(frame, actions=["emotion"], enforce_detection=False)
            dominant = analysis[0]["dominant_emotion"]
            latest["emotion"] = dominant
        except Exception:
            dominant = None
            latest["emotion"] = "—"

        # basic focus checks (face presence via DeepFace returns `region`)
        region = analysis[0].get("region") if dominant else None
        if dominant and region:
            x, y, w, h = region.values()
            cx, cy = x + w/2, y + h/2
            fh, fw = frame.shape[:2]

            centered   = abs(cx - fw/2)/fw < FOCUS_TOLERANCE
            upper_half = cy < fh * 0.6
            attentive  = dominant not in DISTRACTED_EMOTIONS
            latest["focus"] = "Yes" if centered and upper_half and attentive else "No"
        else:
            latest["focus"] = "—"
        q_in.task_done()

# -------------- Main loop ----------------------- #

def main():
    cap = cv2.VideoCapture(WEBCAM_ID)
    if not cap.isOpened():
        sys.exit("[ERROR] Cannot open webcam")
    print("[INFO] Press 'q' to quit…")

    latest = {"caption": "…", "emotion": "…", "focus": "…"}
    stop_evt = threading.Event()

    q_cap:  "queue.Queue[cv2.typing.MatLike]" = queue.Queue(maxsize=2)
    q_emo:  "queue.Queue[cv2.typing.MatLike]" = queue.Queue(maxsize=2)

    thr_cap = threading.Thread(target=_caption_worker,  args=(q_cap, latest, stop_evt), daemon=True)
    thr_emo = threading.Thread(target=_emotion_worker, args=(q_emo, latest, stop_evt), daemon=True)
    thr_cap.start(); thr_emo.start()

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Webcam feed lost — exiting.")
                break

            if frame_idx % CAPTION_INTERVAL == 0 and q_cap.empty():
                q_cap.put(frame.copy(), block=False)
            if frame_idx % EMOTION_INTERVAL == 0 and q_emo.empty():
                q_emo.put(frame.copy(), block=False)

            overlay1 = f"Caption: {latest['caption']}"
            overlay2 = f"Emotion: {latest['emotion']}  |  Focus: {latest['focus']}"
            y0 = frame.shape[0] - 45
            cv2.putText(frame, overlay1, (10, y0),       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)
            cv2.putText(frame, overlay2, (10, y0+20),    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,0), 2)

            cv2.imshow("Live Annotator (q = quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            frame_idx += 1
    finally:
        stop_evt.set()
        thr_cap.join(timeout=1.5)
        thr_emo.join(timeout=1.5)
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
