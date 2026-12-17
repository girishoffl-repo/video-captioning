import cv2
import mediapipe as mp
from deepface import DeepFace
import time

# Eye Aspect Ratio calculation (helper)
def eye_aspect_ratio(landmarks, eye_indices):
    left = landmarks[eye_indices[0]]
    right = landmarks[eye_indices[3]]
    top = ((landmarks[eye_indices[1]][1] + landmarks[eye_indices[2]][1]) / 2)
    bottom = ((landmarks[eye_indices[5]][1] + landmarks[eye_indices[4]][1]) / 2)
    ear = abs(top - bottom) / abs(left[0] - right[0])
    return ear

# Initialize
cap = cv2.VideoCapture(0)
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(static_image_mode=False, max_num_faces=1)

focused_count = 0
not_focused_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status = "Unknown"

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        h, w, _ = frame.shape
        landmarks = [(int(p.x * w), int(p.y * h)) for p in face_landmarks.landmark]

        # Eye detection (EAR)
        left_eye = [33, 160, 158, 133, 153, 144]    # Sample left eye indices
        right_eye = [362, 385, 387, 263, 373, 380]  # Sample right eye indices

        left_ear = eye_aspect_ratio(landmarks, left_eye)
        right_ear = eye_aspect_ratio(landmarks, right_eye)

        avg_ear = (left_ear + right_ear) / 2.0

        # Emotion detection
        try:
            analysis = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
            dominant_emotion = analysis[0]['dominant_emotion']
        except:
            dominant_emotion = "neutral"

        # Decision Logic
        if avg_ear < 0.15:
            status = "Not Focused (Eyes Closed)"
        elif dominant_emotion in ["happy", "neutral", "surprise"]:
            status = "Focused"
        else:
            status = "Not Focused"

    else:
        status = "Face Not Detected"

    # Display
    cv2.putText(frame, f"Status: {status}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if "Focused" in status else (0, 0, 255), 2)
    cv2.imshow("Focus Detection", frame)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
