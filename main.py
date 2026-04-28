import cv2
import face_recognition
import datetime
import pickle
from alert_system import send_alert
import numpy as np
import os
import time
from tensorflow.keras.models import load_model
import pyttsx3
from ultralytics import YOLO

# -------------------------
# VOICE SETUP
# -------------------------
engine = pyttsx3.init()

def speak(text):
    engine.say(text)
    engine.runAndWait()

# -------------------------
# LOAD MASK MODEL
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "mask_detector.model")
weapon_model = YOLO("yolov8n.pt")


print("MODEL PATH:", model_path)
print("FILE EXISTS:", os.path.exists(model_path))

mask_model = load_model(model_path)

def is_masked(face_img):
    face = cv2.resize(face_img, (224, 224))
    face = face.astype("float") / 255.0
    face = np.expand_dims(face, axis=0)

    (mask, withoutMask) = mask_model.predict(face)[0]
    print("Mask:", mask, "NoMask:", withoutMask) 
    if mask > 0.6:
        return True
    else:
        return False

# -------------------------
# LOAD FACE DATA
# -------------------------
with open("models/encodings.pkl", "rb") as f:
    data = pickle.load(f)

authorized_encodings = data["authorized_encodings"]
authorized_names = data["authorized_names"]

theft_encodings = data["theft_encodings"]
theft_names = data["theft_names"]

print("✅ Encodings loaded!")

# -------------------------
# ALERT SETTINGS
# -------------------------
last_weapon_alert_time = None
last_theft_alert_time = None
last_unknown_alert_time = None
ALERT_COOLDOWN = 30  # seconds

# -------------------------
# MASK SETTINGS
# -------------------------
mask_spoken = False
mask_start_time = None
MASK_TIMEOUT = 5  # seconds

# -------------------------
# CREATE ALERT FOLDER
# -------------------------
if not os.path.exists("alerts"):
    os.makedirs("alerts")

# -------------------------
# CAMERA SETUP
# -------------------------
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("❌ Camera error")
    exit()

print("🎥 Camera started")


# -------------------------
# MAIN LOOP
# -------------------------
while True:

    ret, frame = camera.read()

    if not ret:
        continue

    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    locations = face_recognition.face_locations(rgb_small)
    encodings = face_recognition.face_encodings(rgb_small, locations)

    for face_encoding, face_location in zip(encodings, locations):

        name = "Unknown"
        alert_triggered = False
        alert_type = None

        # -------------------------
        # MASK DETECTION
        # -------------------------
        top, right, bottom, left = face_location
        face_image = rgb_small[top:bottom, left:right]

        masked = False
        if face_image.size != 0:
            try:
                masked = is_masked(face_image)
            except:
                masked = False

        if masked:
            print("😷 Mask detected")

            # start timer
            if mask_start_time is None:
                mask_start_time = time.time()

            # speak once
            if not mask_spoken:
                speak("Please remove your mask")
                mask_spoken = True

            # timeout → send UNKNOWN alert
            if time.time() - mask_start_time > MASK_TIMEOUT:
                print("⚠ Mask not removed → sending UNKNOWN alert")

                current_time = datetime.datetime.now()

                if last_unknown_alert_time is None or (current_time - last_unknown_alert_time).seconds > ALERT_COOLDOWN:
                    last_unknown_alert_time = current_time

                    image_path = f"alerts/masked_unknown_{current_time.strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(image_path, frame)

                    send_alert(image_path, "UNKNOWN")

            # display
            display_name = "😷 MASK"
            color = (255, 255, 0)

            top2, right2, bottom2, left2 = top*2, right*2, bottom*2, left*2
            cv2.rectangle(frame, (left2, top2), (right2, bottom2), color, 2)
            cv2.putText(frame, display_name, (left2, top2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            continue

        else:
            mask_spoken = False
            mask_start_time = None

        # -------------------------
        # FACE RECOGNITION
        # -------------------------
        if len(authorized_encodings) > 0:
            distances = face_recognition.face_distance(authorized_encodings, face_encoding)
            best_match_index = np.argmin(distances)

            if distances[best_match_index] < 0.5:
                name = authorized_names[best_match_index]

        # -------------------------
        # THEFT CHECK
        # -------------------------
        if name == "Unknown" and len(theft_encodings) > 0:
            theft_distances = face_recognition.face_distance(theft_encodings, face_encoding)
            best_match_index = np.argmin(theft_distances)

            if theft_distances[best_match_index] < 0.5:
                name = f"🚨 THEFT: {theft_names[best_match_index]}"
                alert_triggered = True
                alert_type = "THEFT"

        # -------------------------
        # UNKNOWN ALERT
        # -------------------------
        if name == "Unknown" and not alert_triggered:
            alert_triggered = True
            alert_type = "UNKNOWN"

        # -------------------------
        # ALERT TRIGGER
        # -------------------------
        if alert_triggered:
            current_time = datetime.datetime.now()

            if alert_type == "THEFT":
                if last_theft_alert_time is None or (current_time - last_theft_alert_time).seconds > ALERT_COOLDOWN:
                    last_theft_alert_time = current_time
                else:
                    continue

            elif alert_type == "UNKNOWN":
                if last_unknown_alert_time is None or (current_time - last_unknown_alert_time).seconds > ALERT_COOLDOWN:
                    last_unknown_alert_time = current_time
                else:
                    continue

            print(f"🚨 {alert_type} DETECTED!")

            image_path = f"alerts/{alert_type.lower()}_{current_time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(image_path, frame)

            send_alert(image_path, alert_type)

        # -------------------------
        # DISPLAY
        # -------------------------
        if name == "Unknown":
            display_name = "⚠ UNKNOWN"
            color = (0, 165, 255)
        else:
            display_name = name
            color = (0, 0, 255)

        top2, right2, bottom2, left2 = top*2, right*2, bottom*2, left*2

        cv2.rectangle(frame, (left2, top2), (right2, bottom2), color, 2)
        cv2.putText(frame, display_name, (left2, top2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Smart Home Security", frame)

    if cv2.waitKey(1) == 27:
        break

# -------------------------
# WEAPON DETECTION
# -------------------------
results = weapon_model(frame, verbose=False)

for r in results:
    for box in r.boxes:
        cls = int(box.cls[0])
        label = weapon_model.names[cls]

        if label == "knife":

            print("🔪 WEAPON DETECTED!")

            speak("Warning weapon detected")

    x1, y1, x2, y2 = map(int, box.xyxy[0])

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(frame, "WEAPON: KNIFE", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    current_time = datetime.datetime.now()

    if last_weapon_alert_time is None or (current_time - last_weapon_alert_time).seconds > 30:

        last_weapon_alert_time = current_time

        image_path = f"alerts/weapon_{current_time.strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(image_path, frame)

        send_alert(image_path, "WEAPON")

camera.release()
cv2.destroyAllWindows()