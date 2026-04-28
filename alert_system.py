import firebase_admin
from firebase_admin import credentials, messaging, db
import datetime
import cloudinary
import cloudinary.uploader

# -------------------------
# CLOUDINARY CONFIG
# -------------------------
cloudinary.config(
    cloud_name="dnoncnuo2",
    api_key="718253623356813",
    api_secret="MVmBZuX-iNU0VBl-5UYwIoLlNkE"
)

# -------------------------
# FIREBASE INIT (ONLY ONCE)
# -------------------------
cred = credentials.Certificate("firebase_key.json")

firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://smartsecurity-76594-default-rtdb.firebaseio.com/'
})

# -------------------------
# SEND ALERT FUNCTION
# -------------------------
def send_alert(image_path,alert_type):

    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 📸 UPLOAD IMAGE TO CLOUDINARY
    upload_result = cloudinary.uploader.upload(image_path)
    image_url = upload_result["secure_url"]

    print("📸 Image URL:", image_url)

    # 🔥 SEND FCM DATA (CORRECT FORMAT)
    message = messaging.Message(
        data={
            "imageUrl": image_url,
            "time": current_time,
            "type": alert_type   # 🔥 dynamic now
        },
        topic="security_alert"
    )

    response = messaging.send(message)
    print("📡 FCM Sent:", response)

    # 🗂️ SAVE TO FIREBASE DATABASE (OPTIONAL BUT GOOD)
    ref = db.reference("alerts")

    ref.push({
    "time": current_time,
    "type": alert_type,
    "status": "detected",
    "image_url": image_url
})

    print("✅ Alert + Image + DB saved")