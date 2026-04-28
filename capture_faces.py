import cv2
import os

# Ask user type
category = input("Enter category (authorized/theft): ").strip().lower()
name = input("Enter person name: ").strip()

# Create path
path = f"dataset/{category}/{name}"
os.makedirs(path, exist_ok=True)

# Start camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

count = 0

print("\nInstructions:")
print("Press 's' to save image")
print("Press 'q' to change person")
print("Press 'ESC' to exit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera error")
        break

    # Show frame
    cv2.imshow("Capture Faces", frame)

    key = cv2.waitKey(1)

    if key == ord('s'):
        img_name = f"{path}/{count}.jpg"
        cv2.imwrite(img_name, frame)
        print(f"Saved: {img_name}")
        count += 1

    elif key == ord('q'):
        print("Change person")
        break

    elif key == 27:  # ESC key
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()