import face_recognition
import os
import pickle

dataset_path = "dataset"

authorized_encodings = []
authorized_names = []

theft_encodings = []
theft_names = []

def process_images(category):
    path = os.path.join(dataset_path, category)

    for person in os.listdir(path):
        person_path = os.path.join(path, person)

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)

            print(f"Processing: {img_path}")

            try:
                image = face_recognition.load_image_file(img_path)

                # Ensure RGB (very important)
                encodings = face_recognition.face_encodings(image)

                if len(encodings) > 0:
                    encoding = encodings[0]

                    if category == "authorized":
                        authorized_encodings.append(encoding)
                        authorized_names.append(person)
                    else:
                        theft_encodings.append(encoding)
                        theft_names.append(person)

                else:
                    print(f"No face found in {img_path}")

            except Exception as e:
                print(f"Error processing {img_path}: {e}")


# Process both folders
process_images("authorized")
process_images("theft")

# Save encodings
data = {
    "authorized_encodings": authorized_encodings,
    "authorized_names": authorized_names,
    "theft_encodings": theft_encodings,
    "theft_names": theft_names
}

os.makedirs("models", exist_ok=True)

with open("models/encodings.pkl", "wb") as f:
    pickle.dump(data, f)

print("\n✅ Encoding completed and saved to models/encodings.pkl")