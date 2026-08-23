import argparse
import cv2
import joblib
import numpy as np
from app.palm_features import extract_features_from_bgr

parser = argparse.ArgumentParser()
parser.add_argument("image")
args = parser.parse_args()

bundle = joblib.load("models/palm_knn.joblib")
model = bundle["model"]
threshold = float(bundle.get("threshold", 0.70))

image = cv2.imread(args.image)
if image is None:
    raise SystemExit("Could not read image.")

features = extract_features_from_bgr(image)
if features is None:
    raise SystemExit("No hand/palm detected.")

probabilities = model.predict_proba([features])[0]
idx = int(np.argmax(probabilities))
user_id = int(model.classes_[idx])
confidence = float(probabilities[idx])

print(f"User ID: {user_id}")
print(f"Confidence: {confidence * 100:.2f}%")
print(f"Verified: {confidence >= threshold}")
