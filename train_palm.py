from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from app.palm_features import extract_features_from_bgr

DATASET_DIR = Path("datasets/palms")
MODEL_PATH = Path("models/palm_knn.joblib")

X, y = [], []

if not DATASET_DIR.exists():
    raise SystemExit("Dataset folder missing. Run collect_palm.py first.")

for user_dir in sorted(DATASET_DIR.iterdir()):
    if not user_dir.is_dir():
        continue

    try:
       user_id = int(user_dir.name)

    # Folder 1 and 2 = my palm
       if user_id in [1, 2]:
         user_id = 1

    # Folder 9 = mother's palm
       elif user_id == 9:
         user_id = 9

    # Folders 3 to 8 = other/unknown people
       elif user_id in [3, 4, 5, 6, 7, 8]:
         user_id = 0

       else:
        continue

    except ValueError:
        print(f"Skipping non-numeric folder: {user_dir}")
        continue
        print(f"Skipping non-numeric folder: {user_dir}")
        continue

    images = (
        list(user_dir.glob("*.jpg")) +
        list(user_dir.glob("*.jpeg")) +
        list(user_dir.glob("*.png"))
    )

    for path in images:
        image = cv2.imread(str(path))
        features = extract_features_from_bgr(image)
        if features is None:
            print(f"Skipping: no hand detected -> {path}")
            continue
        X.append(features)
        y.append(user_id)

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)

if len(X) < 2 or len(np.unique(y)) < 2:
    raise SystemExit("Need valid images from at least 2 different users.")

classes, counts = np.unique(y, return_counts=True)
print("Samples per user:")
for cls, count in zip(classes, counts):
    print(f"  User {cls}: {count}")

num_classes = len(classes)

if np.min(counts) >= 2 and len(X) >= num_classes * 2:
    test_size = max(num_classes, int(round(len(X) * 0.20)))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )
else:
    X_train, X_test, y_train, y_test = X, X, y, y

k = min(3, len(X_train))
if k % 2 == 0:
    k -= 1
k = max(k, 1)

model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=k, weights="distance")
)

model.fit(X_train, y_train)
pred = model.predict(X_test)

print(f"Validation accuracy: {accuracy_score(y_test, pred) * 100:.2f}%")
print(classification_report(y_test, pred, zero_division=0))
model.fit(X, y)

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({
    "model": model,
    "classes": classes.tolist(),
    "threshold": 0.70,
    "feature_version": 1
}, MODEL_PATH)

print(f"Saved model: {MODEL_PATH.resolve()}")
