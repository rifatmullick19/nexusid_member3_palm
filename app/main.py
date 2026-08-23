from pathlib import Path
import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from .palm_features import extract_features_from_bgr

MODEL_PATH = Path("models/palm_knn.joblib")
_bundle = None

app = FastAPI(
    title="NexusID AI - Palm Recognition API",
    version="1.0.0",
    description="Member 3 palm recognition service."
)


def get_model():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Palm model not trained. Run: python train_palm.py"
            )
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


@app.get("/")
def root():
    return {
        "service": "NexusID Palm Recognition",
        "status": "running",
        "endpoint": "POST /verify-palm"
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.exists()}


@app.post("/verify-palm")
async def verify_palm(image: UploadFile = File(...)):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image.")

    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty image.")

    array = np.frombuffer(data, dtype=np.uint8)
    image_bgr = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image.")

    features = extract_features_from_bgr(image_bgr)
    if features is None:
        raise HTTPException(
            status_code=422,
            detail="No hand/palm detected. Show one clear palm."
        )

    bundle = get_model()
    model = bundle["model"]
    threshold = float(bundle.get("threshold", 0.70))

    probabilities = model.predict_proba([features])[0]
    best_index = int(np.argmax(probabilities))
    user_id = int(model.classes_[best_index])
    confidence = float(probabilities[best_index])
    verified = (user_id != 0) and (confidence >= threshold)

    return {
        "user_id": user_id if verified else None,
        "confidence": round(confidence * 100, 2),
        "verified": verified
    }
