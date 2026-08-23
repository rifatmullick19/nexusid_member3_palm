# NexusID AI — Member 3: Palm Recognition

This package covers ONLY Member 3:

- Palm/hand dataset collection
- MediaPipe Hands landmark detection
- Feature extraction
- KNN palm matching
- FastAPI `POST /verify-palm`

## Setup

Recommended: Python 3.11.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Then:
```bash
pip install -r requirements.txt
```

## 1. Collect images

For each registered user, collect about 30 images:

```bash
python collect_palm.py --user-id 1 --count 30
python collect_palm.py --user-id 2 --count 30
```

Press SPACE to save a detected hand. Press Q to quit.

Images are stored in:
`datasets/palms/<user_id>/`

## 2. Train

```bash
python train_palm.py
```

This creates:
`models/palm_knn.joblib`

Use at least 2 users for an identity-classification demo.

## 3. Test one image

```bash
python test_palm.py path/to/palm.jpg
```

## 4. Start the API

```bash
uvicorn app.main:app --reload
```

Open:
`http://127.0.0.1:8000/docs`

Use `POST /verify-palm` and upload an image using the field name `image`.

Example:
```json
{
  "user_id": 1,
  "confidence": 95.0,
  "verified": true
}
```

Member 1's Java program can send a multipart HTTP POST to:
`http://127.0.0.1:8000/verify-palm`

## Flow

Camera/image -> FastAPI -> MediaPipe Hands -> 21 landmarks -> normalized features -> KNN -> user_id/confidence

This is a college/demo prototype, not a production biometric security system. Camera angle, lighting and occlusion can affect accuracy.
