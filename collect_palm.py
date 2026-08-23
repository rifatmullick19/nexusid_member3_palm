import argparse
from pathlib import Path
import cv2
from app.palm_features import detect_hand

parser = argparse.ArgumentParser()
parser.add_argument("--user-id", required=True)
parser.add_argument("--count", type=int, default=30)
parser.add_argument("--camera", type=int, default=0)
args = parser.parse_args()

out_dir = Path("datasets") / "palms" / str(args.user_id)
out_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(args.camera)
if not cap.isOpened():
    raise RuntimeError("Could not open camera. Check camera permissions/index.")
window_name = "NexusID Palm Dataset Collector"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 900, 650)

existing = list(out_dir.glob("*.jpg"))
saved = len(existing)

numbers = []
for p in existing:
    try:
        numbers.append(int(p.stem.split("_")[-1]))
    except ValueError:
        pass

next_index = max(numbers, default=0) + 1

print("SPACE = save image | Q = quit")
print(f"Saving to: {out_dir.resolve()}")

while saved < args.count:
    ok, frame = cap.read()
    if not ok:
        break

    preview = frame.copy()
    cv2.putText(preview, f"User {args.user_id} | Saved {saved}/{args.count}",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    cv2.putText(preview, "Show palm - SPACE save - Q quit",
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)

    cv2.imshow(window_name, preview)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == 32:
        if not detect_hand(frame):
            print("No hand detected. Try again.")
            continue

        filename = out_dir / f"palm_{next_index:03d}.jpg"
        cv2.imwrite(str(filename), frame)
        saved += 1
        next_index += 1
        print(f"Saved {filename}")

cap.release()
cv2.destroyAllWindows()
print(f"Finished. Total images: {saved}")
