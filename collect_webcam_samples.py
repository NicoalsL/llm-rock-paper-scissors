"""Collecte interactive de vraies photos de main via la webcam, pour enrichir le dataset
et corriger le biais du modele sur des images reelles (vs le dataset synthetique fourni).

Lancer avec : python collect_webcam_samples.py

Pour chaque classe (rock, paper, scissors) :
  - fais le geste demande devant la camera
  - appuie sur ESPACE pour capturer une image (des que le cadre vert "Main detectee" apparait)
  - repete jusqu'a atteindre le nombre cible (30 par defaut)
  - appuie sur "n" pour passer a la classe suivante avant d'avoir atteint le nombre cible
  - appuie sur "q" pour quitter completement
"""
import pathlib

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

PROJECT = pathlib.Path(__file__).parent
MODELS_DIR = PROJECT / "models"
OUTPUT_DIR = PROJECT / "Rock-Paper-Scissors" / "webcam_train"
TARGET_PER_CLASS = 30
PADDING = 0.35

CLASSES = [
    ("rock", "PIERRE (poing ferme)"),
    ("paper", "FEUILLE (main ouverte)"),
    ("scissors", "CISEAUX (index + majeur en V)"),
]

base_options = mp_python.BaseOptions(model_asset_path=str(MODELS_DIR / "hand_landmarker.task"))
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1, min_hand_detection_confidence=0.4)
detector = vision.HandLandmarker.create_from_options(options)


def detect_hand_bbox(frame_bgr, padding_ratio=PADDING):
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)
    if not result.hand_landmarks:
        return None
    lm = result.hand_landmarks[0]
    xs = [p.x * w for p in lm]
    ys = [p.y * h for p in lm]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + padding_ratio)
    return (max(0, int(cx - side / 2)), max(0, int(cy - side / 2)),
            min(w, int(cx + side / 2)), min(h, int(cy + side / 2)))


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("ERREUR : impossible d'ouvrir la webcam.")
    raise SystemExit(1)

for _ in range(15):
    cap.read()

print("=== Collecte de photos pour enrichir le dataset ===")
print("ESPACE = capturer | n = classe suivante | q = quitter\n")

stop_all = False
for cls, label in CLASSES:
    if stop_all:
        break
    out_dir = OUTPUT_DIR / cls
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(out_dir.glob("*.png")))
    count = existing
    print(f"--- Classe : {label} ({count}/{TARGET_PER_CLASS} deja presentes) ---")

    while count < TARGET_PER_CLASS:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        bbox = detect_hand_bbox(frame)

        display = frame.copy()
        if bbox:
            cv2.rectangle(display, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
        cv2.putText(display, f"Geste : {label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display, f"Captures : {count}/{TARGET_PER_CLASS}  (ESPACE=capturer, n=suivant, q=quitter)",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Collecte de photos - Pierre-Feuille-Ciseaux", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' ') and bbox:
            x1, y1, x2, y2 = bbox
            crop = frame[y1:y2, x1:x2]
            path = out_dir / f"webcam_{cls}_{count:03d}.png"
            cv2.imwrite(str(path), crop)
            count += 1
            print(f"  Capture {count}/{TARGET_PER_CLASS} -> {path.name}")
        elif key == ord('n'):
            break
        elif key == ord('q'):
            stop_all = True
            break

cap.release()
cv2.destroyAllWindows()

print("\nTerminé. Résumé :")
for cls, _ in CLASSES:
    n = len(list((OUTPUT_DIR / cls).glob("*.png")))
    print(f"  {cls}: {n} images dans {OUTPUT_DIR / cls}")
