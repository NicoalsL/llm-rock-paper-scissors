"""Bonus Streamlit : interface pour le jeu Pierre-Feuille-Ciseaux.

Lancer avec : streamlit run app.py
"""
import json
import pathlib
import random
import time
from collections import Counter

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from tensorflow import keras

MODELS_DIR = pathlib.Path("models")
DATA_DIR = pathlib.Path("Rock-Paper-Scissors")
IMG_SIZE = (96, 96)
HAND_PADDING_RATIO = 0.35  # marge ajoutee autour de la main detectee

AVAILABLE_MODELS = {
    "CNN maison": MODELS_DIR / "custom_cnn.keras",
    "MobileNetV2 (transfer learning)": MODELS_DIR / "mobilenetv2_transfer.keras",
    "MobileNetV2 + dropout renforce (notebook 3)": MODELS_DIR / "mobilenet_dropout_finetune.keras",
}

BEATS = {"rock": "scissors", "scissors": "paper", "paper": "rock"}
FR_NAMES = {"rock": "Pierre", "paper": "Feuille", "scissors": "Ciseaux"}


@st.cache_resource
def load_class_names():
    with open(MODELS_DIR / "class_names.json") as f:
        return json.load(f)


@st.cache_resource
def load_model(path_str):
    return keras.models.load_model(path_str)


@st.cache_resource
def load_hand_detector():
    base_options = mp_python.BaseOptions(model_asset_path=str(MODELS_DIR / "hand_landmarker.task"))
    options = vision.HandLandmarkerOptions(
        base_options=base_options, num_hands=1, min_hand_detection_confidence=0.4
    )
    return vision.HandLandmarker.create_from_options(options)


def detect_hand_bbox(detector, frame_bgr, padding_ratio=HAND_PADDING_RATIO):
    """Detecte la main et renvoie un carre (x1, y1, x2, y2) autour d'elle, avec marge.
    Renvoie None si aucune main n'est detectee dans la frame."""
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

    x1n = max(0, int(cx - side / 2))
    y1n = max(0, int(cy - side / 2))
    x2n = min(w, int(cx + side / 2))
    y2n = min(h, int(cy + side / 2))
    return x1n, y1n, x2n, y2n


def normalize_skin_background(img_bgr):
    """Segmente la peau (YCrCb) et remplace le fond par du blanc uni, pour rapprocher
    une vraie photo webcam du style du dataset d'entrainement (mains sur fond clair uni).
    Si aucune region de peau plausible n'est trouvee, renvoie l'image inchangee."""
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_bgr

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.05 * img_bgr.shape[0] * img_bgr.shape[1]:
        return img_bgr  # trop petit pour etre fiable, on ne touche a rien

    clean_mask = np.zeros(mask.shape, dtype=np.uint8)
    cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)

    out = img_bgr.copy()
    out[clean_mask == 0] = (255, 255, 255)
    return out


def preprocess_frame(frame_bgr, img_size=IMG_SIZE):
    normalized = normalize_skin_background(frame_bgr)
    rgb = cv2.cvtColor(normalized, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, img_size)
    return resized.astype(np.float32)


def predict_single(model, frame_bgr, class_names):
    x = np.expand_dims(preprocess_frame(frame_bgr), axis=0)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx])


def capture_frames_webcam(duration, capture_last_seconds, fps_capture, camera_index=0):
    # Le backend par defaut (MSMF) renvoie des frames totalement noires sur certaines
    # machines Windows : on force DirectShow, qui fonctionne de maniere fiable.
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        return None

    # Laisse la camera regler son exposition avant de commencer a afficher/capturer.
    for _ in range(15):
        cap.read()

    detector = load_hand_detector()
    frames = []
    start = time.time()
    capture_start = duration - capture_last_seconds
    next_capture = start + capture_start
    interval = 1.0 / fps_capture

    frame_placeholder = st.empty()
    timer_placeholder = st.empty()
    status_placeholder = st.empty()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)  # effet miroir : plus naturel pour se placer face a la camera
        elapsed = time.time() - start
        remaining = max(0, duration - elapsed)

        bbox = detect_hand_bbox(detector, frame)

        display = frame.copy()
        if bbox:
            cv2.rectangle(display, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            status_placeholder.markdown("🟢 Main détectée")
        else:
            status_placeholder.markdown("🔴 Aucune main détectée — montre ta main à la caméra")
        frame_placeholder.image(cv2.cvtColor(display, cv2.COLOR_BGR2RGB), channels="RGB")
        timer_placeholder.markdown(f"### Temps restant : {remaining:0.1f}s")

        if elapsed >= capture_start and time.time() >= next_capture and bbox:
            x1, y1, x2, y2 = bbox
            frames.append(frame[y1:y2, x1:x2].copy())
            next_capture += interval

        if elapsed >= duration:
            break

    cap.release()
    frame_placeholder.empty()
    timer_placeholder.empty()
    status_placeholder.empty()
    return frames


def capture_frames_dataset_fallback(n_frames, forced_class, class_names):
    cls = forced_class or random.choice(class_names)
    files = list((DATA_DIR / "test" / cls).glob("*.png"))
    chosen = random.sample(files, k=min(n_frames, len(files)))
    return [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in chosen], cls


def majority_vote_predict(models, class_names, duration, use_webcam, n_fallback_frames=5, forced_class=None):
    frames = capture_frames_webcam(duration, capture_last_seconds=2, fps_capture=5) if use_webcam else None
    used_fallback = not frames
    true_label = None
    if used_fallback:
        frames, true_label = capture_frames_dataset_fallback(n_fallback_frames, forced_class, class_names)

    votes, confidences = [], []
    for frame in frames:
        for model in models:
            label, conf = predict_single(model, frame, class_names)
            votes.append(label)
            confidences.append((label, conf))

    vote_counts = Counter(votes)
    winner, n_votes = vote_counts.most_common(1)[0]
    mean_conf = float(np.mean([c for lbl, c in confidences if lbl == winner]))
    agreement = n_votes / len(votes)
    return winner, mean_conf, agreement, used_fallback, true_label, frames[-1] if frames else None


def decide_round_winner(player_move, computer_move):
    if player_move == computer_move:
        return "égalité"
    return "joueur" if BEATS[player_move] == computer_move else "ordinateur"


st.set_page_config(page_title="Pierre-Feuille-Ciseaux IA", page_icon="✊")
st.title("✊✋✌️ Pierre-Feuille-Ciseaux vs IA")

class_names = load_class_names()

st.sidebar.header("Paramètres")
selected_model_labels = st.sidebar.multiselect(
    "Modèle(s) utilisé(s) (vote d'ensemble si plusieurs)",
    options=list(AVAILABLE_MODELS.keys()),
    default=["MobileNetV2 (transfer learning)"],
)
use_webcam = st.sidebar.checkbox("Utiliser la webcam", value=True)
duration = st.sidebar.slider("Durée du timer (s)", 2, 10, 5)
points_to_win = st.sidebar.slider("Points pour gagner", 1, 3, 2)
best_of = st.sidebar.slider("Nombre de manches max", 1, 5, 3)
min_agreement = st.sidebar.slider("Accord minimal requis", 0.0, 1.0, 0.6)
min_confidence = st.sidebar.slider("Confiance minimale requise", 0.0, 1.0, 0.5)

if not selected_model_labels:
    st.warning("Sélectionne au moins un modèle dans le menu de gauche.")
    st.stop()

models = [load_model(str(AVAILABLE_MODELS[label])) for label in selected_model_labels]

if "score" not in st.session_state:
    st.session_state.score = {"joueur": 0, "ordinateur": 0}
    st.session_state.round_no = 1
    st.session_state.history = []
    st.session_state.finished = False

st.subheader(f"Score : Joueur {st.session_state.score['joueur']} - {st.session_state.score['ordinateur']} Ordinateur")
st.caption(f"Manche {st.session_state.round_no} / {best_of}")

col1, col2 = st.columns(2)
with col1:
    play_clicked = st.button("🎮 Jouer la manche", disabled=st.session_state.finished)
with col2:
    if st.button("🔄 Réinitialiser la partie"):
        st.session_state.score = {"joueur": 0, "ordinateur": 0}
        st.session_state.round_no = 1
        st.session_state.history = []
        st.session_state.finished = False
        st.rerun()

if play_clicked and not st.session_state.finished:
    winner_label, conf, agreement, used_fallback, true_label, last_frame = majority_vote_predict(
        models, class_names, duration, use_webcam
    )

    if agreement < min_agreement or conf < min_confidence:
        st.error(
            f"Détection peu fiable (accord {agreement:.0%}, confiance {conf:.0%}). "
            "Rejoue cette manche."
        )
    else:
        computer_move = random.choice(class_names)
        round_winner = decide_round_winner(winner_label, computer_move)
        if round_winner in st.session_state.score:
            st.session_state.score[round_winner] += 1

        if last_frame is not None:
            col_a, col_b = st.columns(2)
            with col_a:
                st.image(cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB), caption="Capture brute", width=220)
            with col_b:
                st.image(
                    cv2.cvtColor(normalize_skin_background(last_frame), cv2.COLOR_BGR2RGB),
                    caption="Ce que le modèle voit (fond normalisé)",
                    width=220,
                )

        st.write(f"**Joueur** : {FR_NAMES[winner_label]} (confiance {conf:.0%}, accord {agreement:.0%})")
        st.write(f"**Ordinateur** : {FR_NAMES[computer_move]}")
        if used_fallback:
            st.info(f"Webcam indisponible : image du dataset utilisée (classe réelle : {true_label}).")
        st.success(f"Résultat de la manche : **{round_winner}**")

        st.session_state.history.append((winner_label, computer_move, round_winner))
        st.session_state.round_no += 1

        if st.session_state.round_no > best_of or max(st.session_state.score.values()) >= points_to_win:
            st.session_state.finished = True

if st.session_state.finished:
    s = st.session_state.score
    if s["joueur"] > s["ordinateur"]:
        st.balloons()
        st.header("🏆 Le joueur remporte la partie !")
    elif s["ordinateur"] > s["joueur"]:
        st.header("🤖 L'ordinateur remporte la partie !")
    else:
        st.header("🤝 Match nul.")

if st.session_state.history:
    st.subheader("Historique des manches")
    for i, (p, c, w) in enumerate(st.session_state.history, start=1):
        st.write(f"Manche {i} : Joueur = {FR_NAMES[p]}, Ordinateur = {FR_NAMES[c]} -> {w}")
