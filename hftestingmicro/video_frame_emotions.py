from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


MODEL_ID = "LaurenGurgiolo/vit-micro-facial-expressions"
DEFAULT_SAMPLE_EVERY = 5

EMOTION_NAMES = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
    7: "Unknown",
    8: "Unknown",
}


def build_label_map(model) -> list[str]:
    labels = []
    for idx in range(int(model.config.num_labels)):
        labels.append(EMOTION_NAMES.get(idx, f"Emotion {idx}"))
    return labels


def select_largest_face(frame_bgr, face_cascade):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return frame_bgr[y : y + h, x : x + w]


def preprocess(frame_bgr, processor):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)
    return processor(images=image, return_tensors="pt")


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze video frames with HF micro-expression model.")
    parser.add_argument("--video", type=Path, required=True, help="Path to video file")
    parser.add_argument("--output", type=Path, default=Path("video_emotions.csv"), help="CSV output path")
    parser.add_argument("--sample-every", type=int, default=DEFAULT_SAMPLE_EVERY, help="Process every Nth frame")
    parser.add_argument("--max-frames", type=int, default=0, help="Limit processed frames (0 = all)")
    parser.add_argument("--face-detect", action="store_true", help="Use face detection and crop the largest face")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    labels = build_label_map(model)

    face_cascade = None
    if args.face_detect:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_index = 0
    processed = 0

    rows = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_index += 1
            if frame_index % args.sample_every != 0:
                continue

            if args.face_detect:
                face = select_largest_face(frame, face_cascade)
                if face is None:
                    continue
                frame_in = face
            else:
                frame_in = frame

            inputs = preprocess(frame_in, processor)
            with torch.no_grad():
                logits = model(**inputs).logits

            probs = torch.softmax(logits, dim=-1)[0]
            pred_idx = int(torch.argmax(probs).item())
            pred_label = labels[pred_idx]
            pred_conf = float(probs[pred_idx])

            topk = torch.topk(probs, k=min(3, probs.shape[0]))
            top3 = []
            for score, idx in zip(topk.values.tolist(), topk.indices.tolist()):
                label_name = labels[int(idx)]
                top3.append(f"{label_name}:{float(score):.4f}")

            timestamp = frame_index / fps if fps > 0 else 0.0
            rows.append(
                {
                    "frame": frame_index,
                    "timestamp_sec": round(timestamp, 3),
                    "pred_label": pred_label,
                    "pred_confidence": round(pred_conf, 4),
                    "top3": " | ".join(top3),
                }
            )

            processed += 1
            if args.max_frames and processed >= args.max_frames:
                break
    finally:
        cap.release()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["frame", "timestamp_sec", "pred_label", "pred_confidence", "top3"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
