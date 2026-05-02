from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


MODEL_ID = "LaurenGurgiolo/vit-micro-facial-expressions"
DEFAULT_CAMERA_INDEX = 0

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


def preprocess_frame(frame_bgr, processor):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)
    return processor(images=image, return_tensors="pt")


def predict_probs(model, processor, frame_bgr):
    inputs = preprocess_frame(frame_bgr, processor)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    return probs


def draw_probability_legend(canvas, labels, probs, origin=(20, 70), bar_width=320, bar_height=22):
    x0, y0 = origin
    max_label_width = 0
    for label in labels:
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
        max_label_width = max(max_label_width, label_size[0])

    for i, (label, prob) in enumerate(zip(labels, probs)):
        y = y0 + i * 34
        value_text = f"{prob * 100:5.1f}%"
        cv2.putText(canvas, label, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)

        bar_x = x0 + max_label_width + 18
        bar_y = y - 16
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        filled = int(bar_width * float(prob))
        color = (0, 180, 0) if prob >= 0.5 else (0, 165, 255) if prob >= 0.25 else (70, 70, 220)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + filled, bar_y + bar_height), color, -1)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (200, 200, 200), 1)
        cv2.putText(canvas, value_text, (bar_x + bar_width + 12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def parse_args():
    parser = argparse.ArgumentParser(description="Raw HF micro-expression webcam with probability legend.")
    parser.add_argument("--camera-index", type=int, default=DEFAULT_CAMERA_INDEX, help="Webcam index to open")
    parser.add_argument("--mirror", action="store_true", help="Mirror webcam preview")
    return parser.parse_args()


def main():
    args = parse_args()

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    labels = build_label_map(model)

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera_index}")

    window_name = "HF Micro-Expression Raw Webcam"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    panel_width = 520
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            probs = predict_probs(model, processor, frame)
            pred_idx = int(np.argmax(probs))
            pred_label = labels[pred_idx]
            pred_conf = float(probs[pred_idx])

            h, w = frame.shape[:2]
            panel = np.zeros((h, panel_width, 3), dtype=np.uint8)
            panel[:] = (18, 18, 18)

            cv2.putText(panel, "HF Micro-Expression Legend", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(panel, f"Top: {pred_label}  {pred_conf * 100:5.1f}%", (20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(panel, "Raw probabilities", (20, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 200, 200), 1, cv2.LINE_AA)

            draw_probability_legend(panel, labels, probs, origin=(20, 132), bar_width=290, bar_height=20)

            combined = np.hstack([frame, panel])

            cv2.putText(combined, "Press q to quit", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window_name, combined)

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
