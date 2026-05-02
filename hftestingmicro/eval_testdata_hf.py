from pathlib import Path
import json
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

model_path = r"d:/Code/FYP/hftestingmicro/vit-micro-facial-expressions"
test_dir = Path(r"d:/Code/FYP/TESTDATA")
MIN_CONFIDENCE = 0.60
MIN_MARGIN = 0.20
NO_CLEAR_LABEL = "No clear emotion (calibrated)"

processor = AutoImageProcessor.from_pretrained(model_path)
model = AutoModelForImageClassification.from_pretrained(model_path)

rows = []
for p in sorted(test_dir.glob("*.jpeg")):
    img = Image.open(p).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    pred_idx = int(torch.argmax(probs).item())
    pred_label = model.config.id2label[pred_idx]
    sorted_idx = torch.argsort(probs)
    second_idx = int(sorted_idx[-2].item())
    second_label = model.config.id2label[second_idx]
    pred_conf = float(probs[pred_idx])
    second_conf = float(probs[second_idx])
    margin = pred_conf - second_conf

    topk = torch.topk(probs, k=min(3, probs.shape[0]))
    top3 = []
    for score, idx in zip(topk.values.tolist(), topk.indices.tolist()):
        top3.append({"label": model.config.id2label[int(idx)], "score": round(float(score), 4)})

    is_calibrated = pred_conf >= MIN_CONFIDENCE and margin >= MIN_MARGIN
    calibrated_label = pred_label if is_calibrated else NO_CLEAR_LABEL

    gt = "angry" if p.name.startswith("a") else "happy" if p.name.startswith("h") else "disgust" if p.name.startswith("d") else "unknown"
    rows.append(
        {
            "file": p.name,
            "ground_truth": gt,
            "pred_idx": pred_idx,
            "pred_label": pred_label,
            "pred_confidence": round(pred_conf, 4),
            "second_idx": second_idx,
            "second_label": second_label,
            "second_confidence": round(second_conf, 4),
            "margin": round(margin, 4),
            "calibrated_label": calibrated_label,
            "passes_calibration": is_calibrated,
            "top3": top3,
        }
    )

semantic = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

for r in rows:
    idx = r["pred_idx"]
    r["mapped_emotion_if_readme_used"] = semantic.get(
        idx, "Unknown (label not documented in README)"
    )

summary = {
    "num_labels_in_config": int(model.config.num_labels),
    "files": len(rows),
    "min_confidence": MIN_CONFIDENCE,
    "min_margin": MIN_MARGIN,
    "passed_calibration": sum(1 for r in rows if r["passes_calibration"]),
    "no_clear_after_calibration": sum(1 for r in rows if not r["passes_calibration"]),
}

print(json.dumps({"summary": summary, "rows": rows}, indent=2))
