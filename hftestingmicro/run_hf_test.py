from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch

MODEL_ID = "LaurenGurgiolo/vit-micro-facial-expressions"
IMAGE_PATH = r"d:/Code/FYP/TESTDATA/h1.jpeg"

processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageClassification.from_pretrained(MODEL_ID)

img = Image.open(IMAGE_PATH).convert("RGB")
inputs = processor(images=img, return_tensors="pt")

with torch.no_grad():
    logits = model(**inputs).logits

pred_idx = logits.argmax(-1).item()
probs = torch.softmax(logits, dim=-1)[0]
topk = torch.topk(probs, k=3)

print("pred_idx=", pred_idx)
print("pred_label=", model.config.id2label[pred_idx])
print("top3=")
for score, idx in zip(topk.values.tolist(), topk.indices.tolist()):
    print(model.config.id2label[idx], round(score, 4))
