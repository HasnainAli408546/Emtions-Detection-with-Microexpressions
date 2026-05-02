"""Test actual inference: does the model produce varied outputs or always the same class?"""
import torch
import numpy as np
from torchvision.models import resnet18

ckpt_path = r"d:\Code\FYP\emotion-detection\models\new_student_resnet18.pth"

# Load exactly like the backend does
model = resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 3)
state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
sd = state_dict.get("state_dict", state_dict)
model.load_state_dict(sd, strict=False)
model.eval()

# Backend labels (from .env)
backend_labels = ["positive", "negative", "neutral"]

# Training labels (from LabeledDataset sorted alphabetically)
training_labels = ["negative", "positive", "surprise"]  # alphabetical sort

print("Backend label order:  ", {i: l for i, l in enumerate(backend_labels)})
print("Training label order: ", {i: l for i, l in enumerate(training_labels)})
print()

# Test with random noise images (should give some distribution)
print("=== Random noise inputs ===")
for i in range(5):
    fake = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        logits = model(fake)
        probs = torch.softmax(logits, dim=1).numpy()[0]
    pred = int(np.argmax(probs))
    print(f"  Input {i}: logits={logits.numpy()[0].round(3)} | "
          f"probs={probs.round(3)} | "
          f"pred_idx={pred} | "
          f"backend_says={backend_labels[pred]} | "
          f"training_says={training_labels[pred]}")

# Test with constant-value images (simulating real preprocessed faces)
print("\n=== ImageNet-normalized constant images ===")
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])
for val in [0.0, 0.3, 0.5, 0.7, 1.0]:
    img = np.full((224, 224, 3), val, dtype=np.float32)
    img_norm = (img - mean) / std
    tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).float()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).numpy()[0]
    pred = int(np.argmax(probs))
    print(f"  Pixel={val}: probs={probs.round(3)} | "
          f"pred_idx={pred} | "
          f"backend={backend_labels[pred]} | "
          f"training={training_labels[pred]}")

# Check FC weights bias
print("\n=== FC layer bias ===")
fc_bias = model.fc.bias.detach().numpy()
fc_weight_norm = np.linalg.norm(model.fc.weight.detach().numpy(), axis=1)
print(f"FC biases:       {fc_bias.round(4)}")
print(f"FC weight norms: {fc_weight_norm.round(4)}")
print(f"Bias winner:     idx {np.argmax(fc_bias)} = "
      f"backend:'{backend_labels[np.argmax(fc_bias)]}' / "
      f"training:'{training_labels[np.argmax(fc_bias)]}'")
