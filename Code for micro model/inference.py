import torch
import timm
from PIL import Image
from scripts.utils import get_transforms
import torch.nn.functional as F
import os

# === CONFIGURATION ===
# IMAGE_PATH = "reg_29777.bmp"  
IMAGE_PATH = "img3.png" 
MODEL_PATH = "models/student_resnet18.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


CLASSES = ["Negative", "Positive", "Surprise"]

def predict_emotion():
    print(f"--- Emotion Classifier Inference ---")
    print(f"Device: {DEVICE}")
    
    # 1. Check if image exists
    if not os.path.exists(IMAGE_PATH):
        print(f"Error: Image not found at {IMAGE_PATH}")
        return

    # 2. Load the Model Architecture (Student ResNet18)
    model = timm.create_model("resnet18", pretrained=False, num_classes=len(CLASSES))
    
    # 3. Load Weights
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model weights not found at {MODEL_PATH}")
        print("   Run main.py first to train the student!")
        return
        
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print("Model weights loaded successfully.")
    except Exception as e:
        print(f"Error loading weights: {e}")
        return

    model.to(DEVICE)
    model.eval()

    # 4. Preprocess Image
    _, val_transform = get_transforms(224)
    
    try:
        img = Image.open(IMAGE_PATH).convert("RGB")
        img_tensor = val_transform(img).unsqueeze(0).to(DEVICE) # Add batch dimension
    except Exception as e:
        print(f"Error processing image: {e}")
        return

    # 5. Prediction
    with torch.no_grad():
        logits = model(img_tensor)
        probs = F.softmax(logits, dim=1)
        
        # Get top prediction
        conf, pred_idx = torch.max(probs, 1)
        predicted_label = CLASSES[pred_idx.item()]
        confidence = conf.item() * 100

    # 6. Output Results
    print("\n" + "="*30)
    print(f"Image:    {IMAGE_PATH}")
    print(f"Prediction: {predicted_label.upper()}")
    print(f"Confidence: {confidence:.2f}%")
    print("="*30)
    
    print("\nFull Probabilities:")
    for i, class_name in enumerate(CLASSES):
        print(f"  - {class_name}: {probs[0][i].item()*100:.2f}%")

if __name__ == "__main__":
    predict_emotion()