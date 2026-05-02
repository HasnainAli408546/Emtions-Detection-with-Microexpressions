"""Compare ALL available student resnet checkpoints to find the real difference."""
import torch
import numpy as np
from torchvision.models import resnet18

# All checkpoint paths
checkpoints = {
    "new_student_resnet18.pth (backend uses this)": r"d:\Code\FYP\emotion-detection\models\new_student_resnet18.pth",
    "student_resnet18/data.pkl (old pkl)": r"d:\Code\FYP\new student_resnet\student_resnet18\data.pkl",
}

# The other guy's labels (alphabetical, from LabeledDataset)
training_labels = ["negative", "positive", "surprise"]

for name, path in checkpoints.items():
    print(f"\n{'='*60}")
    print(f"Checkpoint: {name}")
    print(f"  Path: {path}")
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        print(f"  Type: {type(ckpt).__name__}")
        
        if isinstance(ckpt, dict):
            non_tensor_keys = [k for k in ckpt if not isinstance(ckpt[k], torch.Tensor)]
            print(f"  Non-tensor keys: {non_tensor_keys}")
            sd = ckpt.get("state_dict", ckpt)
        else:
            sd = ckpt
            
        # Check if it's an OrderedDict / state_dict
        if hasattr(sd, 'keys'):
            fc_weight_key = [k for k in sd.keys() if 'fc' in k and 'weight' in k]
            fc_bias_key = [k for k in sd.keys() if 'fc' in k and 'bias' in k]
            if fc_weight_key:
                fc_w = sd[fc_weight_key[0]]
                print(f"  FC weight shape: {fc_w.shape}")
                print(f"  FC weight key: {fc_weight_key[0]}")
            if fc_bias_key:
                fc_b = sd[fc_bias_key[0]]
                print(f"  FC bias: {fc_b.numpy().round(4)}")
            
            # Load into model and test
            model = resnet18(weights=None)
            num_classes = fc_w.shape[0] if fc_weight_key else 3
            model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            print(f"  Load result: {len(missing)} missing, {len(unexpected)} unexpected")
            if missing:
                print(f"  Missing: {missing[:5]}")
            if unexpected:
                print(f"  Unexpected: {unexpected[:5]}")
            
            model.eval()
            
            # Test with varied inputs
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            
            print(f"\n  Inference test (labels={training_labels}):")
            for desc, val in [("black", 0.0), ("gray", 0.5), ("white", 1.0)]:
                img = np.full((224, 224, 3), val, dtype=np.float32)
                img_norm = (img - mean) / std
                tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).float()
                with torch.no_grad():
                    logits = model(tensor)
                    probs = torch.softmax(logits, dim=1).numpy()[0]
                pred = int(np.argmax(probs))
                print(f"    {desc}: probs={probs.round(3)} -> {training_labels[pred]}")
            
            # Random
            results = {l: 0 for l in training_labels}
            for _ in range(50):
                fake = torch.randn(1, 3, 224, 224)
                with torch.no_grad():
                    logits = model(fake)
                    pred = int(logits.argmax(1))
                results[training_labels[pred]] += 1
            print(f"    50 random inputs: {results}")
            
    except Exception as e:
        print(f"  ERROR: {e}")
