"""Load the directory-style checkpoint and compare with the .pth file."""
import torch
import numpy as np
from torchvision.models import resnet18

# This is the directory (torch.save zipfile format)
# torch.load expects the parent directory that contains data.pkl
paths = {
    "root_student_resnet18": r"d:\Code\FYP\student_resnet18",
    "new_student_resnet18":  r"d:\Code\FYP\new student_resnet\student_resnet18",
}

training_labels = ["negative", "positive", "surprise"]

for name, path in paths.items():
    print(f"\n{'='*60}")
    print(f"Checkpoint: {name}")
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        print(f"  Type: {type(ckpt).__name__}")
        
        if isinstance(ckpt, dict):
            sd = ckpt.get("state_dict", ckpt)
        else:
            sd = ckpt
            
        if hasattr(sd, 'keys'):
            fc_keys = [k for k in sd.keys() if 'fc' in k]
            print(f"  FC keys: {fc_keys}")
            for k in fc_keys:
                print(f"    {k}: shape={sd[k].shape}")
            
            fc_w = sd.get('fc.weight', None)
            fc_b = sd.get('fc.bias', None)
            if fc_w is not None:
                print(f"  FC weight shape: {fc_w.shape}")
                num_classes = fc_w.shape[0]
            if fc_b is not None:
                print(f"  FC bias: {fc_b.numpy().round(4)}")
            
            model = resnet18(weights=None)
            model.fc = torch.nn.Linear(512, num_classes)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            print(f"  Load: {len(missing)} missing, {len(unexpected)} unexpected")
            model.eval()
            
            # Test
            mean = np.array([0.485, 0.456, 0.406])
            std_  = np.array([0.229, 0.224, 0.225])
            
            labels = training_labels if num_classes == 3 else [str(i) for i in range(num_classes)]
            print(f"  Labels: {labels}")
            
            results = {l: 0 for l in labels}
            for _ in range(50):
                fake = torch.randn(1, 3, 224, 224)
                with torch.no_grad():
                    pred = int(model(fake).argmax(1))
                results[labels[pred]] += 1
            print(f"  50 random inputs: {results}")
            
            # Constant images
            for desc, val in [("black", 0.0), ("gray", 0.5), ("white", 1.0)]:
                img = np.full((224, 224, 3), val, dtype=np.float32)
                img_norm = (img - mean) / std_
                t = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).float()
                with torch.no_grad():
                    logits = model(t)
                    probs = torch.softmax(logits, dim=1).numpy()[0]
                pred = int(np.argmax(probs))
                print(f"    {desc}: probs={probs.round(3)} -> {labels[pred]}")
                
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()
