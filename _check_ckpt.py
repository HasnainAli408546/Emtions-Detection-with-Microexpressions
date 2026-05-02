import torch
import os

# Check the actual checkpoint being used
ckpt_path = r"d:\Code\FYP\emotion-detection\models\new_student_resnet18.pth"

if not os.path.exists(ckpt_path):
    print(f"ERROR: {ckpt_path} not found")
    # Check what's in the models folder
    models_dir = r"d:\Code\FYP\emotion-detection\models"
    print(f"\nFiles in {models_dir}:")
    for f in os.listdir(models_dir):
        full = os.path.join(models_dir, f)
        if os.path.isfile(full):
            print(f"  {f}  ({os.path.getsize(full)/1024/1024:.1f} MB)")
        else:
            print(f"  {f}/")
else:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print(f"Checkpoint type: {type(ckpt)}")
    
    if isinstance(ckpt, dict):
        # Check if it's a wrapped checkpoint or plain state_dict
        non_tensor_keys = [k for k in ckpt.keys() if not isinstance(ckpt[k], torch.Tensor)]
        tensor_keys = [k for k in ckpt.keys() if isinstance(ckpt[k], torch.Tensor)]
        
        print(f"Total keys: {len(ckpt)}")
        print(f"Tensor keys: {len(tensor_keys)}")
        print(f"Non-tensor keys: {non_tensor_keys}")
        
        if "state_dict" in ckpt:
            print("\nHas 'state_dict' wrapper key!")
            sd = ckpt["state_dict"]
            print(f"  state_dict keys: {len(sd)}")
        else:
            sd = ckpt
        
        # Check if keys match torchvision resnet18
        from torchvision.models import resnet18
        import torch.nn as nn
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 3)
        model_keys = set(model.state_dict().keys())
        ckpt_keys = set(sd.keys())
        
        missing = model_keys - ckpt_keys
        unexpected = ckpt_keys - model_keys
        
        print(f"\nModel expects {len(model_keys)} keys")
        print(f"Checkpoint has {len(ckpt_keys)} keys")
        print(f"Missing from checkpoint: {len(missing)}")
        for k in sorted(missing): print(f"  MISSING: {k}")
        print(f"Unexpected in checkpoint: {len(unexpected)}")
        for k in sorted(unexpected)[:20]: print(f"  UNEXPECTED: {k}")
        
        # Check FC layer shape
        fc_weight_key = "fc.weight"
        if fc_weight_key in sd:
            print(f"\nfc.weight shape: {sd[fc_weight_key].shape}")
            print(f"Expected: [{3}, {model.fc.in_features}]")
        
        # Try loading and check
        missing_k, unexpected_k = model.load_state_dict(sd, strict=False)
        print(f"\nActual load result: {len(missing_k)} missing, {len(unexpected_k)} unexpected")
        if missing_k:
            print("Missing:", missing_k[:10])
        if unexpected_k:
            print("Unexpected:", unexpected_k[:10])
    else:
        print(f"Checkpoint is not a dict! Type: {type(ckpt)}")
