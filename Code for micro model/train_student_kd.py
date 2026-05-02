

## train_student_kd.py
import torch
import timm
from torch.utils.data import DataLoader
from scripts.dataset import LabeledDataset
from scripts.utils import get_transforms, compute_metrics # <--- Added compute_metrics
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

class DistillLoss(torch.nn.Module):
    def __init__(self, T=4.0, alpha=0.7):
        super().__init__()
        self.T = T
        self.alpha = alpha
        self.ce = torch.nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, labels):
        kd = F.kl_div(F.log_softmax(student_logits/self.T, dim=1),
                      F.softmax(teacher_logits/self.T, dim=1),
                      reduction="batchmean")*(self.T*self.T)
        ce = self.ce(student_logits, labels)
        return self.alpha*kd + (1-self.alpha)*ce

def train_student(train_csvs, val_csvs, device="cuda"):
    BATCH_SIZE = 32
    EPOCHS = 20
    IMG_DIR = "data/index"

    train_transform, val_transform = get_transforms(224)
    
    print("Loading Training Data for Student...")
    train_dataset = LabeledDataset(IMG_DIR, train_csvs, transform=train_transform)
    
    print("Loading Validation Data for Student...")
    val_dataset = LabeledDataset(IMG_DIR, val_csvs, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # Load Teacher
    teacher = timm.create_model("resnet50", pretrained=False, num_classes=len(train_csvs))
    teacher.load_state_dict(torch.load("models/teacher_finetuned_resnet50.pth"))
    teacher.to(device).eval()

    # Create Student
    student = timm.create_model("resnet18", pretrained=False, num_classes=len(train_csvs))
    student.to(device)

    optimizer = torch.optim.Adam(student.parameters(), lr=1e-5)
    scaler = GradScaler()
    criterion = DistillLoss()

    print("=== Student Training (KD) ===")
    for epoch in range(EPOCHS):
        # --- TRAINING PHASE ---
        student.train()
        all_train_preds = []
        all_train_labels = []
        total_loss = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device)
            
            with torch.no_grad():
                teacher_logits = teacher(imgs)
            
            optimizer.zero_grad()
            with autocast():
                student_logits = student(imgs)
                loss = criterion(student_logits, teacher_logits, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item() * imgs.size(0)

            # Store predictions for metrics
            preds = student_logits.argmax(dim=1)
            all_train_preds.extend(preds.cpu().numpy())
            all_train_labels.extend(labels.cpu().numpy())
            
            loop.set_postfix(loss=loss.item())
            
        # Calculate Train Metrics
        train_acc, train_prec, train_rec, train_f1 = compute_metrics(all_train_labels, all_train_preds)

        # --- VALIDATION PHASE ---
        student.eval()
        all_val_preds = []
        all_val_labels = []
        
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                
                # Forward pass
                student_logits = student(imgs)
                
                # Store predictions
                preds = student_logits.argmax(dim=1)
                all_val_preds.extend(preds.cpu().numpy())
                all_val_labels.extend(labels.cpu().numpy())
        
        # Calculate Val Metrics
        if len(all_val_labels) > 0:
            val_acc, val_prec, val_rec, val_f1 = compute_metrics(all_val_labels, all_val_preds)
        else:
            val_acc, val_prec, val_rec, val_f1 = 0.0, 0.0, 0.0, 0.0

        print(f"Epoch {epoch+1} Summary:")
        print(f"  Train -> Acc: {train_acc:.4f} | F1: {train_f1:.4f}")
        print(f"  Val   -> Acc: {val_acc:.4f} | Prec: {val_prec:.4f} | Rec: {val_rec:.4f} | F1: {val_f1:.4f}")

    torch.save(student.state_dict(), "models/student_resnet18.pth")
    print("Student model saved!")