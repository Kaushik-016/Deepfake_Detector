import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from models.model import DeepfakeDetector
from utils.dataset import DeepfakeDataset
from utils.preprocess import train_transforms, val_transforms
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

# ── Config ──────────────────────────────────────────
REAL_DIR        = 'data/real'
FAKE_DIR        = 'data/fake'
EPOCHS_FROZEN   = 3      # Reduced for CPU
EPOCHS_UNFROZEN = 5      # Reduced for CPU
BATCH_SIZE      = 8     # Smaller batch for CPU RAM
LR_FROZEN       = 1e-3
LR_UNFROZEN     = 1e-4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training on: {DEVICE}")

# ── Dataset ─────────────────────────────────────────
full_dataset = DeepfakeDataset(REAL_DIR, FAKE_DIR, transform=train_transforms)
val_size     = int(0.15 * len(full_dataset))
test_size    = int(0.10 * len(full_dataset))
train_size   = len(full_dataset) - val_size - test_size

train_set, val_set, test_set = random_split(
    full_dataset, [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

val_set.dataset.transform  = val_transforms
test_set.dataset.transform = val_transforms

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=False)
val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

print(f"Train: {len(train_set)} | Val: {len(val_set)} | Test: {len(test_set)}")

# ── Model ────────────────────────────────────────────
model     = DeepfakeDetector(freeze_backbone=True).to(DEVICE)
criterion = nn.BCEWithLogitsLoss()

# ── Training function ────────────────────────────────
def train_epoch(loader, optimizer):
    model.train()
    total_loss, correct = 0, 0
    for images, labels in tqdm(loader, desc="  Training"):
        images = images.to(DEVICE)
        labels = labels.float().unsqueeze(1).to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = (torch.sigmoid(outputs) > 0.5).float()
        correct += (preds == labels).sum().item()

    return total_loss / len(loader), correct / len(loader.dataset)

def evaluate(loader):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Evaluating"):
            outputs = torch.sigmoid(model(images.to(DEVICE))).cpu()
            all_probs.extend(outputs.squeeze().tolist())
            all_labels.extend(labels.tolist())

    preds    = [1 if p > 0.5 else 0 for p in all_probs]
    accuracy = sum(p == l for p, l in zip(preds, all_labels)) / len(all_labels)
    auc      = roc_auc_score(all_labels, all_probs)
    return accuracy, auc

# ── Phase 1: Frozen backbone ─────────────────────────
print("\n--- Phase 1: Training classifier head only ---")
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=LR_FROZEN
)

for epoch in range(EPOCHS_FROZEN):
    loss, acc = train_epoch(train_loader, optimizer)
    val_acc, val_auc = evaluate(val_loader)
    print(f"Epoch {epoch+1}/{EPOCHS_FROZEN} | Loss: {loss:.4f} | Train Acc: {acc:.4f} | Val Acc: {val_acc:.4f} | AUC: {val_auc:.4f}")

# ── Phase 2: Unfreeze and fine-tune ──────────────────
print("\n--- Phase 2: Full fine-tuning ---")
model.unfreeze()
optimizer = torch.optim.Adam(model.parameters(), lr=LR_UNFROZEN)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_UNFROZEN)

best_auc = 0
for epoch in range(EPOCHS_UNFROZEN):
    loss, acc = train_epoch(train_loader, optimizer)
    val_acc, val_auc = evaluate(val_loader)
    scheduler.step()
    print(f"Epoch {epoch+1}/{EPOCHS_UNFROZEN} | Loss: {loss:.4f} | Train Acc: {acc:.4f} | Val Acc: {val_acc:.4f} | AUC: {val_auc:.4f}")

    if val_auc > best_auc:
        best_auc = val_auc
        torch.save(model.state_dict(), 'models/best_model.pth')
        print(f"  ✅ Best model saved (AUC: {best_auc:.4f})")

print(f"\nTraining complete! Best AUC: {best_auc:.4f}")

# ── Final test evaluation ─────────────────────────────
print("\n--- Final Test Evaluation ---")
model.load_state_dict(torch.load('models/best_model.pth'))
test_acc, test_auc = evaluate(test_loader)
print(f"Test Accuracy: {test_acc:.4f} | Test AUC: {test_auc:.4f}")