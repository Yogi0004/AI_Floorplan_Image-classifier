"""
FLOOR PLAN DETECTOR - TRAINING SCRIPT
======================================
Trains a binary classifier: "Is this a floor plan?" (YES/NO)

IMPORTANT: Run data_preprocess.py first!

Run: python train.py
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================
print("\n" + "="*70)
print("🎓 FLOOR PLAN DETECTOR - TRAINING")
print("="*70)

DATASET_ROOT = r'C:\Users\user\Desktop\Data_Preprocessing\dataset'
MODEL_SAVE_PATH = 'floorplan_detector.pth'

IMAGE_SIZE = 224
BATCH_SIZE =2        # Small for CPU
NUM_EPOCHS = 50      # Reduced for faster training
LEARNING_RATE = 0.0001
DEVICE = torch.device('cpu')

print(f"\n📋 Configuration:")
print(f"   Dataset: {DATASET_ROOT}")
print(f"   Model: ResNet-18 (pretrained)")
print(f"   Device: {DEVICE}")
print(f"   Batch Size: {BATCH_SIZE}")
print(f"   Epochs: {NUM_EPOCHS}")
print("="*70 + "\n")

# ==========================================
# DATASET CLASS
# ==========================================
class FloorPlanDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.transform = transform
        self.images = []
        self.labels = []
        
        # Load floor plan images (label = 1)
        fp_dir = os.path.join(root_dir, split, 'floorplan')
        if os.path.exists(fp_dir):
            for img in os.listdir(fp_dir):
                if img.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.images.append(os.path.join(fp_dir, img))
                    self.labels.append(1)
        
        # Load non-floor plan images (label = 0)
        nfp_dir = os.path.join(root_dir, split, 'not_floorplan')
        if os.path.exists(nfp_dir):
            for img in os.listdir(nfp_dir):
                if img.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.images.append(os.path.join(nfp_dir, img))
                    self.labels.append(0)
        
        print(f"✅ {split.upper()}: {len(self.images)} images")
        print(f"      Floor plans: {sum(self.labels)}")
        print(f"      Not floor plans: {len(self.labels) - sum(self.labels)}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            dummy = torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE)
            return dummy, label

# ==========================================
# MODEL
# ==========================================
class FloorPlanDetector(nn.Module):
    def __init__(self):
        super(FloorPlanDetector, self).__init__()
        self.model = models.resnet18(pretrained=True)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = self.model(x)
        x = self.sigmoid(x)
        return x

# ==========================================
# TRAINING
# ==========================================
def train():
    print("📂 Loading datasets...")
    print("-" * 70)
    
    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    try:
        train_dataset = FloorPlanDataset(DATASET_ROOT, 'train', train_transform)
        val_dataset = FloorPlanDataset(DATASET_ROOT, 'val', val_transform)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("\n💡 Make sure you ran: python data_preprocess.py")
        return
    
    if len(train_dataset) < 20:
        print("\n❌ ERROR: Not enough training data!")
        print("   Need at least 20 images per class (40 total)")
        return
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"\n✅ Data loaded successfully!")
    print("-" * 70 + "\n")
    
    # Model
    print("🏗️ Building model...")
    model = FloorPlanDetector().to(DEVICE)
    print(f"✅ ResNet-18 model ready\n")
    
    # Loss & Optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training history
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    
    print("="*70)
    print("🎯 TRAINING STARTED")
    print("="*70 + "\n")
    
    for epoch in range(NUM_EPOCHS):
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}]")
        print("-" * 70)
        
        # TRAINING
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        
        for images, labels in tqdm(train_loader, desc="Training  "):
            images = images.to(DEVICE)
            labels = labels.float().unsqueeze(1).to(DEVICE)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            preds = (outputs > 0.5).float()
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
        
        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        
        # VALIDATION
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validation"):
                images = images.to(DEVICE)
                labels = labels.float().unsqueeze(1).to(DEVICE)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                preds = (outputs > 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        
        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss:   {val_loss:.4f}   | Val Acc:   {val_acc:.2f}%")
        
        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'best_val_acc': best_val_acc,
                'epoch': epoch + 1
            }, MODEL_SAVE_PATH)
            print(f"✅ Saved best model (Val Acc: {val_acc:.2f}%)")
        print()
    
    # Plot
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], 'b-o', label='Train')
    plt.plot(history['val_loss'], 'r-s', label='Val')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], 'b-o', label='Train')
    plt.plot(history['val_acc'], 'r-s', label='Val')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    print("✅ Plot saved: training_history.png")
    
    print("\n" + "="*70)
    print("✨ TRAINING COMPLETE!")
    print("="*70)
    print(f"\n🏆 Best Val Accuracy: {best_val_acc:.2f}%")
    print(f"💾 Model: {MODEL_SAVE_PATH}")
    print(f"\n📝 Next: python app.py")
    print("="*70 + "\n")

if __name__ == '__main__':
    try:
        train()
    except KeyboardInterrupt:
        print("\n⚠️ Training stopped by user")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()