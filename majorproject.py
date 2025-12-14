# =====================================================
# Hybrid XAI-Driven Deep Learning Framework
# with Grad-CAM visualization and auto-save
# =====================================================

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from PIL import Image
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# =====================================================
# 1️⃣ Dataset Path
# =====================================================
DATASET_PATH = r"c:\Users\tiger\Desktop\GENERAL PROJECT\ulcerative-colitis"

# =====================================================
# 2️⃣ Image Transformations
# =====================================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# =====================================================
# 3️⃣ Dataset Class
# =====================================================
class KvasirDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.paths = []
        self.labels = []
        self.transform = transform

        subdirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        if subdirs:
            self.classes = sorted(subdirs)
            for i, cls in enumerate(self.classes):
                class_dir = os.path.join(root_dir, cls)
                for img in os.listdir(class_dir):
                    if img.lower().endswith(('.jpg', '.jpeg', '.png')):
                        self.paths.append(os.path.join(class_dir, img))
                        self.labels.append(i)
        else:
            self.classes = ["ulcerative-colitis"]
            for img in os.listdir(root_dir):
                if img.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.paths.append(os.path.join(root_dir, img))
                    self.labels.append(0)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label, self.paths[idx]

# =====================================================
# 4️⃣ Hybrid Feature Extractor
# =====================================================
class HybridFeatureExtractor(nn.Module):
    def __init__(self, num_classes=2):
        super(HybridFeatureExtractor, self).__init__()
        self.efficientnet = models.efficientnet_b3(weights='IMAGENET1K_V1')
        self.resnet = models.resnet50(weights='IMAGENET1K_V1')

        self.efficientnet.classifier = nn.Identity()
        self.resnet.fc = nn.Identity()

        combined_dim = 1536 + 2048
        self.fc = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        f1 = self.efficientnet(x)
        f2 = self.resnet(x)
        fused = torch.cat([f1, f2], dim=1)
        out = self.fc(fused)
        return out, fused.detach()

# =====================================================
# 5️⃣ Training Function
# =====================================================
def train_model(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for imgs, labels, _ in tqdm(dataloader, desc="Training"):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs, _ = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

# =====================================================
# 6️⃣ Grad-CAM Function
# =====================================================
def generate_gradcam(model, img_path, transform, device, save_dir="gradcam_results"):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)

    # Hook last resnet block
    gradients = []
    activations = []

    def forward_hook(module, input, output):
        activations.append(output.detach())

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    target_layer = model.resnet.layer4[-1]
    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_full_backward_hook(backward_hook)

    outputs, _ = model(img_tensor)
    pred_class = outputs.argmax(dim=1).item()

    score = outputs[0, pred_class]
    model.zero_grad()
    score.backward()

    act = activations[0].squeeze(0)
    grad = gradients[0].squeeze(0)
    pooled_grad = grad.mean(dim=(1, 2))

    for i in range(act.shape[0]):
        act[i, :, :] *= pooled_grad[i]

    heatmap = act.mean(dim=0).cpu().numpy()
    heatmap = np.maximum(heatmap, 0)
    heatmap /= (heatmap.max() + 1e-8)

    heatmap = Image.fromarray(np.uint8(255 * heatmap)).resize(img.size)
    heatmap = np.array(heatmap)
    cmap = plt.get_cmap("jet")
    heatmap_color = (cmap(heatmap / 255.0)[:, :, :3] * 255).astype(np.uint8)

    overlay = (0.6 * np.array(img) + 0.4 * heatmap_color).astype(np.uint8)
    out_path = os.path.join(save_dir, os.path.basename(img_path))
    Image.fromarray(overlay).save(out_path)
    print(f"✅ Grad-CAM saved: {out_path}")

    h1.remove()
    h2.remove()

# =====================================================
# 7️⃣ Main Execution
# =====================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🟢 Using device: {device}")

    dataset = KvasirDataset(DATASET_PATH, transform=transform)
    train_idx, val_idx = train_test_split(range(len(dataset)), test_size=0.2, random_state=42)
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=8, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=8, shuffle=False)

    num_classes = len(dataset.classes)
    model = HybridFeatureExtractor(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(3):
        loss = train_model(model, train_loader, optimizer, criterion, device)
        print(f"Epoch [{epoch+1}/3] - Loss: {loss:.4f}")

    torch.save(model.state_dict(), "hybrid_model_ulcerative_colitis.pth")
    print("✅ Model saved as hybrid_model_ulcerative_colitis.pth")

    sample_img = dataset.paths[0]
    generate_gradcam(model, sample_img, transform, device)
