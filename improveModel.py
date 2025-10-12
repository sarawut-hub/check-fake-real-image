# ========== Advanced AI Models สำหรับการตรวจจับภาพ Generated vs Real Image ==========
# โค้ดฉบับปรับปรุง: เพิ่มความเร็วด้วย DataLoader Optimization & Mixed Precision
# และเพิ่มความทนทานต่อภาพคุณภาพต่ำด้วย Data Augmentation

# นำเข้า library ที่จำเป็น
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm
import warnings

# นำเข้า PyTorch และส่วนประกอบที่เกี่ยวข้อง
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as transforms
    from torchvision import models
    import timm
    from transformers import ViTForImageClassification, ViTImageProcessor
except ImportError:
    print("="*80)
    print(" Lỗi: Không tìm thấy thư viện PyTorch hoặc các thư viện liên quan. ")
    print(" Vui lòng cài đặt các thư viện cần thiết bằng lệnh sau:")
    print(" pip install torch torchvision torchaudio timm transformers pandas matplotlib seaborn scikit-learn pillow tqdm")
    print("="*80)
    exit()


# นำเข้า Scikit-learn
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                           roc_auc_score, matthews_corrcoef, confusion_matrix,
                           precision_recall_curve, auc)

warnings.filterwarnings('ignore')

# ตรวจสอบว่ามี GPU หรือไม่
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  ใช้อุปกรณ์: {device}")

# ========== Custom Dataset Class สำหรับ PyTorch ==========
class ImageDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

# ========== CNN-based Classifier Architecture ==========
class AdvancedCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(AdvancedCNN, self).__init__()
        self.backbone = timm.create_model('efficientnet_b4', pretrained=True, num_classes=0)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1792, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(0.1),
            nn.Linear(128, num_classes)
        )
        self.attention = nn.MultiheadAttention(embed_dim=1792, num_heads=8, batch_first=True)

    def forward(self, x):
        features = self.backbone(x)
        features_reshaped = features.unsqueeze(1)
        attended_features, _ = self.attention(features_reshaped, features_reshaped, features_reshaped)
        attended_features = attended_features.squeeze(1)
        combined_features = features + attended_features
        output = self.classifier(combined_features)
        return output

# ========== Specialized AI Image Detector ==========
class AIImageDetector(nn.Module):
    def __init__(self, num_classes=2):
        super(AIImageDetector, self).__init__()
        resnet = models.resnet50(pretrained=True)
        self.spatial_backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.freq_conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fusion_fc = nn.Sequential(
            nn.Linear(2048 + 256, 1024), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(1024, 512), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def fft_features(self, x):
        gray = torch.mean(x, dim=1, keepdim=True)
        fft = torch.fft.fft2(gray)
        fft_shifted = torch.fft.fftshift(fft)
        magnitude = torch.abs(fft_shifted)
        log_magnitude = torch.log(magnitude + 1e-8)
        return log_magnitude.repeat(1, 3, 1, 1)

    def forward(self, x):
        spatial_features = self.spatial_backbone(x)
        spatial_pooled = self.global_pool(spatial_features).flatten(1)
        freq_input = self.fft_features(x)
        freq_features = self.freq_conv(freq_input).flatten(1)
        combined = torch.cat([spatial_pooled, freq_features], dim=1)
        output = self.fusion_fc(combined)
        return output

class DeepImageClassifierAI:
    def __init__(self, train_limit_per_class=None, batch_size=16, image_size=224):
        print("🚀 กำลังเริ่มต้นระบบ Advanced AI Image Classifier...")
        self.train_limit_per_class = train_limit_per_class
        self.batch_size = batch_size
        self.image_size = image_size
        self.device = device
        self.models, self.results = {}, {}
        self.train_path, self.test_path = "train", "test"
        self.setup_transforms()
        print(f"✅ ตั้งค่า: Train limit/class={train_limit_per_class or 'ทั้งหมด'}, Batch={batch_size}, Size={image_size}x{image_size}")
        self.model_save_dir = "saved_models"
        os.makedirs(self.model_save_dir, exist_ok=True)

    def setup_transforms(self):
        # 💡 NEW: เพิ่ม Data Augmentation สำหรับ Training
        self.train_transform = transforms.Compose([
            transforms.RandomResizedCrop(self.image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        # 💡 NEW: Transform สำหรับ Test/Validation (ไม่มี Augmentation)
        self.test_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        # Transforms สำหรับ AI Detector
        self.detector_train_transform = transforms.Compose([
            transforms.RandomResizedCrop(self.image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
        self.detector_test_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
        ])

    def load_dataset(self, folder_path, is_training=True):
        print(f"\n📂 กำลังโหลดข้อมูลจาก: {folder_path}")
        image_paths, labels = [], []
        for label, class_name in enumerate(["FAKE", "REAL"]):
            class_path = os.path.join(folder_path, class_name)
            if not os.path.exists(class_path):
                raise FileNotFoundError(f"❌ ไม่พบโฟลเดอร์ {class_name} ใน {folder_path}")
            files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if is_training and self.train_limit_per_class:
                files = files[:self.train_limit_per_class]
            print(f"🔍 โหลดภาพ {class_name}: {len(files)} ภาพ")
            for filename in files:
                image_paths.append(os.path.join(class_path, filename))
                labels.append(label)
        print(f"✅ โหลดข้อมูลเสร็จสิ้น: {len(image_paths)} ภาพ")
        return image_paths, labels

    def create_dataloaders(self, image_paths, labels, transform, shuffle=True):
        # 💡 OPTIMIZATION: เพิ่ม num_workers และ pin_memory
        num_workers = min(os.cpu_count(), 8)
        print(f"   - Using {num_workers} workers for DataLoader.")
        dataset = ImageDataset(image_paths, labels, transform)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)

    def save_model(self, model_name):
        model_path = os.path.join(self.model_save_dir, f"{model_name}.pth")
        torch.save(self.models[model_name].state_dict(), model_path)
        print(f"💾 บันทึก {model_name} เป็นไฟล์: {model_path}")

    def load_model(self, model_name):
        model_path = os.path.join(self.model_save_dir, f"{model_name}.pth")
        if os.path.exists(model_path):
            try:
                self.models[model_name].load_state_dict(torch.load(model_path, map_location=self.device))
                print(f"📂 โหลด {model_name} จากไฟล์: {model_path}")
                return True
            except Exception as e:
                print(f"❌ ไม่สามารถโหลด {model_name}: {e}")
        return False
        
    def model_exists(self, model_name):
        return os.path.exists(os.path.join(self.model_save_dir, f"{model_name}.pth"))

    def initialize_models(self):
        print("\n🤖 กำลังสร้าง Advanced AI Models...")
        self.models['CNN_Classifier'] = AdvancedCNN().to(self.device)
        self.models['Vision_Transformer'] = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224', num_labels=2, ignore_mismatched_sizes=True).to(self.device)
        self.models['AI_Detector'] = AIImageDetector().to(self.device)
        print("✅ สร้าง Models เสร็จสิ้น")
        
    def train_single_model(self, model_name, train_loader, num_epochs=15):
        model = self.models[model_name]
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5) # ปรับ learning rate
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        # 💡 PERFORMANCE: สร้าง GradScaler สำหรับ Mixed Precision
        scaler = torch.cuda.amp.GradScaler(enabled=(self.device.type == 'cuda'))

        model.train()
        print(f"\n🔄 กำลังเทรน {model_name} ({num_epochs} epochs)... (ใช้ Mixed Precision)")
        for epoch in range(num_epochs):
            total_loss, correct, total = 0, 0, 0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
            for images, labels in pbar:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad(set_to_none=True) # ประสิทธิภาพดีกว่า
                # 💡 PERFORMANCE: ใช้ autocast ของ AMP
                with torch.cuda.amp.autocast(enabled=(self.device.type == 'cuda')):
                    if model_name == 'Vision_Transformer':
                        outputs = model(pixel_values=images)
                        loss = nn.CrossEntropyLoss()(outputs.logits, labels)
                        predicted = torch.max(outputs.logits, 1)[1]
                    else:
                        outputs = model(images)
                        loss = nn.CrossEntropyLoss()(outputs, labels)
                        predicted = torch.max(outputs, 1)[1]
                # 💡 PERFORMANCE: ปรับ backward pass ให้ใช้ scaler
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                
                total_loss += loss.item()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                pbar.set_postfix({'Loss': f'{total_loss/(pbar.n+1):.4f}', 'Acc': f'{100.*correct/total:.2f}%'})
            scheduler.step()
        print(f"✅ เทรน {model_name} เสร็จสิ้น")
        self.save_model(model_name)

    def train_models(self, train_paths, train_labels):
        for model_name in self.models.keys():
            if self.model_exists(model_name):
                print(f"📂 พบโมเดล {model_name} ที่บันทึกไว้ - ข้ามการเทรน")
                self.load_model(model_name)
                continue
            
            if model_name == 'CNN_Classifier':
                loader = self.create_dataloaders(train_paths, train_labels, self.train_transform)
            elif model_name == 'AI_Detector':
                loader = self.create_dataloaders(train_paths, train_labels, self.detector_train_transform)
            else: # Vision_Transformer
                loader = self.create_dataloaders(train_paths, train_labels, self.train_transform) # ใช้ transform เดียวกันได้
            self.train_single_model(model_name, loader)

    def evaluate_model(self, model_name, test_paths, test_labels):
        print(f"\n📊 กำลังประเมิน {model_name}...")
        model = self.models[model_name]
        model.eval()
        
        # 💡 REFACTOR: เลือก transform สำหรับ test
        if model_name == 'AI_Detector':
            test_transform = self.detector_test_transform
        else:
            test_transform = self.test_transform
            
        test_loader = self.create_dataloaders(test_paths, test_labels, test_transform, shuffle=False)
        all_preds, all_probs, all_labels = [], [], []
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc=f"Evaluating {model_name}"):
                images, labels = images.to(self.device), labels.to(self.device)
                if model_name == 'Vision_Transformer':
                    logits = model(pixel_values=images).logits
                else:
                    logits = model(images)
                probs = torch.softmax(logits, dim=1)
                all_preds.extend(torch.max(logits, 1)[1].cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # คำนวณ Metrics และเก็บผล
        self.results[model_name] = self.calculate_metrics(all_labels, all_preds, all_probs)
        print(f"✅ ประเมิน {model_name} เสร็จสิ้น - Accuracy: {self.results[model_name]['accuracy']:.4f}")

    def calculate_metrics(self, y_true, y_pred, y_prob):
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average='binary')
        roc_auc = roc_auc_score(y_true, y_prob)
        mcc = matthews_corrcoef(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
        return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1,
                'roc_auc': roc_auc, 'mcc': mcc, 'confusion_matrix': cm}

    def display_results(self):
        print("\n" + "="*80)
        print("📊 สรุปผลการทดสอบ AI Models")
        print("="*80)
        results_df = pd.DataFrame(self.results).T.drop(columns=['confusion_matrix'])
        print(results_df.to_string())
        print("="*80)

        best_model = results_df['accuracy'].idxmax()
        plt.figure(figsize=(8, 6))
        sns.heatmap(self.results[best_model]['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                    xticklabels=['FAKE', 'REAL'], yticklabels=['FAKE', 'REAL'])
        plt.title(f'Confusion Matrix - {best_model} (Best Model)')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('confusion_matrix_best_model.png')
        plt.show()
        
    def run_complete_analysis(self):
        try:
            train_paths, train_labels = self.load_dataset(self.train_path)
            test_paths, test_labels = self.load_dataset(self.test_path, is_training=False)
            self.initialize_models()
            self.train_models(train_paths, train_labels)
            for model_name in self.models.keys():
                self.evaluate_model(model_name, test_paths, test_labels)
            self.display_results()
            print("\n🎉 การวิเคราะห์ Advanced AI เสร็จสิ้นสมบูรณ์!")
        except Exception as e:
            print(f"❌ เกิดข้อผิดพลาดร้ายแรง: {e}")
            import traceback
            traceback.print_exc()

def main():
    print("🎨 Advanced AI Image Classifier: Generated vs Real Image Detection")
    classifier = DeepImageClassifierAI(
        train_limit_per_class=None,
        batch_size=32,
        image_size=224
    )
    classifier.run_complete_analysis()
    print("\n🙏 ขอบคุณที่ใช้ Advanced AI Image Classifier!")

if __name__ == "__main__":
    main()