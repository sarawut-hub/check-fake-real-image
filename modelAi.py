# ========== Advanced AI Models สำหรับการตรวจจับภาพ Generated vs Real Image ==========
# โปรแกรมนี้ใช้ Deep Learning Models ที่ทันสมัย: CNN, Vision Transformers และ Specialized Detectors

# นำเข้า library ที่จำเป็นสำหรับ Deep Learning และการประมวลผลภาพ
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision import models
import timm
from transformers import ViTForImageClassification, ViTImageProcessor
from sklearn.metrics import (classification_report, confusion_matrix, 
                           accuracy_score, precision_recall_fscore_support,
                           roc_auc_score, matthews_corrcoef, roc_curve, 
                           precision_recall_curve, auc)
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ตรวจสอบว่ามี GPU หรือไม่
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  ใช้อุปกรณ์: {device}")

# ========== Custom Dataset Class สำหรับ PyTorch ==========
class ImageDataset(Dataset):
    """
    Dataset class สำหรับโหลดภาพและ labels สำหรับ PyTorch models
    """
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # โหลดภาพด้วย PIL
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        # ใช้ transform ถ้ามี
        if self.transform:
            image = self.transform(image)
        
        return image, label

# ========== CNN-based Classifier Architecture ==========
class AdvancedCNN(nn.Module):
    """
    CNN Architecture ที่ปรับแต่งสำหรับการตรวจจับภาพ AI/Generated
    ใช้ EfficientNet-B4 เป็น backbone พร้อม custom classifier head
    """
    def __init__(self, num_classes=2):
        super(AdvancedCNN, self).__init__()
        
        # ใช้ EfficientNet-B4 pre-trained เป็น backbone
        self.backbone = timm.create_model('efficientnet_b4', pretrained=True, num_classes=0)
        
        # Custom classifier head สำหรับ AI detection
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1792, 512),  # EfficientNet-B4 feature size = 1792
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(0.1),
            nn.Linear(128, num_classes)
        )
        
        # เพิ่ม attention mechanism
        self.attention = nn.MultiheadAttention(embed_dim=1792, num_heads=8, batch_first=True)
        
    def forward(self, x):
        # Extract features จาก backbone
        features = self.backbone(x)  # Shape: [batch_size, 1792]
        
        # Add attention (reshape สำหรับ attention)
        features_reshaped = features.unsqueeze(1)  # Shape: [batch_size, 1, 1792]
        attended_features, _ = self.attention(features_reshaped, features_reshaped, features_reshaped)
        attended_features = attended_features.squeeze(1)  # Shape: [batch_size, 1792]
        
        # Combine original และ attended features
        combined_features = features + attended_features
        
        # Classification
        output = self.classifier(combined_features)
        return output

# ========== Specialized AI Image Detector ==========
class AIImageDetector(nn.Module):
    """
    Specialized detector สำหรับการตรวจจับภาพที่สร้างด้วย AI
    ใช้ multiple scale features และ frequency domain analysis
    """
    def __init__(self, num_classes=2):
        super(AIImageDetector, self).__init__()
        
        # ResNet50 backbone สำหรับ spatial features
        resnet = models.resnet50(pretrained=True)
        self.spatial_backbone = nn.Sequential(*list(resnet.children())[:-2])  # Remove avgpool และ fc
        
        # Frequency domain analysis branch
        self.freq_conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # Multi-scale feature fusion
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fusion_fc = nn.Sequential(
            nn.Linear(2048 + 256, 1024),  # ResNet50 (2048) + Freq branch (256) = 2304
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
        
    def fft_features(self, x):
        """Extract frequency domain features"""
        # Convert to grayscale for FFT
        gray = torch.mean(x, dim=1, keepdim=True)
        
        # Apply FFT
        fft = torch.fft.fft2(gray)
        fft_shifted = torch.fft.fftshift(fft)
        magnitude = torch.abs(fft_shifted)
        
        # Log transform
        log_magnitude = torch.log(magnitude + 1e-8)
        
        # Expand to 3 channels for processing
        freq_features = log_magnitude.repeat(1, 3, 1, 1)
        
        return freq_features
        
    def forward(self, x):
        # Spatial features from ResNet50
        spatial_features = self.spatial_backbone(x)  # Shape: [batch_size, 2048, H, W]
        spatial_pooled = self.global_pool(spatial_features).flatten(1)  # Shape: [batch_size, 2048]
        
        # Frequency domain features
        freq_input = self.fft_features(x)
        freq_features = self.freq_conv(freq_input).flatten(1)  # Shape: [batch_size, 256]
        
        # Combine features - แก้ไขให้ใช้ spatial_pooled แทน spatial_features
        combined = torch.cat([spatial_pooled, freq_features], dim=1)  # Shape: [batch_size, 2304]
        
        # Final classification
        output = self.fusion_fc(combined)
        return output

class DeepImageClassifierAI:
    """
    คลาสหลักสำหรับการจำแนกภาพ Generated vs Real ด้วย Deep Learning
    ประกอบด้วย 3 models: CNN-based Classifier, Vision Transformer, และ Specialized AI Detector
    """
    
    def __init__(self, train_limit_per_class=None, batch_size=16, image_size=224):
        """
        กำหนดค่าเริ่มต้นของคลาส
        
        Args:
            train_limit_per_class (int): จำนวนภาพสูงสุดที่จะใช้ในการเทรนต่อ class (None = ใช้ทั้งหมด)
            batch_size (int): ขนาด batch สำหรับการเทรน
            image_size (int): ขนาดภาพที่จะ resize
        """
        print("🚀 กำลังเริ่มต้นระบบ Advanced AI Image Classifier...")
        self.train_limit_per_class = train_limit_per_class
        self.batch_size = batch_size
        self.image_size = image_size
        self.device = device
        
        self.models = {}  # เก็บ models ทั้ง 3 ตัว
        self.results = {}  # เก็บผลลัพธ์การทดสอบ
        
        # กำหนด path ของ folders
        self.train_path = "train"
        self.test_path = "test"
        
        # กำหนด transforms สำหรับแต่ละ model
        self.setup_transforms()
        
        print(f"✅ ตั้งค่าจำนวนภาพเทรนต่อ class: {train_limit_per_class if train_limit_per_class else 'ทั้งหมด'}")
        print(f"✅ Batch size: {batch_size}, Image size: {image_size}x{image_size}")
        print(f"✅ อุปกรณ์ที่ใช้: {self.device}")
        
        # กำหนดโฟลเดอร์สำหรับบันทึกโมเดล
        self.model_save_dir = "saved_models"
        os.makedirs(self.model_save_dir, exist_ok=True)
        
        # กำหนดโฟลเดอร์สำหรับบันทึกโมเดล
        self.model_save_dir = "saved_models"
        os.makedirs(self.model_save_dir, exist_ok=True)
    
    def setup_transforms(self):
        """
        กำหนด image transforms สำหรับแต่ละ model
        """
        # Transforms สำหรับ CNN models
        self.cnn_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Transforms สำหรับ Vision Transformer
        self.vit_processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
        
        # Transforms สำหรับ AI Detector (เน้น frequency domain)
        self.detector_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            # ไม่ normalize เพื่อให้ frequency analysis ทำงานได้ดี
        ])
    
    def load_dataset(self, folder_path, is_training=True):
        """
        โหลดข้อมูลภาพสำหรับ Deep Learning models
        
        Args:
            folder_path (str): path ของโฟลเดอร์ที่มีภาพ
            is_training (bool): True ถ้าเป็นข้อมูลเทรน, False ถ้าเป็นข้อมูลทดสอบ
            
        Returns:
            tuple: (image_paths, labels)
        """
        print(f"\n📂 กำลังโหลดข้อมูลจาก: {folder_path}")
        
        image_paths = []
        labels = []
        
        # ตรวจสอบโฟลเดอร์ FAKE และ REAL
        fake_path = os.path.join(folder_path, "FAKE")
        real_path = os.path.join(folder_path, "REAL")
        
        if not os.path.exists(fake_path) or not os.path.exists(real_path):
            raise Exception(f"❌ ไม่พบโฟลเดอร์ FAKE หรือ REAL ใน {folder_path}")
        
        # ประมวลผลภาพ FAKE (label = 0)
        fake_files = [f for f in os.listdir(fake_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # จำกัดจำนวนภาพถ้าเป็นการเทรนและมีการกำหนดขีดจำกัด
        if is_training and self.train_limit_per_class:
            fake_files = fake_files[:self.train_limit_per_class]
        
        print(f"🔍 โหลดภาพ FAKE: {len(fake_files)} ภาพ")
        
        for filename in fake_files:
            file_path = os.path.join(fake_path, filename)
            image_paths.append(file_path)
            labels.append(0)  # FAKE = 0
        
        # ประมวลผลภาพ REAL (label = 1)
        real_files = [f for f in os.listdir(real_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # จำกัดจำนวนภาพถ้าเป็นการเทรนและมีการกำหนดขีดจำกัด
        if is_training and self.train_limit_per_class:
            real_files = real_files[:self.train_limit_per_class]
        
        print(f"🔍 โหลดภาพ REAL: {len(real_files)} ภาพ")
        
        for filename in real_files:
            file_path = os.path.join(real_path, filename)
            image_paths.append(file_path)
            labels.append(1)  # REAL = 1
        
        print(f"✅ โหลดข้อมูลเสร็จสิ้น: {len(image_paths)} ภาพ (FAKE: {sum(1 for l in labels if l == 0)}, REAL: {sum(1 for l in labels if l == 1)})")
        
        return image_paths, labels
    
    def create_dataloaders(self, image_paths, labels, transform, shuffle=True):
        """
        สร้าง DataLoader สำหรับ PyTorch models
        
        Args:
            image_paths: รายการ path ของภาพ
            labels: รายการ labels
            transform: image transforms
            shuffle: สุ่มลำดับข้อมูลหรือไม่
            
        Returns:
            DataLoader: PyTorch DataLoader
        """
        dataset = ImageDataset(image_paths, labels, transform)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=0)
        return dataloader
    
    def save_model(self, model_name):
        """
        บันทึกโมเดลลงไฟล์
        
        Args:
            model_name (str): ชื่อ model ที่จะบันทึก
        """
        if model_name in self.models:
            model_path = os.path.join(self.model_save_dir, f"{model_name}.pth")
            torch.save({
                'model_state_dict': self.models[model_name].state_dict(),
                'optimizer_state_dict': self.optimizers[model_name].state_dict(),
                'scheduler_state_dict': self.schedulers[model_name].state_dict(),
            }, model_path)
            print(f"💾 บันทึก {model_name} เป็นไฟล์: {model_path}")
    
    def load_model(self, model_name):
        """
        โหลดโมเดลจากไฟล์
        
        Args:
            model_name (str): ชื่อ model ที่จะโหลด
            
        Returns:
            bool: True ถ้าโหลดสำเร็จ, False ถ้าไม่สำเร็จ
        """
        model_path = os.path.join(self.model_save_dir, f"{model_name}.pth")
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                self.models[model_name].load_state_dict(checkpoint['model_state_dict'])
                self.optimizers[model_name].load_state_dict(checkpoint['optimizer_state_dict'])
                self.schedulers[model_name].load_state_dict(checkpoint['scheduler_state_dict'])
                print(f"📂 โหลด {model_name} จากไฟล์: {model_path}")
                return True
            except Exception as e:
                print(f"❌ ไม่สามารถโหลด {model_name}: {str(e)}")
                return False
        return False
    
    def model_exists(self, model_name):
        """
        ตรวจสอบว่ามีไฟล์โมเดลอยู่หรือไม่
        
        Args:
            model_name (str): ชื่อ model
            
        Returns:
            bool: True ถ้ามีไฟล์โมเดล, False ถ้าไม่มี
        """
        model_path = os.path.join(self.model_save_dir, f"{model_name}.pth")
        return os.path.exists(model_path)
    
    def clear_saved_models(self):
        """
        ลบโมเดลที่บันทึกไว้ทั้งหมด
        """
        import glob
        model_files = glob.glob(os.path.join(self.model_save_dir, "*.pth"))
        for file in model_files:
            os.remove(file)
            print(f"🗑️  ลบไฟล์: {file}")
        print(f"✅ ลบโมเดลที่บันทึกไว้ทั้งหมดแล้ว")
    
    def save_model(self, model_name):
        """
        บันทึกโมเดลลงไฟล์
        
        Args:
            model_name (str): ชื่อ model ที่จะบันทึก
        """
        if model_name in self.models:
            model_path = os.path.join(self.model_save_dir, f"{model_name}.pth")
            torch.save({
                'model_state_dict': self.models[model_name].state_dict(),
                'optimizer_state_dict': self.optimizers[model_name].state_dict(),
                'scheduler_state_dict': self.schedulers[model_name].state_dict(),
            }, model_path)
            print(f"💾 บันทึก {model_name} เป็นไฟล์: {model_path}")
    
    def load_model(self, model_name):
        """
        โหลดโมเดลจากไฟล์
        
        Args:
            model_name (str): ชื่อ model ที่จะโหลด
            
        Returns:
            bool: True ถ้าโหลดสำเร็จ, False ถ้าไม่สำเร็จ
        """
        model_path = os.path.join(self.model_save_dir, f"{model_name}.pth")
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                self.models[model_name].load_state_dict(checkpoint['model_state_dict'])
                self.optimizers[model_name].load_state_dict(checkpoint['optimizer_state_dict'])
                self.schedulers[model_name].load_state_dict(checkpoint['scheduler_state_dict'])
                print(f"📂 โหลด {model_name} จากไฟล์: {model_path}")
                return True
            except Exception as e:
                print(f"❌ ไม่สามารถโหลด {model_name}: {str(e)}")
                return False
        return False
    
    def model_exists(self, model_name):
        """
        ตรวจสอบว่ามีไฟล์โมเดลอยู่หรือไม่
        
        Args:
            model_name (str): ชื่อ model
            
        Returns:
            bool: True ถ้ามีไฟล์โมเดล, False ถ้าไม่มี
        """
        model_path = os.path.join(self.model_save_dir, f"{model_name}.pth")
        return os.path.exists(model_path)
    
    def initialize_models(self):
        """
        สร้างและกำหนดค่าเริ่มต้นสำหรับ Deep Learning models ทั้ง 3 ตัว
        """
        print("\n🤖 กำลังสร้าง Advanced AI Models...")
        
        # Model 1: Advanced CNN (EfficientNet-B4 + Attention)
        print("🔄 กำลังสร้าง CNN-based Classifier...")
        self.models['CNN_Classifier'] = AdvancedCNN(num_classes=2).to(self.device)
        
        # Model 2: Vision Transformer (ViT)
        print("🔄 กำลังสร้าง Vision Transformer...")
        self.models['Vision_Transformer'] = ViTForImageClassification.from_pretrained(
            'google/vit-base-patch16-224',
            num_labels=2,
            ignore_mismatched_sizes=True
        ).to(self.device)
        
        # Model 3: Specialized AI Image Detector
        print("🔄 กำลังสร้าง AI Image Detector...")
        self.models['AI_Detector'] = AIImageDetector(num_classes=2).to(self.device)
        
        # สร้าง optimizers และ loss functions
        self.optimizers = {}
        self.schedulers = {}
        self.loss_fn = nn.CrossEntropyLoss()
        
        for model_name, model in self.models.items():
            # ใช้ AdamW optimizer สำหรับทุก model
            self.optimizers[model_name] = torch.optim.AdamW(
                model.parameters(), 
                lr=1e-4, 
                weight_decay=0.01
            )
            
            # ใช้ CosineAnnealingLR scheduler
            self.schedulers[model_name] = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizers[model_name], 
                T_max=50
            )
        
        print("✅ สร้าง Advanced AI Models เสร็จสิ้น:")
        print("   1. CNN-based Classifier (EfficientNet-B4 + Attention)")
        print("   2. Vision Transformer (ViT-Base-Patch16)")
        print("   3. Specialized AI Image Detector (ResNet50 + Frequency Domain)")

    def train_single_model(self, model_name, train_loader, num_epochs=15):  # ลดจาก 20 เป็น 15 epochs
        """
        เทรน model เดี่ยว
        
        Args:
            model_name (str): ชื่อ model
            train_loader: DataLoader สำหรับข้อมูลเทรน
            num_epochs (int): จำนวน epochs
        """
        model = self.models[model_name]
        optimizer = self.optimizers[model_name]
        scheduler = self.schedulers[model_name]
        
        model.train()
        print(f"\n🔄 กำลังเทรน {model_name} ({num_epochs} epochs)...")
        
        for epoch in range(num_epochs):
            total_loss = 0
            correct = 0
            total = 0
            
            # Progress bar สำหรับแต่ละ epoch
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
            
            for batch_idx, (images, labels) in enumerate(pbar):
                images, labels = images.to(self.device), labels.to(self.device)
                
                # Forward pass
                optimizer.zero_grad()
                
                # ปรับ input สำหรับ Vision Transformer
                if model_name == 'Vision_Transformer':
                    # ViT ต้องการ pixel_values แทน tensor ธรรมดา
                    outputs = model(pixel_values=images)
                    loss = self.loss_fn(outputs.logits, labels)
                    _, predicted = torch.max(outputs.logits.data, 1)
                else:
                    outputs = model(images)
                    loss = self.loss_fn(outputs, labels)
                    _, predicted = torch.max(outputs.data, 1)
                
                # Backward pass และ optimization
                loss.backward()
                optimizer.step()
                
                # คำนวณสถิติ
                total_loss += loss.item()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # อัปเดต progress bar
                accuracy = 100. * correct / total
                pbar.set_postfix({
                    'Loss': f'{total_loss/(batch_idx+1):.4f}',
                    'Acc': f'{accuracy:.2f}%'
                })
            
            # อัปเดต learning rate scheduler
            scheduler.step()
            
            # แสดงผลลัพธ์ของ epoch
            epoch_loss = total_loss / len(train_loader)
            epoch_acc = 100. * correct / total
            print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")
        
        print(f"✅ เทรน {model_name} เสร็จสิ้น")
        
        # บันทึกโมเดลหลังเทรนเสร็จ
        self.save_model(model_name)
    
    def train_models(self, train_image_paths, train_labels):
        """
        เทรน Deep Learning models ทั้ง 3 ตัว
        
        Args:
            train_image_paths: รายการ path ของภาพเทรน
            train_labels: labels สำหรับเทรน
        """
        print(f"\n🎯 กำลังเทรน Models ด้วยข้อมูล {len(train_image_paths)} ตัวอย่าง...")
        
        # เทรน CNN Classifier
        print("\n📊 เทรน CNN-based Classifier...")
        if self.model_exists('CNN_Classifier'):
            print("📂 พบโมเดล CNN_Classifier ที่บันทึกไว้ - ข้ามการเทรน")
            self.load_model('CNN_Classifier')
        else:
            cnn_loader = self.create_dataloaders(train_image_paths, train_labels, self.cnn_transform)
            self.train_single_model('CNN_Classifier', cnn_loader, num_epochs=15)  # ลดเป็น 8 epochs
        
        # เทรน Vision Transformer
        print("\n🔍 เทรน Vision Transformer...")
        if self.model_exists('Vision_Transformer'):
            print("📂 พบโมเดล Vision_Transformer ที่บันทึกไว้ - ข้ามการเทรน")
            self.load_model('Vision_Transformer')
        else:
            # สำหรับ ViT ใช้ transform พิเศษ
            vit_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ])
            vit_loader = self.create_dataloaders(train_image_paths, train_labels, vit_transform)
            self.train_single_model('Vision_Transformer', vit_loader, num_epochs=15)  # ลดเป็น 8 epochs
        
        # เทรน AI Image Detector
        print("\n🎭 เทรน Specialized AI Detector...")
        if self.model_exists('AI_Detector'):
            print("📂 พบโมเดล AI_Detector ที่บันทึกไว้ - ข้ามการเทรน")
            self.load_model('AI_Detector')
        else:
            detector_loader = self.create_dataloaders(train_image_paths, train_labels, self.detector_transform)
            self.train_single_model('AI_Detector', detector_loader, num_epochs=15)  # ลดเป็น 8 epochs
        
        print("\n🎉 เทรนทุก Models เสร็จสิ้นแล้ว!")
    
    def evaluate_model(self, model_name, test_image_paths, test_labels):
        """
        ประเมินประสิทธิภาพของ deep learning model
        
        Args:
            model_name (str): ชื่อ model
            test_image_paths: รายการ path ของภาพทดสอบ
            test_labels: labels จริงสำหรับทดสอบ
            
        Returns:
            dict: ผลลัพธ์การประเมิน
        """
        print(f"\n📊 กำลังประเมิน {model_name}...")
        
        model = self.models[model_name]
        model.eval()
        
        # เลือก transform ที่เหมาะสมสำหรับ model
        if model_name == 'CNN_Classifier':
            test_transform = self.cnn_transform
        elif model_name == 'Vision_Transformer':
            test_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ])
        else:  # AI_Detector
            test_transform = self.detector_transform
        
        # สร้าง test dataloader
        test_loader = self.create_dataloaders(test_image_paths, test_labels, test_transform, shuffle=False)
        
        all_predictions = []
        all_probabilities = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc=f"Evaluating {model_name}"):
                images, labels = images.to(self.device), labels.to(self.device)
                
                # Forward pass
                if model_name == 'Vision_Transformer':
                    outputs = model(pixel_values=images)
                    logits = outputs.logits
                else:
                    logits = model(images)
                
                # คำนวณ probabilities และ predictions
                probabilities = torch.softmax(logits, dim=1)
                _, predictions = torch.max(logits, 1)
                
                # เก็บผลลัพธ์
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities[:, 1].cpu().numpy())  # Prob สำหรับ class 1 (REAL)
                all_labels.extend(labels.cpu().numpy())
        
        # แปลงเป็น numpy arrays
        y_pred = np.array(all_predictions)
        y_pred_proba = np.array(all_probabilities)
        y_test = np.array(all_labels)
        
        # คำนวณ metrics ทั้งหมด
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(y_test, y_pred, average=None)
        
        # คำนวณ metrics สำหรับแต่ละ class
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        
        # True Positive Rate (Sensitivity/Recall) และ False Positive Rate
        tp_rate_fake = tn / (tn + fp) if (tn + fp) > 0 else 0  # TPR สำหรับ FAKE class
        fp_rate_fake = fp / (fp + tn) if (fp + tn) > 0 else 0  # FPR สำหรับ FAKE class
        tp_rate_real = tp / (tp + fn) if (tp + fn) > 0 else 0  # TPR สำหรับ REAL class
        fp_rate_real = fn / (fn + tp) if (fn + tp) > 0 else 0  # FPR สำหรับ REAL class
        
        # Matthews Correlation Coefficient
        mcc = matthews_corrcoef(y_test, y_pred)
        
        # ROC AUC
        try:
            roc_auc = roc_auc_score(y_test, y_pred_proba)
        except:
            roc_auc = 0.5
        
        # Precision-Recall AUC
        try:
            precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
            pr_auc = auc(recall_curve, precision_curve)
        except:
            pr_auc = 0.5
        
        # สร้าง results dictionary
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision_fake': precision[0] if len(precision) > 0 else 0,
            'precision_real': precision[1] if len(precision) > 1 else 0,
            'recall_fake': recall[0] if len(recall) > 0 else 0, 
            'recall_real': recall[1] if len(recall) > 1 else 0,
            'f1_fake': f1[0] if len(f1) > 0 else 0,
            'f1_real': f1[1] if len(f1) > 1 else 0,
            'tp_rate_fake': tp_rate_fake,
            'fp_rate_fake': fp_rate_fake,
            'tp_rate_real': tp_rate_real,
            'fp_rate_real': fp_rate_real,
            'mcc': mcc,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'support_fake': support[0] if len(support) > 0 else 0,
            'support_real': support[1] if len(support) > 1 else 0
        }
        
        print(f"✅ ประเมิน {model_name} เสร็จสิ้น - Accuracy: {accuracy:.4f}")
        
        return results
    
    def create_detailed_results_table(self):
        """
        สร้างตารางผลลัพธ์แบบละเอียดตามรูปแบบ Weka
        """
        print("\n📋 กำลังสร้างตารางผลลัพธ์แบบละเอียด...")
        
        # สร้าง DataFrame สำหรับผลลัพธ์
        detailed_results = []
        
        for model_name, result in self.results.items():
            # ข้อมูลสำหรับ FAKE class
            detailed_results.append({
                'Model': model_name,
                'TP Rate': f"{result['tp_rate_fake']:.3f}",
                'FP Rate': f"{result['fp_rate_fake']:.3f}",
                'Precision': f"{result['precision_fake']:.3f}",
                'Recall': f"{result['recall_fake']:.3f}",
                'F-Measure': f"{result['f1_fake']:.3f}",
                'MCC': f"{result['mcc']:.3f}",
                'ROC Area': f"{result['roc_auc']:.3f}",
                'PRC Area': f"{result['pr_auc']:.3f}",
                'Class': 'FAKE'
            })
            
            # ข้อมูลสำหรับ REAL class
            detailed_results.append({
                'Model': model_name,
                'TP Rate': f"{result['tp_rate_real']:.3f}",
                'FP Rate': f"{result['fp_rate_real']:.3f}",
                'Precision': f"{result['precision_real']:.3f}",
                'Recall': f"{result['recall_real']:.3f}",
                'F-Measure': f"{result['f1_real']:.3f}",
                'MCC': f"{result['mcc']:.3f}",
                'ROC Area': f"{result['roc_auc']:.3f}",
                'PRC Area': f"{result['pr_auc']:.3f}",
                'Class': 'REAL'
            })
        
        # สร้าง DataFrame และแสดงผล
        df_results = pd.DataFrame(detailed_results)
        
        print("\n" + "="*100)
        print("📊 ผลลัพธ์การทดสอบ AI Models (รูปแบบ Weka)")
        print("="*100)
        print(df_results.to_string(index=False))
        print("="*100)
        
        return df_results
    
    def plot_results(self):
        """
        สร้างกราฟแสดงผลลัพธ์การเปรียบเทียบ models
        """
        print("\n📈 กำลังสร้างกราฟผลลัพธ์...")
        
        # เตรียมข้อมูลสำหรับกราฟ
        model_names = list(self.results.keys())
        accuracies = [self.results[name]['accuracy'] for name in model_names]
        roc_aucs = [self.results[name]['roc_auc'] for name in model_names]
        pr_aucs = [self.results[name]['pr_auc'] for name in model_names]
        mccs = [self.results[name]['mcc'] for name in model_names]
        
        # สร้าง figure ขนาดใหญ่เพื่อไม่ให้ตัวหนังสือทับกัน
        plt.figure(figsize=(20, 15))
        
        # กราฟที่ 1: Accuracy Comparison
        plt.subplot(2, 3, 1)
        bars1 = plt.bar(model_names, accuracies, color=['skyblue', 'lightgreen', 'salmon'], alpha=0.8)
        plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold', pad=20)
        plt.ylabel('Accuracy', fontsize=12)
        plt.xlabel('Models', fontsize=12)
        plt.ylim(0, 1)
        
        # เพิ่มค่าบนแท่งกราฟ
        for bar, acc in zip(bars1, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        plt.xticks(rotation=15, fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # กราฟที่ 2: ROC AUC Comparison
        plt.subplot(2, 3, 2)
        bars2 = plt.bar(model_names, roc_aucs, color=['gold', 'lightcoral', 'lightblue'], alpha=0.8)
        plt.title('ROC AUC Comparison', fontsize=14, fontweight='bold', pad=20)
        plt.ylabel('ROC AUC', fontsize=12)
        plt.xlabel('Models', fontsize=12)
        plt.ylim(0, 1)
        
        # เพิ่มค่าบนแท่งกราฟ
        for bar, auc in zip(bars2, roc_aucs):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{auc:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        plt.xticks(rotation=15, fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # กราฟที่ 3: Precision-Recall AUC Comparison
        plt.subplot(2, 3, 3)
        bars3 = plt.bar(model_names, pr_aucs, color=['mediumpurple', 'orange', 'lightsteelblue'], alpha=0.8)
        plt.title('Precision-Recall AUC', fontsize=14, fontweight='bold', pad=20)
        plt.ylabel('PR AUC', fontsize=12)
        plt.xlabel('Models', fontsize=12)
        plt.ylim(0, 1)
        
        # เพิ่มค่าบนแท่งกราฟ
        for bar, pr_auc in zip(bars3, pr_aucs):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{pr_auc:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        plt.xticks(rotation=15, fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        
        # กราฟที่ 4: Matthews Correlation Coefficient
        plt.subplot(2, 3, 4)
        bars4 = plt.bar(model_names, mccs, color=['darkorange', 'mediumseagreen', 'mediumpurple'], alpha=0.8)
        plt.title('Matthews Correlation Coefficient', fontsize=14, fontweight='bold', pad=20)
        plt.ylabel('MCC', fontsize=12)
        plt.xlabel('Models', fontsize=12)
        plt.ylim(-1, 1)
        
        # เพิ่มค่าบนแท่งกราห
        for bar, mcc in zip(bars4, mccs):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, height + (0.05 if height >= 0 else -0.1), 
                    f'{mcc:.3f}', ha='center', va='bottom' if height >= 0 else 'top', 
                    fontweight='bold', fontsize=10)
        
        plt.xticks(rotation=15, fontsize=10)
        plt.grid(axis='y', alpha=0.3)
        plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        
        # กราฟที่ 5: Confusion Matrix สำหรับ model ที่ดีที่สุด
        best_model = max(self.results.keys(), key=lambda x: self.results[x]['accuracy'])
        plt.subplot(2, 3, 5)
        
        cm = self.results[best_model]['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['FAKE', 'REAL'], yticklabels=['FAKE', 'REAL'],
                   cbar_kws={'label': 'Count'})
        plt.title(f'Confusion Matrix - {best_model}\n(Best Model)', fontsize=14, fontweight='bold', pad=20)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        
        # กราฟที่ 6: Overall Performance Radar Chart
        plt.subplot(2, 3, 6)
        
        # สร้าง radar chart
        metrics = ['Accuracy', 'ROC AUC', 'PR AUC', 'MCC']
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # ปิด circle
        
        ax = plt.subplot(2, 3, 6, projection='polar')
        
        colors = ['skyblue', 'lightgreen', 'salmon']
        for i, model_name in enumerate(model_names):
            values = [
                self.results[model_name]['accuracy'],
                self.results[model_name]['roc_auc'], 
                self.results[model_name]['pr_auc'],
                (self.results[model_name]['mcc'] + 1) / 2  # normalize MCC to 0-1
            ]
            values += values[:1]  # ปิด circle
            
            ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[i], alpha=0.8)
            ax.fill(angles, values, alpha=0.1, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_title('Overall Performance Comparison', fontsize=14, fontweight='bold', pad=30)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # ปรับ layout ให้ไม่ทับกัน
        plt.tight_layout(pad=3.0)
        
        # บันทึกภาพผลลัพธ์
        plt.savefig('ai_model_results.png', dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        print("💾 บันทึกกราฟผลลัพธ์เป็นไฟล์ 'ai_model_results.png'")
        
        plt.show()
    
    def find_best_model(self):
        """
        หา model ที่ดีที่สุดตามเกณฑ์ต่างๆ
        """
        print("\n🏆 กำลังหา Model ที่ดีที่สุด...")
        
        # หา model ที่มี accuracy สูงสุด
        best_accuracy_model = max(self.results.keys(), key=lambda x: self.results[x]['accuracy'])
        best_accuracy = self.results[best_accuracy_model]['accuracy']
        
        # หา model ที่มี ROC AUC สูงสุด
        best_roc_model = max(self.results.keys(), key=lambda x: self.results[x]['roc_auc'])
        best_roc = self.results[best_roc_model]['roc_auc']
        
        # หา model ที่มี MCC สูงสุด
        best_mcc_model = max(self.results.keys(), key=lambda x: self.results[x]['mcc'])
        best_mcc = self.results[best_mcc_model]['mcc']
        
        print(f"\n🥇 Model ที่ดีที่สุดตามเกณฑ์ต่างๆ:")
        print(f"   📊 Accuracy สูงสุด: {best_accuracy_model} ({best_accuracy:.4f})")
        print(f"   📈 ROC AUC สูงสุด: {best_roc_model} ({best_roc:.4f})")
        print(f"   🎯 MCC สูงสุด: {best_mcc_model} ({best_mcc:.4f})")
        
        # ตรวจสอบว่ามี model ไหนที่มี accuracy ≥ 99%
        high_accuracy_models = [name for name, result in self.results.items() if result['accuracy'] >= 0.99]
        
        if high_accuracy_models:
            print(f"\n🎉 Models ที่มี Accuracy ≥ 99%:")
            for model in high_accuracy_models:
                acc = self.results[model]['accuracy']
                print(f"   ✅ {model}: {acc:.4f} ({acc*100:.2f}%)")
        else:
            print(f"\n⚠️  ไม่มี Model ใดที่มี Accuracy ถึง 99%")
            print(f"    Model ที่ดีที่สุดคือ {best_accuracy_model} ด้วย Accuracy {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
        
        return best_accuracy_model
    
    def run_complete_analysis(self):
        """
        รันการวิเคราะห์ทั้งหมดด้วย Deep Learning
        """
        print("🚀 เริ่มต้นการวิเคราะห์ Advanced AI สำหรับการตรวจจับภาพ AI")
        print("="*80)
        
        try:
            # 1. โหลดข้อมูลเทรน
            print("\n📁 STEP 1: โหลดข้อมูลเทรน")
            train_paths, train_labels = self.load_dataset(self.train_path, is_training=True)
            
            # 2. โหลดข้อมูลทดสอบ
            print("\n📁 STEP 2: โหลดข้อมูลทดสอบ")
            test_paths, test_labels = self.load_dataset(self.test_path, is_training=False)
            
            # 3. สร้าง Deep Learning models
            print("\n🤖 STEP 3: สร้าง Advanced AI Models")
            self.initialize_models()
            
            # 4. เทรน models
            print("\n🎯 STEP 4: เทรน Deep Learning Models")
            self.train_models(train_paths, train_labels)
            
            # 5. ทดสอบและประเมิน models
            print("\n📊 STEP 5: ทดสอบและประเมิน Models")
            for model_name in self.models.keys():
                self.results[model_name] = self.evaluate_model(model_name, test_paths, test_labels)
            
            # 6. สร้างตารางผลลัพธ์
            print("\n📋 STEP 6: สร้างตารางผลลัพธ์")
            results_table = self.create_detailed_results_table()
            
            # 7. หา model ที่ดีที่สุด
            print("\n🏆 STEP 7: หา Model ที่ดีที่สุด")
            best_model = self.find_best_model()
            
            # 8. สร้างกราฟผลลัพธ์
            print("\n📈 STEP 8: สร้างกราฟผลลัพธ์")
            self.plot_results()
            
            print("\n🎉 การวิเคราะห์ Advanced AI เสร็จสิ้นสมบูรณ์!")
            print("="*80)
            
            return results_table, best_model
            
        except Exception as e:
            print(f"❌ เกิดข้อผิดพลาด: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, None

def main():
    """
    ฟังก์ชันหลักสำหรับรันโปรแกรม
    """
    print("🎨 Advanced AI Image Classifier: Generated vs Real Image Detection")
    print("="*70)
    
    # กำหนดจำนวนภาพที่จะใช้ในการเทรน (None = ใช้ทั้งหมด)
    # สามารถปรับเปลี่ยนค่านี้ได้ตามต้องการ
    TRAIN_LIMIT_PER_CLASS = 1000  # ลดจาก 500 เป็น 200 เพื่อเร่งความเร็ว
    BATCH_SIZE = 32  # เพิ่มขึ้นเล็กน้อยเพื่อประสิทธิภาพที่ดีขึ้น
    IMAGE_SIZE = 224  # ขนาดภาพมาตรฐาน
    
    print(f"⚙️  การตั้งค่า:")
    print(f"   📊 จำนวนภาพเทรนต่อ class: {'ทั้งหมด' if TRAIN_LIMIT_PER_CLASS is None else TRAIN_LIMIT_PER_CLASS}")
    print(f"   📂 โฟลเดอร์เทรน: train/")
    print(f"   📂 โฟลเดอร์ทดสอบ: test/")
    print(f"   🤖 Models: CNN-based, Vision Transformer, AI Detector")
    print(f"   🎦 Batch Size: {BATCH_SIZE}, Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"   💾 โมเดลจะถูกบันทึกใน: saved_models/")
    print(f"   🔄 หากมีโมเดลที่บันทึกไว้จะข้ามการเทรน")
    
    # สร้าง Advanced AI classifier
    classifier = DeepImageClassifierAI(
        train_limit_per_class=TRAIN_LIMIT_PER_CLASS,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE
    )
    
    # รันการวิเคราะห์ทั้งหมด
    results_table, best_model = classifier.run_complete_analysis()
    
    if results_table is not None:
        print(f"\n🏆 สรุปผลลัพธ์:")
        print(f"   ✅ Model ที่ดีที่สุด: {best_model}")
        print(f"   📊 ตารางผลลัพธ์: พร้อมแสดงแล้ว")
        print(f"   📈 กราฟผลลัพธ์: บันทึกเป็น 'ai_model_results.png'")
        print(f"   🎯 Deep Learning Models: 3 ตัว")
        
        # แสดงข้อมูลสถิติการทดสอบ
        if best_model and best_model in classifier.results:
            fake_images = classifier.results[best_model]['support_fake']
            real_images = classifier.results[best_model]['support_real']
            total_test_images = fake_images + real_images
            
            print(f"\n📸 สถิติข้อมูลทดสอบ:")
            print(f"   🖼️  ภาพทั้งหมด: {total_test_images}")
            print(f"   🎭 ภาพ FAKE: {fake_images}")
            print(f"   📷 ภาพ REAL: {real_images}")
    
    print("\n" + "="*70)
    print("🙏 ขอบคุณที่ใช้ Advanced AI Image Classifier!")

if __name__ == "__main__":
    main()
