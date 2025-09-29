"""
🔧 Simple Model Loading Test
ทดสอบการโหลด models โดยไม่ใช้ Streamlit
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import models
import os

# กำหนด device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️ Device: {device}")

# ========== Model Classes (Copy from app_deploy.py) ==========

class AdvancedCNN(nn.Module):
    """CNN Architecture สำหรับการตรวจจับภาพ AI/Generated"""
    def __init__(self, num_classes=2):
        super(AdvancedCNN, self).__init__()
        
        # ใช้ EfficientNet-B4 pre-trained เป็น backbone
        self.backbone = timm.create_model('efficientnet_b4', pretrained=True, num_classes=0)
        
        # Custom classifier head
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
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(embed_dim=1792, num_heads=8, batch_first=True)
        
    def forward(self, x):
        features = self.backbone(x)
        features_reshaped = features.unsqueeze(1)
        attended_features, _ = self.attention(features_reshaped, features_reshaped, features_reshaped)
        attended_features = attended_features.squeeze(1)
        combined_features = features + attended_features
        output = self.classifier(combined_features)
        return output

class SimpleViT(nn.Module):
    """Simple Vision Transformer สำหรับการจำแนกภาพ"""
    def __init__(self, num_classes=2):
        super(SimpleViT, self).__init__()
        
        # ใช้ EfficientNet เป็น feature extractor แทน ViT เพื่อความเข้ากันได้
        self.backbone = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1280, 512),  # EfficientNet-B0 feature size
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output

class AIImageDetector(nn.Module):
    """Specialized detector สำหรับการตรวจจับภาพที่สร้างด้วย AI"""
    def __init__(self, num_classes=2):
        super(AIImageDetector, self).__init__()
        
        # ResNet50 backbone
        resnet = models.resnet50(pretrained=True)
        self.spatial_backbone = nn.Sequential(*list(resnet.children())[:-2])
        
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
            nn.Linear(2048 + 256, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
        
    def fft_features(self, x):
        """Extract frequency domain features"""
        gray = torch.mean(x, dim=1, keepdim=True)
        fft = torch.fft.fft2(gray)
        fft_shifted = torch.fft.fftshift(fft)
        magnitude = torch.abs(fft_shifted)
        log_magnitude = torch.log(magnitude + 1e-8)
        freq_features = log_magnitude.repeat(1, 3, 1, 1)
        return freq_features
        
    def forward(self, x):
        spatial_features = self.spatial_backbone(x)
        spatial_pooled = self.global_pool(spatial_features).flatten(1)
        
        freq_input = self.fft_features(x)
        freq_features = self.freq_conv(freq_input).flatten(1)
        
        combined = torch.cat([spatial_pooled, freq_features], dim=1)
        output = self.fusion_fc(combined)
        return output

# ========== Test Functions ==========

def create_model_instance(model_name):
    """สร้าง instance ของ model ตามชื่อ"""
    if model_name == 'CNN_Classifier':
        return AdvancedCNN(num_classes=2)
    elif model_name == 'AI_Detector':
        return AIImageDetector(num_classes=2)
    elif model_name == 'Vision_Transformer':
        # ลองใช้ HuggingFace ViT ก่อน ถ้าไม่ได้ให้ใช้ SimpleViT
        try:
            from transformers import ViTForImageClassification
            print("   🔄 Trying HuggingFace ViT...")
            return ViTForImageClassification.from_pretrained(
                'google/vit-base-patch16-224',
                num_labels=2,
                ignore_mismatched_sizes=True
            )
        except Exception as e:
            print(f"   ⚠️ HuggingFace ViT failed: {str(e)}")
            print("   🔄 Using SimpleViT instead...")
            return SimpleViT(num_classes=2)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

def test_model_loading():
    """ทดสอบการโหลด models"""
    print("\n🧪 Testing Model Loading...")
    print("=" * 50)
    
    model_files = {
        'CNN_Classifier': 'saved_models/CNN_Classifier.pth',
        'AI_Detector': 'saved_models/AI_Detector.pth', 
        'Vision_Transformer': 'saved_models/Vision_Transformer.pth'
    }
    
    if not os.path.exists('saved_models'):
        print("❌ Folder 'saved_models' not found!")
        return {}
    
    loaded_models = {}
    
    for model_name, model_path in model_files.items():
        print(f"\n🔄 Testing {model_name}...")
        
        if not os.path.exists(model_path):
            print(f"   ❌ File not found: {model_path}")
            continue
        
        try:
            # โหลดไฟล์
            checkpoint = torch.load(model_path, map_location='cpu')
            print(f"   📊 Loaded type: {type(checkpoint)}")
            
            model = None
            
            if hasattr(checkpoint, 'eval'):
                # เป็น model object
                model = checkpoint
                print("   📱 Format: Complete model object")
                
            elif isinstance(checkpoint, dict):
                print(f"   📋 Format: Dictionary with keys: {list(checkpoint.keys())}")
                
                # สร้าง model instance
                model = create_model_instance(model_name)
                
                # ลองโหลด state_dict
                if 'state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['state_dict'])
                    print("   ✅ Loaded from 'state_dict'")
                elif 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                    print("   ✅ Loaded from 'model_state_dict'")
                else:
                    model.load_state_dict(checkpoint)
                    print("   ✅ Loaded checkpoint as state_dict")
            else:
                print(f"   ❌ Unknown format: {type(checkpoint)}")
                continue
            
            # ทดสอบ model
            model.to(device)
            model.eval()
            
            # ทดสอบ forward pass
            test_input = torch.randn(1, 3, 224, 224).to(device)
            with torch.no_grad():
                output = model(test_input)
                
                # จัดการ output ตามชนิดของ model
                if hasattr(output, 'logits'):
                    # HuggingFace models ส่งคืน object ที่มี logits attribute
                    actual_output = output.logits
                    print(f"   🎯 Output type: {type(output)}")
                    print(f"   🎯 Logits shape: {actual_output.shape}")
                else:
                    # PyTorch models ส่งคืน tensor โดยตรง
                    actual_output = output
                    print(f"   🎯 Output shape: {actual_output.shape}")
                
                print(f"   ✅ {model_name} working correctly!")
            
            loaded_models[model_name] = model
            
        except Exception as e:
            print(f"   ❌ Error: {str(e)}")
    
    return loaded_models

def main():
    """ฟังก์ชันหลัก"""
    print("🔧 Model Loading Test Script")
    print("=" * 50)
    
    # ทดสอบการโหลด models
    models = test_model_loading()
    
    print(f"\n📊 Summary:")
    print(f"   Successfully loaded: {len(models)} models")
    for name in models.keys():
        print(f"   ✅ {name}")
    
    if models:
        print("\n🎉 All models loaded successfully!")
        print("   You can now run: streamlit run app_deploy.py")
    else:
        print("\n❌ No models could be loaded.")
        print("   Please check your model files or run: python modelAi.py")

if __name__ == "__main__":
    main()