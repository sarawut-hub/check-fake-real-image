import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import timm
from torchvision import models
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from transformers import ViTForImageClassification
import warnings
import os

warnings.filterwarnings('ignore')

# กำหนด device (บังคับใช้ CPU สำหรับ cloud deployment)
device = torch.device('cpu')

# ==============================================================================
#  Model Architectures (คัดลอกมาจากไฟล์เทรน)
#  - ลบ SimpleViT ที่ไม่ถูกต้องออกแล้ว
# ==============================================================================

class AdvancedCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(AdvancedCNN, self).__init__()
        self.backbone = timm.create_model('efficientnet_b4', pretrained=True, num_classes=0)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1792, 512), nn.ReLU(inplace=True), nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            nn.Linear(512, 128), nn.ReLU(inplace=True), nn.BatchNorm1d(128),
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
        return self.classifier(combined_features)

class AIImageDetector(nn.Module):
    def __init__(self, num_classes=2):
        super(AIImageDetector, self).__init__()
        resnet = models.resnet50(pretrained=True)
        self.spatial_backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.freq_conv = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(3, 2, 1),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fusion_fc = nn.Sequential(
            nn.Linear(2048 + 256, 1024), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(1024, 512), nn.ReLU(True), nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def fft_features(self, x):
        gray = torch.mean(x, dim=1, keepdim=True)
        fft = torch.fft.fft2(gray)
        fft_shifted = torch.fft.fftshift(fft)
        magnitude = torch.abs(fft_shifted)
        return torch.log(magnitude + 1e-8).repeat(1, 3, 1, 1)

    def forward(self, x):
        spatial_pooled = self.global_pool(self.spatial_backbone(x)).flatten(1)
        freq_features = self.freq_conv(self.fft_features(x)).flatten(1)
        combined = torch.cat([spatial_pooled, freq_features], dim=1)
        return self.fusion_fc(combined)

# ==============================================================================
#  Helper Functions (แก้ไขส่วนการสร้าง Model)
# ==============================================================================

def create_model_instance(model_name):
    """สร้าง instance ของ model ตามชื่อให้ตรงกับตอนเทรน"""
    if model_name == 'CNN_Classifier':
        return AdvancedCNN(num_classes=2)
    elif model_name == 'AI_Detector':
        return AIImageDetector(num_classes=2)
    elif model_name == 'Vision_Transformer':
        # ✅ การแก้ไขหลัก: ใช้ HuggingFace ViT โดยตรง
        # และไม่มีการใช้โมเดลอื่นมาแทนที่ (No Fallback)
        try:
            return ViTForImageClassification.from_pretrained(
                'google/vit-base-patch16-224',
                num_labels=2,
                ignore_mismatched_sizes=True
            )
        except Exception as e:
            # ถ้าโหลดไม่ได้ ให้หยุดและแจ้ง Error
            st.error(f"เกิดข้อผิดพลาดขณะโหลด Vision Transformer: {e}")
            st.info("กรุณาตรวจสอบการเชื่อมต่ออินเทอร์เน็ตและไลบรารี 'transformers'")
            return None
    else:
        raise ValueError(f"ไม่รู้จักชื่อโมเดล: {model_name}")

@st.cache_resource
def load_models():
    """โหลด models ทั้ง 3 ตัว"""
    models_dict = {}
    model_files = {
        'CNN_Classifier': 'saved_models/CNN_Classifier.pth',
        'AI_Detector': 'saved_models/AI_Detector.pth',
        'Vision_Transformer': 'saved_models/Vision_Transformer.pth'
    }

    if not os.path.exists('saved_models'):
        st.error("❌ ไม่พบโฟลเดอร์ saved_models/ กรุณารันไฟล์เทรนเพื่อสร้างไฟล์ .pth ก่อน")
        return None

    for model_name, model_path in model_files.items():
        if not os.path.exists(model_path):
            st.sidebar.warning(f"⚠️ ไม่พบไฟล์ {model_path}")
            continue

        st.sidebar.info(f"🔄 กำลังโหลด {model_name}...")
        try:
            # 1. สร้าง instance ของสถาปัตยกรรมที่ถูกต้อง
            model = create_model_instance(model_name)
            if model is None:
                # กรณีที่ create_model_instance ล้มเหลว (เช่น ViT โหลดไม่ได้)
                continue

            # 2. โหลด state dict (weights) จากไฟล์
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint)

            # 3. ตั้งค่า model สำหรับการทำนาย
            model.to(device)
            model.eval()
            models_dict[model_name] = model
            st.sidebar.success(f"✅ โหลด {model_name} สำเร็จ!")

        except Exception as e:
            st.sidebar.error(f"❌ โหลด {model_name} ล้มเหลว: {e}")

    if not models_dict:
        st.error("❌ ไม่สามารถโหลด models ใด ๆ ได้")
        return None

    return models_dict

def get_transform():
    """สร้าง image transformation pipeline"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def predict_image(image, model, model_name):
    """ทำนายผลจากภาพโดยใช้ model ที่เลือก"""
    transform = get_transform()
    image_rgb = image.convert('RGB')
    input_tensor = transform(image_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        probabilities = F.softmax(logits, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    class_names = ['FAKE', 'REAL']
    return {
        'predicted_class': class_names[predicted.item()],
        'confidence': confidence.item(),
        'prob_fake': probabilities[0][0].item(),
        'prob_real': probabilities[0][1].item(),
        'model_name': model_name
    }

def create_prediction_chart(results):
    """สร้างกราฟแสดงผลการทำนาย"""
    # ... (โค้ดส่วนนี้เหมือนเดิม ไม่ต้องแก้ไข) ...
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # กราฟ 1: Confidence Score
    models = [result['model_name'] for result in results]
    confidences = [result['confidence'] for result in results]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    bars1 = ax1.bar(models, confidences, color=colors, alpha=0.8)
    ax1.set_title('Confidence Score ของแต่ละ Model', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Confidence Score')
    ax1.set_ylim(0, 1)
    
    for bar, conf in zip(bars1, confidences):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                 f'{conf:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # กราฟ 2: FAKE vs REAL Probability
    fake_probs = [result['prob_fake'] for result in results]
    real_probs = [result['prob_real'] for result in results]
    
    x = np.arange(len(models))
    width = 0.35
    
    bars2 = ax2.bar(x - width/2, fake_probs, width, label='FAKE', color='#FF6B6B', alpha=0.8)
    bars3 = ax2.bar(x + width/2, real_probs, width, label='REAL', color='#4ECDC4', alpha=0.8)
    
    ax2.set_title('ความน่าจะเป็น FAKE vs REAL', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Probability')
    ax2.set_xlabel('Models')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.legend()
    ax2.set_ylim(0, 1)

    for bar, prob in zip(bars2, fake_probs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                 f'{prob:.3f}', ha='center', va='bottom', fontsize=8)
    
    for bar, prob in zip(bars3, real_probs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                 f'{prob:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    return fig

# ==============================================================================
#  Streamlit App (ส่วน UI ไม่มีการเปลี่ยนแปลง)
# ==============================================================================
def main():
    st.set_page_config(page_title="AI Image Detector", page_icon="🔍", layout="wide")
    
    st.markdown("""
    <style>
    .main-header { font-size: 3rem; color: #FF6B6B; text-align: center; margin-bottom: 2rem; text-shadow: 2px 2px 4px rgba(0,0,0,0.1); }
    .sub-header { font-size: 1.5rem; color: #4ECDC4; text-align: center; margin-bottom: 2rem; }
    .result-box { padding: 1rem; border-radius: 10px; margin: 1rem 0; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
    .fake-result { background-color: #ffcccc; border-left: 5px solid #f44336; }
    .real-result { background-color: #ccffcc; border-left: 5px solid #4caf50; }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<h1 class="main-header">🔍 AI Image Detector</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">ตรวจสอบว่าภาพเป็น Real หรือ Generated ด้วย AI</p>', unsafe_allow_html=True)
    
    with st.spinner('🔄 กำลังโหลด AI Models...'):
        models_dict = load_models()
    
    if models_dict is None:
        st.stop()
    
    st.success(f"✅ โหลด models สำเร็จ! พบ {len(models_dict)} models")
    
    st.sidebar.title("⚙️ การตั้งค่า")
    selected_models = st.sidebar.multiselect(
        "🤖 เลือก AI Models ที่ต้องการใช้:",
        options=list(models_dict.keys()),
        default=list(models_dict.keys()),
    )
    
    if not selected_models:
        st.warning("⚠️ กรุณาเลือกอย่างน้อย 1 model")
        st.stop()
    
    # ... (ส่วนที่เหลือของ UI เหมือนเดิม) ...
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### 📤 อัปโหลดภาพ")
        uploaded_file = st.file_uploader(
            "เลือกไฟล์ภาพ (JPG, JPEG, PNG)",
            type=['jpg', 'jpeg', 'png']
        )
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="ภาพที่อัปโหลด", use_column_width=True)

    with col2:
        if uploaded_file:
            st.markdown("### 🔍 ผลการตรวจสอบ")
            results = []
            with st.spinner('🤖 AI กำลังวิเคราะห์ภาพ...'):
                for model_name in selected_models:
                    model = models_dict[model_name]
                    result = predict_image(image, model, model_name)
                    results.append(result)

            for result in results:
                class_color = "real-result" if result['predicted_class'] == 'REAL' else "fake-result"
                st.markdown(f"""
                <div class="result-box {class_color}">
                    <h4>🤖 {result['model_name']}</h4>
                    <p><strong>ผลการทำนาย:</strong> {result['predicted_class']}</p>
                    <p><strong>ความเชื่อมั่น:</strong> {result['confidence']:.3f}</p>
                </div>
                """, unsafe_allow_html=True)
            
            if results:
                st.markdown("### 📈 กราฟเปรียบเทียบ")
                fig = create_prediction_chart(results)
                st.pyplot(fig)
                
                st.markdown("### 📋 ตารางผลลัพธ์")
                df = pd.DataFrame(results).drop(columns=['model_name'])
                df.rename(columns={
                    'predicted_class': 'Prediction', 
                    'confidence': 'Confidence',
                    'prob_fake': 'FAKE Prob',
                    'prob_real': 'REAL Prob'
                }, inplace=True)
                st.dataframe(df.set_index(pd.Series([r['model_name'] for r in results])), use_container_width=True)

if __name__ == "__main__":
    main()