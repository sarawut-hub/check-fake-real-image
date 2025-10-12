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
from transformers import ViTForImageClassification, ViTImageProcessor
import warnings
warnings.filterwarnings('ignore')

# กำหนด device (บังคับใช้ CPU สำหรับ cloud deployment)
device = torch.device('cpu')

# ========== Model Architectures (คัดลอกมาจาก modelAi.py) ==========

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

# ========== Helper Functions ==========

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
            return ViTForImageClassification.from_pretrained(
                'google/vit-base-patch16-224',
                num_labels=2,
                ignore_mismatched_sizes=True
            )
        except Exception as e:
            st.sidebar.warning(f"⚠️ ไม่สามารถใช้ HuggingFace ViT: {str(e)}")
            st.sidebar.info("🔄 ใช้ SimpleViT แทน")
            return SimpleViT(num_classes=2)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

@st.cache_resource
def load_models():
    """โหลด models ทั้ง 3 ตัว"""
    import os
    models_dict = {}
    model_files = {
        'CNN_Classifier': 'saved_models/CNN_Classifier.pth',
        'AI_Detector': 'saved_models/AI_Detector.pth', 
        'Vision_Transformer': 'saved_models/Vision_Transformer.pth'
    }
    
    # ตรวจสอบโฟลเดอร์ saved_models
    if not os.path.exists('saved_models'):
        st.error("❌ ไม่พบโฟลเดอร์ saved_models/ กรุณารัน modelAi.py เพื่อเทรน models ก่อน")
        return None
    
    # โหลดแต่ละ model
    for model_name, model_path in model_files.items():
        try:
            if os.path.exists(model_path):
                st.sidebar.info(f"🔄 กำลังโหลด {model_name}...")
                
                # โหลดไฟล์ (บังคับใช้ CPU เพื่อความเข้ากันได้กับ cloud deployment)
                checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
                
                # ตรวจสอบรูปแบบของไฟล์ที่โหลดมา
                model = None
                
                if hasattr(checkpoint, 'eval'):
                    # กรณีที่ 1: เป็น model object สมบูรณ์
                    model = checkpoint
                    st.sidebar.text(f"   📱 ตรวจพบ: Model object")
                    
                elif isinstance(checkpoint, dict):
                    # กรณีที่ 2: เป็น dictionary
                    st.sidebar.text(f"   📋 ตรวจพบ: Dictionary with keys: {list(checkpoint.keys())}")
                    
                    # สร้าง model instance
                    model = create_model_instance(model_name)
                    
                    # ลองโหลด state_dict หลายรูปแบบ
                    if 'state_dict' in checkpoint:
                        model.load_state_dict(checkpoint['state_dict'])
                        st.sidebar.text(f"   ✅ โหลด state_dict สำเร็จ")
                    elif 'model_state_dict' in checkpoint:
                        model.load_state_dict(checkpoint['model_state_dict'])
                        st.sidebar.text(f"   ✅ โหลด model_state_dict สำเร็จ")
                    else:
                        # ลองใช้ checkpoint โดยตรงเป็น state_dict
                        model.load_state_dict(checkpoint)
                        st.sidebar.text(f"   ✅ โหลด checkpoint เป็น state_dict สำเร็จ")
                else:
                    raise ValueError(f"ไม่รู้จักรูปแบบไฟล์: {type(checkpoint)}")
                
                # ย้าย model ไป device และตั้ง eval mode
                model.to(device)
                model.eval()
                models_dict[model_name] = model
                st.sidebar.success(f"✅ โหลด {model_name} สำเร็จ!")
                
            else:
                st.sidebar.warning(f"⚠️ ไม่พบไฟล์ {model_name}")
                
        except Exception as e:
            st.sidebar.error(f"❌ โหลด {model_name} ล้มเหลว:")
            st.sidebar.text(f"   Error: {str(e)}")
            
            # Debug information
            try:
                if 'checkpoint' in locals():
                    st.sidebar.text(f"   Type: {type(checkpoint)}")
                    if isinstance(checkpoint, dict):
                        st.sidebar.text(f"   Keys: {list(checkpoint.keys())}")
            except:
                pass
    
    if not models_dict:
        st.error("❌ ไม่สามารถโหลด models ใด ๆ ได้ กรุณาตรวจสอบไฟล์ในโฟลเดอร์ saved_models/")
        return None
    
    return models_dict

def get_transform():
    """สร้าง image transformation pipeline"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

def predict_image(image, model, model_name):
    """ทำนายผลจากภาพโดยใช้ model ที่เลือก"""
    transform = get_transform()
    
    # แปลงภาพ
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Apply transforms
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Prediction
    with torch.no_grad():
        outputs = model(input_tensor)
        
        # จัดการ output ตามชนิดของ model
        if hasattr(outputs, 'logits'):
            # HuggingFace models ส่งคืน object ที่มี logits attribute
            logits = outputs.logits
        else:
            # PyTorch models ส่งคืน tensor โดยตรง
            logits = outputs
        
        probabilities = F.softmax(logits, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    # แปลงผลลัพธ์
    class_names = ['FAKE', 'REAL']
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()
    
    # ความน่าจะเป็นของแต่ละคลาส
    prob_fake = probabilities[0][0].item()
    prob_real = probabilities[0][1].item()
    
    return {
        'predicted_class': predicted_class,
        'confidence': confidence_score,
        'prob_fake': prob_fake,
        'prob_real': prob_real,
        'model_name': model_name
    }

def create_prediction_chart(results):
    """สร้างกราฟแสดงผลการทำนาย"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # กราฟ 1: Confidence Score ของแต่ละ model
    models = [result['model_name'] for result in results]
    confidences = [result['confidence'] for result in results]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    bars1 = ax1.bar(models, confidences, color=colors, alpha=0.8)
    ax1.set_title('Confidence Score ของแต่ละ Model', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Confidence Score')
    ax1.set_ylim(0, 1)
    
    # เพิ่มค่าบนแท่งกราฟ
    for bar, conf in zip(bars1, confidences):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{conf:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # กราฟ 2: ความน่าจะเป็น FAKE vs REAL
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
    
    # เพิ่มค่าบนแท่งกราห์
    for bar, prob in zip(bars2, fake_probs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{prob:.3f}', ha='center', va='bottom', fontsize=8)
    
    for bar, prob in zip(bars3, real_probs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{prob:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    return fig

# ========== Streamlit App ==========

def main():
    # การตั้งค่าหน้า
    st.set_page_config(
        page_title="AI Image Detector",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # CSS สำหรับจัดสี
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #FF6B6B;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .sub-header {
        font-size: 1.5rem;
        color: #4ECDC4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .fake-result {
        background-color: #fa7b8e;
        border-left: 5px solid #f44336;
    }
    .real-result {
        background-color: #95e195;
        border-left: 5px solid #4caf50;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-header">🔍 AI Image Detector</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">ตรวจสอบว่าภาพเป็น Real หรือ Generated ด้วย AI</p>', unsafe_allow_html=True)
    
    # โหลด models
    with st.spinner('🔄 กำลังโหลด AI Models...'):
        models_dict = load_models()
    
    if models_dict is None:
        st.error("❌ ไม่สามารถโหลด models ได้ กรุณาตรวจสอบไฟล์ในโฟลเดอร์ saved_models/")
        return
    
    st.success(f"✅ โหลด models สำเร็จ! พบ {len(models_dict)} models")
    
    # Sidebar สำหรับเลือก model
    st.sidebar.title("⚙️ การตั้งค่า")
    
    # แสดงรูป AI Model Results ถ้ามี
    try:
        st.sidebar.markdown("### 📊 ผลการเทรน Models")
        st.sidebar.image("ai_model_results.png", caption="AI Model Performance Results", use_column_width=True)
    except:
        st.sidebar.info("📝 ไม่พบรูปผลการเทรน (ai_model_results.png)")
    
    # เลือก model
    selected_models = st.sidebar.multiselect(
        "🤖 เลือก AI Models ที่ต้องการใช้:",
        options=list(models_dict.keys()),
        default=list(models_dict.keys()),
        help="เลือกได้หลาย models เพื่อเปรียบเทียบผลลัพธ์"
    )
    
    if not selected_models:
        st.warning("⚠️ กรุณาเลือกอย่างน้อย 1 model")
        return
    
    # แสดงข้อมูล models ที่เลือก
    st.sidebar.markdown("### 📊 Models ที่เลือก:")
    for model_name in selected_models:
        st.sidebar.markdown(f"- **{model_name}**")
    
    # คำอธิบาย models
    st.sidebar.markdown("### 📚 คำอธิบาย Models:")
    st.sidebar.markdown("""
    **CNN_Classifier**: ใช้ EfficientNet-B4 พร้อม Attention Mechanism
    
    **AI_Detector**: รวม Spatial และ Frequency Domain Analysis
    
    **Vision_Transformer**: ใช้ Vision Transformer Architecture
    """)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📤 อัปโหลดภาพ")
        uploaded_file = st.file_uploader(
            "เลือกไฟล์ภาพ (JPG, JPEG, PNG)",
            type=['jpg', 'jpeg', 'png'],
            help="อัปโหลดภาพที่ต้องการตรวจสอบ"
        )
        
        # ตัวอย่างการใช้งาน
        st.markdown("### 💡 ตัวอย่างการใช้งาน")
        st.info("""
        **วิธีใช้:**
        1. เลือก AI Models ที่ต้องการใช้จาก Sidebar
        2. อัปโหลดภาพที่ต้องการตรวจสอบ
        3. ระบบจะวิเคราะห์และแสดงผลแยกตาม model
        4. ดูกราฟเปรียบเทียบและตารางผลลัพธ์
        
        **Models ที่ใช้:**
        - **CNN Classifier**: EfficientNet-B4 + Attention
        - **AI Detector**: Spatial + Frequency Analysis
        - **Vision Transformer**: ViT Architecture
        """)
        
        # ตัวอย่างภาพ
        try:
            st.markdown("### 🖼️ ตัวอย่างภาพในโฟลเดอร์ test")
            test_option = st.selectbox(
                "เลือกดูตัวอย่างภาพ:",
                ["ไม่เลือก", "ภาพ FAKE", "ภาพ REAL"]
            )
            
            if test_option == "ภาพ FAKE":
                try:
                    sample_image = Image.open("test/FAKE/0.jpg")
                    st.image(sample_image, caption="ตัวอย่างภาพ FAKE", width=200)
                except:
                    st.warning("ไม่พบไฟล์ตัวอย่าง FAKE")
            elif test_option == "ภาพ REAL":
                try:
                    # หาภาพ REAL แรกที่เจอ
                    import os
                    real_path = "test/REAL"
                    if os.path.exists(real_path):
                        real_files = [f for f in os.listdir(real_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                        if real_files:
                            sample_image = Image.open(os.path.join(real_path, real_files[0]))
                            st.image(sample_image, caption="ตัวอย่างภาพ REAL", width=200)
                except:
                    st.warning("ไม่พบไฟล์ตัวอย่าง REAL")
        except:
            pass
        
        if uploaded_file is not None:
            # แสดงภาพที่อัปโหลด
            image = Image.open(uploaded_file)
            st.image(image, caption="ภาพที่อัปโหลด", use_column_width=True)
            
            # ข้อมูลภาพ
            st.markdown("#### 📋 ข้อมูลภาพ:")
            st.write(f"**ขนาด:** {image.size}")
            st.write(f"**โหมดสี:** {image.mode}")
            st.write(f"**ขนาดไฟล์:** {len(uploaded_file.getvalue()) / 1024:.1f} KB")
    
    with col2:
        if uploaded_file is not None:
            st.markdown("### 🔍 ผลการตรวจสอบ")
            
            # ทำนายด้วยแต่ละ model
            results = []
            
            with st.spinner('🤖 AI กำลังวิเคราะห์ภาพ...'):
                for model_name in selected_models:
                    model = models_dict[model_name]
                    result = predict_image(image, model, model_name)
                    results.append(result)
            
            # แสดงผลลัพธ์แต่ละ model
            for result in results:
                class_color = "real-result" if result['predicted_class'] == 'REAL' else "fake-result"
                
                st.markdown(f"""
                <div class="result-box {class_color}">
                    <h4>🤖 {result['model_name']}</h4>
                    <p><strong>ผลการทำนาย:</strong> {result['predicted_class']}</p>
                    <p><strong>ความเชื่อมั่น:</strong> {result['confidence']:.3f}</p>
                    <p><strong>FAKE:</strong> {result['prob_fake']:.3f} | <strong>REAL:</strong> {result['prob_real']:.3f}</p>
                </div>
                """, unsafe_allow_html=True)
            
            # สรุปผลลัพธ์รวม
            st.markdown("### 📊 สรุปผลลัพธ์")
            
            # นับคะแนนโหวต
            fake_votes = sum(1 for r in results if r['predicted_class'] == 'FAKE')
            real_votes = sum(1 for r in results if r['predicted_class'] == 'REAL')
            
            if fake_votes > real_votes:
                final_prediction = "FAKE"
                final_color = "fake-result"
            elif real_votes > fake_votes:
                final_prediction = "REAL"
                final_color = "real-result"
            else:
                final_prediction = "ไม่แน่ชัด"
                final_color = ""
            
            st.markdown(f"""
            <div class="result-box {final_color}">
                <h3>🎯 ผลการตัดสินใจรวม: {final_prediction}</h3>
                <p><strong>FAKE votes:</strong> {fake_votes}/{len(results)}</p>
                <p><strong>REAL votes:</strong> {real_votes}/{len(results)}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # แสดงกราฟผลลัพธ์
    if uploaded_file is not None and results:
        st.markdown("### 📈 กราฟเปรียบเทียบ")
        
        # สร้างและแสดงกราฟ
        fig = create_prediction_chart(results)
        st.pyplot(fig)
        
        # แสดงตารางข้อมูล
        st.markdown("### 📋 ตารางผลลัพธ์")
        df = pd.DataFrame([
            {
                'Model': result['model_name'],
                'Prediction': result['predicted_class'],
                'Confidence': f"{result['confidence']:.3f}",
                'FAKE Prob': f"{result['prob_fake']:.3f}",
                'REAL Prob': f"{result['prob_real']:.3f}"
            }
            for result in results
        ])
        st.dataframe(df, use_container_width=True)
    
    # ข้อมูลระบบ
    if uploaded_file is None:
        st.markdown("### 📋 ข้อมูลระบบ")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("🖥️ Device", "GPU" if torch.cuda.is_available() else "CPU")
            st.metric("🤖 Models", len(models_dict) if models_dict else 0)
        
        with col2:
            st.metric("📊 Image Size", "224x224")
            st.metric("🎯 Classes", "FAKE / REAL")
        
        with col3:
            st.metric("⚡ Framework", "PyTorch")
            st.metric("🌐 Interface", "Streamlit")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>🤖 <strong>AI Image Detector</strong> | ระบบตรวจจับภาพ Generated vs Real</p>
        <p>Powered by PyTorch, Streamlit และ Advanced Deep Learning Models</p>
        <p><em>🔬 รองรับ CNN, Vision Transformer และ Frequency Domain Analysis</em></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
