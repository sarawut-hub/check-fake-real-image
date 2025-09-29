# 🔍 AI Image Detector - Real vs Generated Image Classification

ระบบตรวจจับภาพ Real vs Generated ด้วย Deep Learning Models ขั้นสูง

## 📋 คุณสมบัติ

- **🤖 3 AI Models ขั้นสูง:**
  - **CNN Classifier**: ใช้ EfficientNet-B4 พร้อม Attention Mechanism
  - **AI Detector**: รวม Spatial และ Frequency Domain Analysis
  - **Vision Transformer**: ใช้ Vision Transformer Architecture

- **🎯 ความสามารถ:**
  - ตรวจจับภาพ AI-Generated vs Real Image
  - เปรียบเทียบผลลัพธ์จากหลาย models
  - แสดงกราฟและสถิติโดยละเอียด
  - Interface ที่ใช้งานง่ายด้วย Streamlit

## 🚀 วิธีติดตั้งและใช้งาน

### 1. ติดตั้ง Dependencies
```bash
pip install -r requirements.txt
```

### 2. รัน Streamlit App
```bash
streamlit run app_deploy.py
```
หรือใช้ไฟล์ `run_app.bat` บน Windows

### 3. เปิดเว็บเบราว์เซอร์
- App จะเปิดที่ `http://localhost:8501`

## 📁 โครงสร้างไฟล์

```
ProjectAI INT632/
├── app_deploy.py           # Streamlit Web Application
├── modelAi.py             # Model Training Script
├── requirements.txt       # Python Dependencies
├── run_app.bat           # Windows Run Script
├── ai_model_results.png  # Training Results Chart
├── saved_models/         # Trained Models
│   ├── CNN_Classifier.pth
│   ├── AI_Detector.pth
│   └── Vision_Transformer.pth
├── train/               # Training Dataset
│   ├── FAKE/
│   └── REAL/
└── test/               # Test Dataset
    ├── FAKE/
    └── REAL/
```

## 💻 วิธีใช้งาน Web App

1. **เลือก Models**: ใช้ Sidebar เลือก AI Models ที่ต้องการ
2. **อัปโหลดภาพ**: เลือกไฟล์ภาพ (JPG, JPEG, PNG)
3. **ดูผลลัพธ์**: ระบบจะแสดง:
   - ผลการทำนายของแต่ละ model
   - ความเชื่อมั่น (Confidence Score)
   - ความน่าจะเป็น FAKE vs REAL
   - กราฟเปรียบเทียบ
   - ตารางสรุปผลลัพธ์

## 📊 Models Performance

- **CNN Classifier**: EfficientNet-B4 backbone + Attention
- **AI Detector**: Multi-scale features + Frequency analysis
- **Vision Transformer**: State-of-the-art ViT architecture

## 🔧 การพัฒนาเพิ่มเติม

### เทรน Models ใหม่
```bash
python modelAi.py
```

### ปรับแต่ง Parameters
- แก้ไขใน `modelAi.py` สำหรับการเทรน
- แก้ไขใน `app_deploy.py` สำหรับ UI

## 📝 ข้อกำหนดระบบ

- **Python**: 3.8+
- **PyTorch**: 2.8.0+
- **CUDA**: แนะนำสำหรับการใช้ GPU
- **RAM**: อย่างน้อย 8GB
- **Storage**: อย่างน้อย 2GB สำหรับ models

## 🚨 หมายเหตุ

- Models ต้องอยู่ในโฟลเดอร์ `saved_models/`
- รองรับภาพ JPG, JPEG, PNG
- ภาพจะถูก resize เป็น 224x224 pixels
- ใช้ GPU ถ้ามี เพื่อประสิทธิภาพที่ดีกว่า

## 📞 การติดต่อ

หากมีปัญหาหรือข้อสงสัย กรุณาติดต่อผู้พัฒนา

---
**🤖 AI Image Detector** - ระบบตรวจจับภาพ Generated vs Real ด้วย Advanced Deep Learning