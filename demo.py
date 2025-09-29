"""
🔍 AI Image Detector - Demo Script
ทดสอบ models และฟังก์ชันต่าง ๆ ของระบบ
"""

import torch
import os
from PIL import Image
import numpy as np

def check_system():
    """ตรวจสอบระบบและ dependencies"""
    print("🔍 AI Image Detector - System Check")
    print("=" * 50)
    
    # ตรวจสอบ PyTorch
    print(f"✅ PyTorch Version: {torch.__version__}")
    print(f"✅ CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"✅ CUDA Device: {torch.cuda.get_device_name()}")
    
    # ตรวจสอบโฟลเดอร์และไฟล์
    folders_to_check = ['saved_models', 'train', 'test']
    for folder in folders_to_check:
        if os.path.exists(folder):
            print(f"✅ Folder '{folder}' exists")
            if folder == 'saved_models':
                models = [f for f in os.listdir(folder) if f.endswith('.pth')]
                print(f"   - Found {len(models)} model files: {models}")
        else:
            print(f"❌ Folder '{folder}' not found")
    
    # ตรวจสอบไฟล์ app
    files_to_check = ['app_deploy.py', 'modelAi.py', 'requirements.txt']
    for file in files_to_check:
        if os.path.exists(file):
            print(f"✅ File '{file}' exists")
        else:
            print(f"❌ File '{file}' not found")
    
    print("=" * 50)

def test_image_loading():
    """ทดสอบการโหลดภาพตัวอย่าง"""
    print("\n📸 Testing Image Loading...")
    
    test_paths = ['test/FAKE', 'test/REAL']
    for path in test_paths:
        if os.path.exists(path):
            images = [f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            print(f"✅ Found {len(images)} images in {path}")
            
            if images:
                # ทดสอบโหลดภาพแรก
                try:
                    img_path = os.path.join(path, images[0])
                    img = Image.open(img_path)
                    print(f"   - Sample image: {images[0]}, Size: {img.size}, Mode: {img.mode}")
                except Exception as e:
                    print(f"   - Error loading {images[0]}: {e}")
        else:
            print(f"❌ Path {path} not found")

def check_dependencies():
    """ตรวจสอบ Python packages"""
    print("\n📦 Checking Dependencies...")
    
    required_packages = [
        'torch', 'torchvision', 'PIL', 'numpy', 'matplotlib', 
        'seaborn', 'pandas', 'timm', 'transformers', 'streamlit'
    ]
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - Not installed")

def main():
    """ฟังก์ชันหลัก"""
    check_system()
    test_image_loading()
    check_dependencies()
    
    print("\n🚀 System Check Complete!")
    print("\nNext Steps:")
    print("1. If models are missing, run: python modelAi.py")
    print("2. To start the web app, run: streamlit run app_deploy.py")
    print("3. Or use: python run_app.ps1 (PowerShell)")
    print("4. Or use: run_app.bat (Command Prompt)")

if __name__ == "__main__":
    main()