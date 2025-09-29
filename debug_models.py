"""
🔍 Model Loader Debug Script
ตรวจสอบรูปแบบของไฟล์ model ที่เซฟไว้
"""

import torch
import os

def inspect_model_file(model_path):
    """ตรวจสอบโครงสร้างของไฟล์ model"""
    print(f"\n🔍 Inspecting: {model_path}")
    print("-" * 50)
    
    if not os.path.exists(model_path):
        print("❌ File not found!")
        return
    
    try:
        # โหลดไฟล์
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # ตรวจสอบชนิดของข้อมูล
        print(f"📊 Type: {type(checkpoint)}")
        
        if isinstance(checkpoint, dict):
            print("📋 Dictionary keys:")
            for key in checkpoint.keys():
                print(f"   - {key}: {type(checkpoint[key])}")
                
            # ถ้าเป็น state_dict ให้ดูรายการ layers
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
                print(f"\n🧠 Model layers in state_dict ({len(state_dict)} layers):")
                for i, key in enumerate(list(state_dict.keys())[:10]):  # แสดงแค่ 10 ตัวแรก
                    print(f"   {i+1}. {key}: {state_dict[key].shape}")
                if len(state_dict) > 10:
                    print(f"   ... และอีก {len(state_dict)-10} layers")
            else:
                # ถ้าเป็น state_dict โดยตรง
                print(f"\n🧠 Model layers ({len(checkpoint)} layers):")
                for i, key in enumerate(list(checkpoint.keys())[:10]):  # แสดงแค่ 10 ตัวแรก
                    if hasattr(checkpoint[key], 'shape'):
                        print(f"   {i+1}. {key}: {checkpoint[key].shape}")
                    else:
                        print(f"   {i+1}. {key}: {type(checkpoint[key])}")
                if len(checkpoint) > 10:
                    print(f"   ... และอีก {len(checkpoint)-10} layers")
        else:
            # ถ้าเป็น model object
            print(f"📱 Model object: {checkpoint.__class__.__name__}")
            if hasattr(checkpoint, 'state_dict'):
                state_dict = checkpoint.state_dict()
                print(f"🧠 Model has {len(state_dict)} parameters")
            
    except Exception as e:
        print(f"❌ Error loading file: {e}")

def main():
    """ฟังก์ชันหลัก"""
    print("🔍 AI Model Debug Tool")
    print("=" * 50)
    
    # ตรวจสอบโฟลเดอร์ saved_models
    if not os.path.exists('saved_models'):
        print("❌ Folder 'saved_models' not found!")
        return
    
    # รายการ model files
    model_files = [
        'saved_models/CNN_Classifier.pth',
        'saved_models/AI_Detector.pth',
        'saved_models/Vision_Transformer.pth'
    ]
    
    # ตรวจสอบแต่ละไฟล์
    for model_path in model_files:
        inspect_model_file(model_path)
    
    print("\n" + "=" * 50)
    print("🎯 Summary:")
    print("- If you see 'state_dict' key → Use checkpoint['state_dict']")
    print("- If you see layer names directly → Use checkpoint directly") 
    print("- If you see model object → Use checkpoint.state_dict()")

if __name__ == "__main__":
    main()