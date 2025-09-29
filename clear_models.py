# ========== สคริปต์สำหรับลบโมเดลที่บันทึกไว้ ==========
# ใช้สคริปต์นี้หากต้องการลบโมเดลเก่าและเทรนใหม่ทั้งหมด

import os
import glob

def clear_saved_models():
    """
    ลบโมเดลที่บันทึกไว้ทั้งหมด
    """
    model_dir = "saved_models"
    
    if not os.path.exists(model_dir):
        print("❌ ไม่พบโฟลเดอร์ saved_models")
        return
    
    model_files = glob.glob(os.path.join(model_dir, "*.pth"))
    
    if not model_files:
        print("ℹ️  ไม่มีโมเดลที่บันทึกไว้")
        return
    
    print(f"🔍 พบโมเดลที่บันทึกไว้ {len(model_files)} ไฟล์:")
    for file in model_files:
        print(f"   - {os.path.basename(file)}")
    
    confirm = input("\n❓ ต้องการลบโมเดลทั้งหมดหรือไม่? (y/N): ")
    
    if confirm.lower() in ['y', 'yes', 'ใช่']:
        for file in model_files:
            os.remove(file)
            print(f"🗑️  ลบไฟล์: {os.path.basename(file)}")
        
        print("✅ ลบโมเดลทั้งหมดเรียบร้อยแล้ว")
        print("📝 ตอนนี้โปรแกรมจะเทรนโมเดลใหม่ทั้งหมด")
    else:
        print("❌ ยกเลิกการลบโมเดล")

if __name__ == "__main__":
    print("🧹 ล้างโมเดลที่บันทึกไว้")
    print("="*50)
    clear_saved_models()