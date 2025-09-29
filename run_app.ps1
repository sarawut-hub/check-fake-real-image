# AI Image Detector - PowerShell Launch Script
Write-Host "🔍 AI Image Detector - Starting Streamlit App" -ForegroundColor Green
Write-Host "=" * 50 -ForegroundColor Cyan

# ตรวจสอบ Python
try {
    $pythonVersion = python --version 2>&1
    Write-Host "✅ Python: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "❌ Python not found. Please install Python first." -ForegroundColor Red
    exit 1
}

# ตรวจสอบว่ามี saved models หรือไม่
if (Test-Path "saved_models") {
    $modelFiles = Get-ChildItem "saved_models/*.pth"
    Write-Host "✅ Found $($modelFiles.Count) model files" -ForegroundColor Green
} else {
    Write-Host "⚠️  Warning: saved_models folder not found" -ForegroundColor Yellow
    Write-Host "   Please run modelAi.py first to train models" -ForegroundColor Yellow
}

# ตรวจสอบ streamlit
try {
    streamlit --version 2>&1 | Out-Null
    Write-Host "✅ Streamlit is installed" -ForegroundColor Green
} catch {
    Write-Host "⚠️  Installing Streamlit..." -ForegroundColor Yellow
    pip install streamlit
}

Write-Host "`n🚀 Launching AI Image Detector..." -ForegroundColor Magenta
Write-Host "   URL: http://localhost:8501" -ForegroundColor Cyan
Write-Host "   Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host "=" * 50 -ForegroundColor Cyan

# รัน streamlit
streamlit run app_deploy.py