# DermaGen-X Setup Script
# Run this in PowerShell as Administrator OR from your normal terminal
# It will: copy files, fix paths, clean Kaggle files, verify everything

$PROJECT = "D:\ANTI SKIN PRO\Skin_Disease_Prediction"
$SWIN    = "D:\SWIN-VGG19 COMBO\SWIN"

Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "  DermaGen-X Local VGG19 Setup" -ForegroundColor Cyan
Write-Host "=====================================================" -ForegroundColor Cyan

# STEP 1: Copy fix_and_train.py to project
Write-Host "`n[1] Copying fix_and_train.py to project..." -ForegroundColor Yellow
Copy-Item "$SWIN\fix_and_train.py" "$PROJECT\fix_and_train.py" -Force
Write-Host "    Done." -ForegroundColor Green

# STEP 2: Remove Kaggle-specific files (keep originals, datasets, models)
Write-Host "`n[2] Removing Kaggle-specific files..." -ForegroundColor Yellow
$kaggle_files = @(
    "$PROJECT\generate_kaggle_notebook.py",
    "$PROJECT\train_kaggle.ipynb",
    "$PROJECT\patch_cell5.py",
    "$PROJECT\run_gen_new.py",
    "$SWIN\train_kaggle_patched.ipynb",
    "$SWIN\train_vgg19_kaggle.ipynb",
    "$SWIN\fix_normal_paths.py",
    "$SWIN\check_project.py",
    "$SWIN\check_missing.py",
    "$SWIN\run_gen_new.py",
    "$SWIN\patch_cell5.py"
)
foreach ($f in $kaggle_files) {
    if (Test-Path $f) {
        Remove-Item $f -Force
        Write-Host "    Removed: $f" -ForegroundColor Gray
    }
}
Write-Host "    Done." -ForegroundColor Green

# STEP 3: Verify key project files still exist
Write-Host "`n[3] Verifying critical project files..." -ForegroundColor Yellow
$required = @(
    "$PROJECT\app.py",
    "$PROJECT\model_engine.py",
    "$PROJECT\swin_model.py",
    "$PROJECT\swin_skin_model.pt",
    "$PROJECT\skin_disease_model.h5",
    "$PROJECT\class_names.json",
    "$PROJECT\data_splits\train.csv",
    "$PROJECT\data_splits\val.csv",
    "$PROJECT\data_splits\test.csv"
)
$all_ok = $true
foreach ($f in $required) {
    if (Test-Path $f) {
        $size = [math]::Round((Get-Item $f).Length / 1MB, 1)
        Write-Host "    OK  $f ($size MB)" -ForegroundColor Green
    } else {
        Write-Host "    MISSING: $f" -ForegroundColor Red
        $all_ok = $false
    }
}

if ($all_ok) {
    Write-Host "`n[OK] All critical files present." -ForegroundColor Green
} else {
    Write-Host "`n[WARNING] Some files missing - review above." -ForegroundColor Red
}

Write-Host "`n=====================================================" -ForegroundColor Cyan
Write-Host "  NEXT STEPS" -ForegroundColor Cyan
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "1. Activate virtual environment:" -ForegroundColor White
Write-Host "   cd `"$PROJECT`"" -ForegroundColor Yellow
Write-Host "   .venv\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host ""
Write-Host "2. Run VGG19 training pipeline:" -ForegroundColor White
Write-Host "   python fix_and_train.py" -ForegroundColor Yellow
Write-Host "   (It will ask before overwriting existing model)" -ForegroundColor Gray
Write-Host ""
Write-Host "3. Run Flask app:" -ForegroundColor White
Write-Host "   python app.py" -ForegroundColor Yellow
Write-Host ""
