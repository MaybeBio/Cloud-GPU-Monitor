$ErrorActionPreference = "Stop"
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "python not found"
}
python -m PyInstaller --version 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller not installed: python -m pip install pyinstaller"
}
python -m PyInstaller --noconfirm --onefile --windowed `
    --paths . `
    --add-data "cloudgpu/webui.html;cloudgpu" `
    --name cloudgpu-desktop scripts/desktop_entry.py
Write-Host "Built dist/cloudgpu-desktop.exe"
