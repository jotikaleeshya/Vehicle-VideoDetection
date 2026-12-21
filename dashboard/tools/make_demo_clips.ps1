# Klik kanan > Run with PowerShell. Jalankan dari mana saja.
# Mengubah overlay.mp4 hasil 10_count.py (di data\results\...) menjadi klip demo 60 detik (H.264).
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$jobs = @(
  @{ src = "data\results\V10\overlay.mp4";          out = "demo_V10_v2.mp4" },
  @{ src = "data\results\V10_baseline\overlay.mp4"; out = "demo_V10_baseline.mp4" },
  @{ src = "data\results\V03\overlay.mp4";          out = "demo_V03_v2.mp4" },
  @{ src = "data\results\V03_baseline\overlay.mp4"; out = "demo_V03_baseline.mp4" },
  @{ src = "data\results\V07\overlay.mp4";          out = "demo_V07_baseline.mp4" },
  @{ src = "data\results\V05\overlay.mp4";          out = "demo_V05_baseline.mp4" }
)
foreach ($j in $jobs) {
  $src = Join-Path $root $j.src
  if (-not (Test-Path $src)) { Write-Host "Lewati (tidak ada): $($j.src)" -ForegroundColor Yellow; continue }
  $out = Join-Path $root ("dashboard\assets\" + $j.out)
  & $py (Join-Path $root "dashboard\tools\encode_demo.py") --src $src --out $out
}
Write-Host "`nSelesai. Cek folder dashboard\assets" -ForegroundColor Green
Read-Host "Tekan Enter untuk menutup"
