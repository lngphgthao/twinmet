<#
.SYNOPSIS
  Tải output của notebook TwinMet trên Kaggle về twinmet_work/ (CHỈ twinmet_work, không tải BEAMSTER
  và bản copy repo), rồi cập nhật reports/kaggle/ (các bảng kết quả nhỏ, được commit lên GitHub).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\fetch_kaggle_output.ps1
  powershell -ExecutionPolicy Bypass -File scripts\fetch_kaggle_output.ps1 -Version 12   # version cụ thể
  powershell -ExecutionPolicy Bypass -File scripts\fetch_kaggle_output.ps1 -Full         # kèm cache/ và nnUNet_results/
#>
param(
  # owner/slug của notebook trên Kaggle (xem trên URL: kaggle.com/code/<owner>/<slug>).
  # Có thể ghi đè bằng biến môi trường TWINMET_KERNEL.
  [string]$Kernel = $(if ($env:TWINMET_KERNEL) { $env:TWINMET_KERNEL } else { "lngphthao/twinmet-experiments" }),
  [int]$Version = 0,
  [switch]$Full
)
$ErrorActionPreference = "Stop"
$Repo    = Split-Path -Parent $PSScriptRoot
$Work    = Join-Path $Repo "twinmet_work"
$Reports = Join-Path $Repo "reports\kaggle"
$Tmp     = Join-Path ([IO.Path]::GetTempPath()) ("twinmet_kaggle_" + [guid]::NewGuid().ToString("N").Substring(0, 8))

# Các file nhỏ, chỉ số tổng hợp -> được commit (không có dữ liệu ảnh, không có thông tin từng ổ).
$SnapshotFiles = @(
  "config_used.yaml",
  "manifests\split_report.csv",
  "logs\profile_detector.csv",
  "pairs\balance_*.csv",
  "runs\scorer\chosen_lambda.json",
  "runs\scorer\*\info.json",
  "results\*\summary.csv",
  "results\*\paired_differences.csv",
  "results\*\pair_accuracy.csv"
)

if (-not (Get-Command kaggle -ErrorAction SilentlyContinue)) { throw "Chua co Kaggle CLI: pip install -U kaggle" }
$ref = if ($Version -gt 0) { "$Kernel/$Version" } else { $Kernel }
$pattern = if ($Full) { '^twinmet_work/' } else { '^twinmet_work/(?!cache/|nnUNet_results/)' }
New-Item -ItemType Directory -Force $Tmp | Out-Null

try {
  Write-Host "==> Tải output của $ref (chỉ twinmet_work$(if (-not $Full) { ', bỏ cache/ và nnUNet_results/' }))"
  & kaggle kernels output $ref -p $Tmp --file-pattern $pattern
  $src = Join-Path $Tmp "twinmet_work"
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $src)) {
    Write-Warning "Không lọc được bằng --file-pattern (Kaggle CLI cũ?) -> tải toàn bộ rồi bỏ phần thừa."
    & kaggle kernels output $ref -p $Tmp
    if ($LASTEXITCODE -ne 0) { throw "kaggle kernels output thất bại (sai tên notebook, chưa đăng nhập Kaggle?)" }
    if (-not (Test-Path $src)) { throw "Output không có twinmet_work. Notebook đã chạy xong chưa? Kiểm tra: kaggle kernels files $ref" }
    if (-not $Full) { "cache", "nnUNet_results" | ForEach-Object { Remove-Item -Recurse -Force -ErrorAction SilentlyContinue (Join-Path $src $_) } }
  }

  Write-Host "==> Chép vào $Work"
  New-Item -ItemType Directory -Force $Work | Out-Null
  robocopy $src $Work /E /NFL /NDL /NJH /NJS /NP | Out-Null
  if ($LASTEXITCODE -ge 8) { throw "robocopy lỗi (mã $LASTEXITCODE)" }
  $log = Get-ChildItem $Tmp -File -Filter *.log | Select-Object -First 1
  if ($log) {
    New-Item -ItemType Directory -Force (Join-Path $Work "logs") | Out-Null
    Copy-Item $log.FullName (Join-Path $Work "logs\kaggle_run.log") -Force
  }

  Write-Host "==> Cập nhật $Reports"
  if (Test-Path $Reports) { Remove-Item -Recurse -Force $Reports }
  New-Item -ItemType Directory -Force $Reports | Out-Null
  $n = 0
  foreach ($g in $SnapshotFiles) {
    foreach ($f in Get-ChildItem -Path (Join-Path $Work $g) -File -ErrorAction SilentlyContinue) {
      $rel = $f.FullName.Substring($Work.Length).TrimStart('\', '/')
      $dst = Join-Path $Reports $rel
      New-Item -ItemType Directory -Force (Split-Path -Parent $dst) | Out-Null
      Copy-Item $f.FullName $dst -Force
      $n++
    }
  }
  @(
    "kernel:  $ref",
    "fetched: $(Get-Date -Format 'yyyy-MM-dd HH:mm')",
    "by:      $env:USERNAME"
  ) | Set-Content -Encoding UTF8 (Join-Path $Reports "SOURCE.txt")
  Write-Host "    $n file kết quả."
} finally {
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $Tmp
}

Write-Host ""
Write-Host "Xong. Để chia sẻ kết quả với nhóm:"
Write-Host "  git add reports/kaggle"
Write-Host "  git commit -m `"results: kaggle run $(Get-Date -Format 'yyyy-MM-dd')`""
Write-Host "  git push"
