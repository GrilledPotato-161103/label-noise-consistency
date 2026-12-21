# Launch the resumable CIFAR-10 -> 1/2^n stride -> CIFAR-100 EBOMLC pipeline detached in Windows PowerShell.
# Usage from any external PowerShell terminal in the repo root:
#   .\scripts\launch_cifar10_to_cifar100.ps1
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$OutDir = Join-Path $RepoRoot "outputs\cifar10_to_cifar100_stride_seed42"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$CondaExe = if ($env:CONDA_EXE) { $env:CONDA_EXE } else { "conda" }
$ArgsList = @(
    "run", "--no-capture-output", "--prefix", "./venv", "python",
    "scripts/run_cifar10_to_cifar100_pipeline.py",
    "--backbone-run-dir", "outputs/cifar10_resnet18_seed42",
    "--output-root", "outputs/cifar10_to_cifar100_stride_seed42",
    "--noise-type", "symmetric",
    "--flip-percent", "40",
    "--epochs", "100",
    "--seed", "42",
    "--accelerator", "gpu"
)

$Proc = Start-Process -FilePath $CondaExe -ArgumentList $ArgsList `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput (Join-Path $OutDir "launcher_stdout.log") `
    -RedirectStandardError (Join-Path $OutDir "launcher_stderr.log") `
    -WindowStyle Hidden -PassThru

Write-Host "Launched detached pipeline (launcher PID: $($Proc.Id))."
Write-Host "Inspect anytime with:"
Write-Host "  conda run --no-capture-output --prefix ./venv python scripts/inspect_stride_pipeline.py --tail 15"
