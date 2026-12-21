# Launch the resumable CIFAR-10 -> 1/2^n stride -> CIFAR-100 EBOMLC pipeline detached in Windows PowerShell
# with Weights & Biases live logging enabled by default.
# Usage from any external PowerShell terminal in the repo root:
#   .\scripts\launch_cifar10_to_cifar100.ps1
#   .\scripts\launch_cifar10_to_cifar100.ps1 -NoiseType superclass -FlipPercent 40 -WandbProject label-noise-consistency
param(
    [string]$NoiseType = "symmetric",
    [double]$FlipPercent = 40,
    [int]$Epochs = 100,
    [int]$Seed = 42,
    [string]$WandbProject = "label-noise-consistency",
    [string]$WandbGroup = "",
    [switch]$NoWandb
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$OutDir = Join-Path $RepoRoot "outputs\cifar10_to_cifar100_stride_seed$Seed"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$CondaExe = if ($env:CONDA_EXE) { $env:CONDA_EXE } else { "conda" }
$ArgsList = @(
    "run", "--no-capture-output", "--prefix", "./venv", "python",
    "scripts/run_cifar10_to_cifar100_pipeline.py",
    "--backbone-run-dir", "outputs/cifar10_resnet18_seed$Seed",
    "--output-root", "outputs/cifar10_to_cifar100_stride_seed$Seed",
    "--noise-type", $NoiseType,
    "--flip-percent", "$FlipPercent",
    "--epochs", "$Epochs",
    "--seed", "$Seed",
    "--accelerator", "gpu"
)
if (-not $NoWandb) {
    $ArgsList += @("--wandb", "--wandb-project", $WandbProject)
    if ($WandbGroup -ne "") {
        $ArgsList += @("--wandb-group", $WandbGroup)
    }
}

$Proc = Start-Process -FilePath $CondaExe -ArgumentList $ArgsList `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput (Join-Path $OutDir "launcher_stdout.log") `
    -RedirectStandardError (Join-Path $OutDir "launcher_stderr.log") `
    -WindowStyle Hidden -PassThru

Write-Host "Launched detached pipeline (launcher PID: $($Proc.Id), W&B enabled: $(-not $NoWandb))."
Write-Host "Inspect anytime with:"
Write-Host "  conda run --no-capture-output --prefix ./venv python scripts/inspect_stride_pipeline.py --tail 15"
