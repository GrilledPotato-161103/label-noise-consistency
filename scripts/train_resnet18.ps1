param(
    [Parameter(Mandatory=$true)][string]$OutputDir,
    [Parameter(Mandatory=$true)][string]$RunId,
    [string]$ResumeCheckpoint = '',
    [string]$CacheDir = (Join-Path $env:TEMP 'label-noise-consistency/frozen_resnet18_imagenet')
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoRoot
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:WANDB_ENTITY = '25025069-vietnam-national-university-hanoi'
$env:WANDB_RUN_ID = $RunId
$env:WANDB_RESUME = 'allow'
$env:WANDB_CONSOLE = 'off'
$env:MPLCONFIGDIR = Join-Path $env:TEMP 'label-noise-consistency/mplconfig'
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$hydraOutputDir = [System.IO.Path]::GetFullPath($OutputDir).Replace('\', '/')
$hydraCacheDir = [System.IO.Path]::GetFullPath($CacheDir).Replace('\', '/')
$trainArgs = @('run', '--no-capture-output', '--prefix', './venv', 'python', '-m', 'src.train',
    'experiment=ebomlc_resnet18_wandb', "hydra.run.dir=$hydraOutputDir", "data.cache_dir=$hydraCacheDir")
if ($ResumeCheckpoint) {
    $hydraCheckpoint = [System.IO.Path]::GetFullPath($ResumeCheckpoint).Replace('\', '/')
    $trainArgs += "ckpt_path=$hydraCheckpoint"
}
& conda @trainArgs
exit $LASTEXITCODE
