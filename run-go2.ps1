param(
    [ValidateSet('play', 'demo', 'doctor', 'train', 'smoke-train', 'record', 'benchmark')]
    [string]$Mode = 'play',
    [ValidateSet('flat', 'stairs', 'stairs_inv', 'threshold', 'sandbox')]
    [string]$Terrain = 'sandbox',
    [double]$Seconds = 0,
    [int]$NumEnvs = 0,
    [int]$Iterations = 0,
    [string]$Task = '',
    [string]$Device = 'cuda:0',
    [ValidateSet('native', 'warp')]
    [string]$Physics = 'native',
    [string]$Checkpoint = '',
    [Nullable[int]]$Seed = $null,
    [string]$Resume = '',
    [string]$ActorCheckpoint = '',
    [string]$Config = '',
    [string[]]$Set = @()
)

$ErrorActionPreference = 'Stop'
# OS-PORTABILITY: this is only the Windows launcher. Linux/server users call
# scripts/train_go2.py or scripts/play_go2.py with their own Python executable.
$nativePython = Join-Path $PSScriptRoot 'runtime/windows/.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $nativePython)) {
    throw 'Run: uv sync --project runtime/windows --frozen --python 3.12.14'
}
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONIOENCODING = 'utf-8'
if ($Mode -in @('play', 'demo')) {
    $entry = Join-Path $PSScriptRoot 'scripts/play_go2.py'
    $entryArgs = @('--terrain', $Terrain, '--device', $Device, '--physics', $Physics, '--seconds', $Seconds)
    if ($Checkpoint) { $entryArgs += @('--checkpoint', (Resolve-Path -LiteralPath $Checkpoint).Path) }
    if ($null -ne $Seed) { $entryArgs += @('--sandbox-seed', $Seed) }
} elseif ($Mode -in @('train', 'smoke-train')) {
    $entry = Join-Path $PSScriptRoot 'scripts/train_go2.py'
    $profile = if ($Mode -eq 'smoke-train') { 'smoke' } else { 'local' }
    $entryArgs = @('--profile', $profile, '--device', $Device)
    if ($Config) { $entryArgs += @('--config', (Resolve-Path -LiteralPath $Config).Path) }
    if ($NumEnvs) { $entryArgs += @('--num-envs', $NumEnvs) }
    if ($Iterations) { $entryArgs += @('--iterations', $Iterations) }
    if ($Task) { $entryArgs += @('--task', $Task) }
    if ($Resume) { $entryArgs += @('--resume', (Resolve-Path -LiteralPath $Resume).Path) }
    if ($ActorCheckpoint) { $entryArgs += @('--actor-checkpoint', (Resolve-Path -LiteralPath $ActorCheckpoint).Path) }
    foreach ($override in $Set) { $entryArgs += @('--set', $override) }
} else {
    $entry = Join-Path $PSScriptRoot 'scripts/run_go2.py'
    $legacyMode = if ($Mode -eq 'record') { 'demo' } else { $Mode }
    $duration = if ($Seconds -gt 0) { $Seconds } else { 10 }
    $legacyTerrain = if ($Terrain -eq 'sandbox') { 'stairs' } else { $Terrain }
    $entryArgs = @($legacyMode, '--terrain', $legacyTerrain, '--seconds', $duration)
}
# OS-PORTABILITY: Windows PowerShell 5 converts redirected native stderr warnings
# into ErrorRecords. Judge Python by its exit code, not by a harmless warning.
try {
    $ErrorActionPreference = 'Continue'
    & $nativePython $entry @entryArgs
    $nativeExitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = 'Stop'
}
if ($nativeExitCode -ne 0) { throw "Go2 exited with code $nativeExitCode." }
