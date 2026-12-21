# Convenience launcher. Only the original published checkpoint files are shared.
param(
    [int]$Frames = 37,
    [int]$Pairs = 0,
    [string]$Scene = 'realityview/examples/pandaset/001',
    [string]$Destination = 'output/run',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
$priorPath = $env:PYTHONPATH
try {
    if (Test-Path .local/ftfy) { $env:PYTHONPATH = (Resolve-Path .local).Path }
    $wan = if ($env:WAN_DIR) { $env:WAN_DIR } else { 'checkpoints/Wan2.1' }
    $model = if ($env:DR_CKPT) { $env:DR_CKPT } else { 'checkpoints/1.3b_2step.safetensors' }
    & $Python -s -u -X utf8 new_v1.py --wan-dir $wan --checkpoint $model --input $Scene --output $Destination --pairs $Pairs --max-frames $Frames
    if ($LASTEXITCODE -ne 0) { throw 'Rendering failed.' }
    if ($Pairs -gt 0) {
        & $Python -s -X utf8 report_v1.py $Destination
        if ($LASTEXITCODE -ne 0) { throw 'Report generation failed.' }
    }
} finally {
    $env:PYTHONPATH = $priorPath
    Pop-Location
}
