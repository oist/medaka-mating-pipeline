# Start the blind FP/FN review of the G8 quick-circle / attack detectors (K-1, P-1).
# Usage:  .\scripts\analysis\review_fpfn.ps1 [-Target all|qc|att] [-Run <g8 run folder>]
param(
    [ValidateSet("all", "qc", "att")] [string]$Target = "all",
    [string]$Run = "G:\20261110\runs\behavior_features\outputs\20261124_g8_fpfn",
    [string]$Reviewer = $env:USERNAME
)
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
& "$repo\.venv-review\Scripts\python.exe" -m scripts.analysis.behavior_fpfn_gui --run $Run --target $Target --reviewer $Reviewer
