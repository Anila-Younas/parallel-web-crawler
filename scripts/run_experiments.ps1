# Reproduce the Assignment 3 benchmark matrix, plots and environment evidence.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_experiments.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_experiments.ps1 -Sizes small -Reps 2 -Out results\quick
#   powershell -ExecutionPolicy Bypass -File scripts\run_experiments.ps1 -Resume     # continue an interrupted run
#
# Before timing: plug in AC power, close other heavy programs, and do not use
# the machine while it runs (the large size takes over an hour at 5 reps).
param(
    [string]$Python = "",
    [string[]]$Sizes = @("small", "medium", "large"),
    [int[]]$Workers = @(1, 2, 4, 8, 10, 12),
    [int]$Reps = 5,
    [string]$Out = "results",
    [switch]$Resume,
    [switch]$Overwrite
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot\_python.ps1"
$py = Resolve-PythonCommand $Python

$envDir = Join-Path $Out "env"
New-Item -ItemType Directory -Force $envDir | Out-Null

# --- environment evidence (written before timing starts) ---------------------
systeminfo | Out-File -Encoding utf8 (Join-Path $envDir "systeminfo.txt")
& $py[0] @($py | Select-Object -Skip 1) -VV 2>&1 | Out-File -Encoding utf8 (Join-Path $envDir "python_VV.txt")
& $py[0] @($py | Select-Object -Skip 1) -c "import os, psutil, sys; print('os.cpu_count', os.cpu_count()); print('physical', psutil.cpu_count(logical=False)); print('logical', psutil.cpu_count(logical=True)); print('gil_enabled', getattr(sys, '_is_gil_enabled', lambda: True)())" |
    Out-File -Encoding utf8 (Join-Path $envDir "core_counts.txt")
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed |
    Format-List | Out-File -Encoding utf8 (Join-Path $envDir "cpu_cim.txt")
powercfg /getactivescheme | Out-File -Encoding utf8 (Join-Path $envDir "power_scheme.txt")
& $py[0] @($py | Select-Object -Skip 1) -m pip freeze | Out-File -Encoding utf8 (Join-Path $envDir "pip_freeze.txt")

# --- matrix ------------------------------------------------------------------
$matrixArgs = @("-m", "experiments.run_matrix", "--out", $Out, "--reps", "$Reps", "--sizes") + $Sizes + @("--workers") + ($Workers | ForEach-Object { "$_" })
if ($Resume) { $matrixArgs += "--resume" }
if ($Overwrite) { $matrixArgs += "--overwrite" }
Invoke-Python $py $matrixArgs

# --- plots -------------------------------------------------------------------
Invoke-Python $py @("-m", "experiments.plots", "--summary", (Join-Path $Out "summary.csv"), "--out", (Join-Path $Out "plots"))
Write-Host "Done. Raw data: $Out\raw_runs.csv  Summary: $Out\summary.csv  Plots: $Out\plots\"
