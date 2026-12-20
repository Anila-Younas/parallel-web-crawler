# Serial vs parallel output verification (boundary cases + small + large synthetic site).
#   powershell -ExecutionPolicy Bypass -File scripts\verify.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\verify.ps1 -Quick
param([string]$Python = "", [switch]$Quick, [string]$Report = "results\verify_report.json")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot\_python.ps1"
$py = Resolve-PythonCommand $Python
$args_ = @("verify.py", "--report", $Report)
if ($Quick) { $args_ += "--quick" }
Invoke-Python $py $args_
