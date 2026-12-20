# Run the offline test suite.
#   powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1 -Python "py -3.14t"
param([string]$Python = "")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot\_python.ps1"
$py = Resolve-PythonCommand $Python
Invoke-Python $py @("-VV")
Invoke-Python $py @("-m", "pytest", "-q")
