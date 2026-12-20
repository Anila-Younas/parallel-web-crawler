# Shared helper: resolve the Python interpreter for the other scripts.
# Order: -Python argument, $env:PYTHON, the py launcher (py -3.14), python.
# On Windows the bare `python` may be the Microsoft Store stub, so the py
# launcher is preferred. Use e.g. -Python "py -3.14t" for the free-threaded build.

function Resolve-PythonCommand {
    param([string]$Python = "")
    if (-not $Python -and $env:PYTHON) { $Python = $env:PYTHON }
    if (-not $Python) {
        if (Get-Command py -ErrorAction SilentlyContinue) { $Python = "py -3.14" }
        else { $Python = "python" }
    }
    return ,($Python -split "\s+" | Where-Object { $_ })
}

function Invoke-Python {
    param([string[]]$PyCmd, [string[]]$Arguments)
    $exe = $PyCmd[0]
    $pre = @()
    if ($PyCmd.Count -gt 1) { $pre = $PyCmd[1..($PyCmd.Count - 1)] }
    & $exe @pre @Arguments
    if ($LASTEXITCODE -ne 0) { throw "python $($Arguments -join ' ') failed with exit code $LASTEXITCODE" }
}
