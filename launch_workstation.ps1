$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (Test-Path '.venv\Scripts\python.exe') { & '.venv\Scripts\python.exe' dashboard.py }
else { python dashboard.py }
