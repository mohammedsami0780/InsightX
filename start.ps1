$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (Get-Command py -ErrorAction SilentlyContinue) { $python = 'py'; $pyArgs = @('-3') }
elseif (Get-Command python -ErrorAction SilentlyContinue) { $python = 'python'; $pyArgs = @() }
else { throw 'Python not found. Install Python 3.11+ and enable Add Python to PATH.' }
if (-not (Test-Path '.venv\Scripts\python.exe')) { & $python @pyArgs -m venv .venv }
$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements.txt
& $venvPython -m streamlit run app.py
