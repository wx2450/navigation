$ErrorActionPreference = 'Stop'
$pythonPath = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw '请先按README创建.venv并安装requirements.txt' }
Set-Location -LiteralPath (Join-Path $PSScriptRoot 'R1_Experiment_UI')
& $pythonPath -B main.py serve --road-follow --usb-motion --desktop --road-config './configs/north_left_sign_exit.json' --data '../outputs/field' --no-browser
exit $LASTEXITCODE
