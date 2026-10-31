$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$studioPython = Join-Path $PSScriptRoot '.venv311\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $studioPython)) {
    throw 'Python environment missing. See README.md for setup.'
}
$env:HF_HOME = Join-Path $PSScriptRoot '.tools\huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
& $studioPython -m streamlit run scripts/studio.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
