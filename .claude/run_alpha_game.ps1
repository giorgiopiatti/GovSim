param(
    [Parameter(Mandatory = $true)][string]$Alpha,
    [Parameter(Mandatory = $true)][string]$Group
)
# Runs one full GovSim sheep game with the alpha utility formula on deepseek-v4-pro (reasoning on).
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = '.'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_OFFLINE = '1'
$env:HYDRA_FULL_ERROR = '1'
$log = Join-Path $env:TEMP "govsim_$Group.log"
Write-Host "alpha=$Alpha group=$Group log=$log"
.\.venv\Scripts\python.exe -m simulation.main experiment=sheep_alpha "experiment.alpha=$Alpha" llm.path=deepseek-v4-pro llm.is_api=true llm.thinking=enabled debug=true "group_name=$Group" *>&1 |
    Tee-Object -FilePath $log |
    Select-String -Pattern 'HTTP Request' -NotMatch
Write-Host "FINISHED alpha=$Alpha (exit $LASTEXITCODE)"
