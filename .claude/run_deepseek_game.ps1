param(
    # Hydra experiment, e.g. sheep_alpha, sheep_baseline_concurrent, publicgoods_baseline, publicgoods_alpha
    [Parameter(Mandatory = $true)][string]$Experiment,
    # Result group name (folder under simulation/results/<scenario>_v7.0/)
    [Parameter(Mandatory = $true)][string]$Group,
    # Weight on others' income; only for *_alpha experiments
    [string]$Alpha = '',
    # deepseek-v4-pro (main runs) or deepseek-flash (cheap tests)
    [string]$Model = 'deepseek-v4-pro',
    # Months / rounds per game
    [int]$Rounds = 12,
    # Extra Hydra overrides, e.g. 'experiment.env.announce_horizon=true'
    [string[]]$Extra = @()
)
# Runs one game on the DeepSeek API (reasoning on). Paid: needs DEEPSEEK_API_KEY in .env.
# Logs go to %TEMP%\govsim_local\<Group>.log, where progress.py and summarize_runs.py read them.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = '.'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_OFFLINE = '1'
$env:HYDRA_FULL_ERROR = '1'
$logDir = Join-Path $env:TEMP 'govsim_local'
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir "$Group.log"
$argList = @('-m', 'simulation.main', "experiment=$Experiment", "llm.path=$Model", 'llm.is_api=true',
    'llm.thinking=enabled', "experiment.env.max_num_rounds=$Rounds", 'debug=true', "group_name=$Group")
if ($Alpha) { $argList += "experiment.alpha=$Alpha" }
$argList += $Extra
Write-Host "$(Get-Date -Format HH:mm) START $Group ($Experiment, $Model, alpha=$Alpha, rounds=$Rounds $Extra)  log: $log"
.\.venv\Scripts\python.exe @argList *>&1 |
    Tee-Object -FilePath $log |
    Select-String -Pattern 'HTTP Request' -NotMatch
Write-Host "$(Get-Date -Format HH:mm) FINISHED $Group (exit $LASTEXITCODE)"
