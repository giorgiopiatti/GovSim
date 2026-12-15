param(
    # Months per game; 12 = full GovSim game, 1 = smoke test.
    [int]$Months = 12,
    # Game: 'sheep' (GovSim pasture) or 'publicgoods' (irrigation fund).
    [string]$Scenario = 'sheep',
    # alpha for the formula phase; comma list = one game per value, e.g. '0.5,0.7'.
    [string]$Alpha = '0.5',
    # Extra Hydra overrides for every game, e.g. 'experiment.env.announce_horizon=true'.
    [string[]]$Extra = @(),
    # Run only variants whose label contains one of these comma-separated texts; empty = all.
    [string]$Only = '',
    # 'both' | 'base' | 'alpha'
    [string]$Phase = 'both',
    # How many model variants run at the same time (each with its games); 0 = all at once.
    [int]$Concurrent = 1,
    # Print the commands instead of starting the games.
    # Phases with thinking switched off (OllamaAPI), e.g. 'cognition_retrieve,cognition_refelct'.
    [string]$NoThinkPhases = '',
    # Result group name prefix, e.g. 'localtest' for trial runs.
    [string]$Prefix = 'local',
    # Upper limit on each variant's context window (0 = no limit), e.g. to fit more parallel games in VRAM.
    [int]$MaxCtx = 0,
    [switch]$DryRun
)
# Runs the local (Ollama) model sweep: for each model variant, the baseline game
# and one alpha-formula game per alpha value run at the same time; -Concurrent variants run at once.
# Ollama must allow that many parallel requests (OLLAMA_NUM_PARALLEL) and, with
# -Concurrent > 1, that many loaded models (OLLAMA_MAX_LOADED_MODELS). Progress: progress.py

# Model variants: Label (used in result group names), Ollama tag, thinking setting.
# Check tags with `ollama list` after pulling and fix them here if they differ.
$Variants = @(
    # Ctx = Ollama context window; 16k is enough without thinking and keeps the model on the GPU.
    @{ Label = 'ministral3-8b';        Tag = 'ministral-3:8b';     Thinking = 'null';     Ctx = 16384 }
    @{ Label = 'olmo3-7b-instruct';    Tag = 'olmo-3:7b-instruct'; Thinking = 'null';     Ctx = 16384 }
    @{ Label = 'qwen35-9b-nothink';    Tag = 'qwen3.5:9b';         Thinking = 'disabled'; Ctx = 16384 }
    @{ Label = 'qwen35-9b-think';      Tag = 'qwen3.5:9b';         Thinking = 'enabled';  Ctx = 32768 }
    @{ Label = 'gptoss-20b-low';       Tag = 'gpt-oss:20b';        Thinking = 'low';      Ctx = 32768 }
    @{ Label = 'olmo3-7b-think';       Tag = 'olmo-3:7b-think';    Thinking = 'null';     Ctx = 16384 }  # 32k x 2 slots does not fit in 16 GB VRAM
)

Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = '.'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_OFFLINE = '1'
$env:HYDRA_FULL_ERROR = '1'
$env:OLLAMA_NO_THINK_PHASES = $NoThinkPhases  # read by OllamaAPI in the child processes
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
$logDir = Join-Path $env:TEMP 'govsim_local'
New-Item -ItemType Directory -Force $logDir | Out-Null

$experiments = @{
    sheep       = @{ Base = 'sheep_baseline_concurrent'; Alpha = 'sheep_alpha' }
    publicgoods = @{ Base = 'publicgoods_baseline'; Alpha = 'publicgoods_alpha' }
}[$Scenario]
if (-not $experiments) { throw "Unknown scenario: $Scenario" }
$alphaList = @($Alpha -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })

function Get-Jobs($v) {
    $jobs = @()
    if ($Phase -in 'both', 'base') {
        $jobs += @{ Group = "$($Prefix)_$($v.Label)_base"; Args = @("experiment=$($experiments.Base)") }
    }
    if ($Phase -in 'both', 'alpha') {
        foreach ($a in $alphaList) {
            $jobs += @{ Group = "$($Prefix)_$($v.Label)_alpha$($a -replace '\.', '')"; Args = @("experiment=$($experiments.Alpha)", "experiment.alpha=$a") }
        }
    }
    return $jobs
}

$onlyList = @($Only -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$selected = @($Variants | Where-Object { $l = $_.Label; -not $onlyList -or @($onlyList | Where-Object { $l -like "*$_*" }).Count })
# Plan file read by progress.py
$planned = @("months=$Months") + @($selected | ForEach-Object { Get-Jobs $_ } | ForEach-Object { $_.Group })
$planned | Set-Content -Encoding utf8 (Join-Path $logDir 'planned.txt')

$batchSize = if ($Concurrent -le 0) { $selected.Count } else { $Concurrent }
for ($i = 0; $i -lt $selected.Count; $i += $batchSize) {
    $batch = $selected[$i..([Math]::Min($i + $batchSize, $selected.Count) - 1)]
    $procs = @()
    foreach ($j in @($batch | ForEach-Object { $v = $_; Get-Jobs $v | ForEach-Object { $_.Variant = $v; $_ } })) {
        $v = $j.Variant
        $argList = @('-m', 'simulation.main') + $j.Args + @(
            "llm.path=ollama-$($v.Tag)", 'llm.is_api=true', "llm.thinking=$($v.Thinking)",
            "experiment.env.max_num_rounds=$Months", 'debug=true', "group_name=$($j.Group)"
        ) + $Extra
        $out = Join-Path $logDir "$($j.Group).log"
        $err = Join-Path $logDir "$($j.Group).err.log"
        Write-Host "$(Get-Date -Format HH:mm) START $($j.Group)  (log: $out)"
        $ctx = if ($MaxCtx -gt 0) { [Math]::Min($v.Ctx, $MaxCtx) } else { $v.Ctx }
        $env:OLLAMA_NUM_CTX = "$ctx"  # read by OllamaAPI in the child process
        if ($DryRun) { Write-Host "    python $($argList -join ' ')"; continue }
        $p = Start-Process -FilePath $python -ArgumentList $argList -NoNewWindow -PassThru `
            -RedirectStandardOutput $out -RedirectStandardError $err
        $null = $p.Handle  # keep the handle so ExitCode is available after exit
        $procs += $p
    }
    if ($procs) { $procs | Wait-Process }
    foreach ($p in $procs) { Write-Host "$(Get-Date -Format HH:mm) EXIT $($p.ExitCode) pid=$($p.Id)" }
}
Write-Host "$(Get-Date -Format HH:mm) QUEUE FINISHED"
