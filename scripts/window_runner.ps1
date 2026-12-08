# One CMD window, two jobs, hard stop at a deadline (2026-12-08 23:30).
#   Job TRAIN : python -u scripts/run_all_v2.py            (full pipeline)
#   Job CORO  : python -u scripts/download_coronagraph.py --tier 1
# Both children write into results\logs\window_*.log; this runner tails them
# live with [TRAIN]/[CORO] prefixes, follows the current stage log of
# run_all_v2, prints a status banner every 30 s, and taskkills both job
# trees at -Deadline (hard stop, as requested). Coronagraph manifest is
# rewritten atomically by the downloader, so the hard stop loses at most the
# last <10 unflushed samples; the pipeline can resume with --from.
param(
    [string]$Deadline = "23:30",
    [int]$BannerSeconds = 30,
    [switch]$Test,         # mechanics check: two dummy python jobs, no pipeline
    [switch]$SkipCoro,     # TRAIN only - no coronagraph download job
    [string]$TrainArgs = "-u scripts\run_all_v2.py"   # what TRAIN runs
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"

$DeadlineAt = [datetime]::ParseExact(
    (Get-Date -Format "yyyy-MM-dd ") + $Deadline, "yyyy-MM-dd HH:mm", $null)
if ($DeadlineAt -le (Get-Date)) {
    $DeadlineAt = $DeadlineAt.AddDays(1)   # already past -> tomorrow, never a no-op
}

$LogDir = Join-Path $Root "results\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$trainOut = Join-Path $LogDir "window_train.log"
$coroOut  = Join-Path $LogDir "window_coro.log"
foreach ($f in @($trainOut, $coroOut)) { Remove-Item $f -ErrorAction SilentlyContinue }

# --- launch -----------------------------------------------------------------
$procs = @{}
function Start-Job([string]$Name, [string]$PyArgs, [string]$Log) {
    $p = Start-Process -FilePath "python" -ArgumentList $PyArgs `
        -RedirectStandardOutput $Log -RedirectStandardError "$Log.err" `
        -NoNewWindow -PassThru
    $procs[$Name] = @{ Pid = $p.Id; Log = $Log; Pos = 0; Done = $false;
                      StageLog = $null; StagePos = 0; LastLine = ""; Lines = 0 }
    Write-Host ("[{0}] started pid {1}: python {2}" -f $Name, $p.Id, $PyArgs) `
        -ForegroundColor Cyan
}
if ($Test) {
    $tick = '-c "exec(''import time\nwhile True:\n    print(\"[test] tick\", flush=True)\n    time.sleep(1)'')"'
    Start-Job "TRAIN" $tick $trainOut
    Start-Job "CORO"  $tick $coroOut
} else {
    Start-Job "TRAIN" $TrainArgs $trainOut
    if (-not $SkipCoro) {
        Start-Job "CORO" "-u scripts\download_coronagraph.py --tier 1" $coroOut
    }
}
$JobNames = @($procs.Keys)   # TRAIN always; CORO only when launched

# --- tail -------------------------------------------------------------------
function Read-New([hashtable]$J) {
    # returns newly appended lines; follows run_all_v2's current stage log
    $paths = @($J.Log)
    if ($J.StageLog) { $paths += $J.StageLog }
    foreach ($path in $paths) {
        $key = if ($path -eq $J.StageLog) { "StagePos" } else { "Pos" }
        if (-not (Test-Path $path)) { continue }
        $fs = [System.IO.File]::Open($path, "Open", "Read", "ReadWrite")
        try {
            if ($fs.Length -lt $J[$key]) { $J[$key] = 0 }   # log truncated/reopened
            if ($fs.Length -le $J[$key]) { continue }
            $fs.Seek($J[$key], "Begin") | Out-Null
            $buf = New-Object byte[] ($fs.Length - $J[$key])
            $fs.Read($buf, 0, $buf.Length) | Out-Null
            $J[$key] = $fs.Length
        } finally { $fs.Dispose() }
        $text = [System.Text.Encoding]::UTF8.GetString($buf)
        foreach ($line in ($text -split "`r?`n")) {
            if ($line -eq "") { continue }
            $J.LastLine = $line
            $J.Lines++
            $tag = if ($path -eq $J.StageLog) { "stage" } else { "" }
            $prefix = "[{0}][{1}]{2}" -f (Get-Date -Format "HH:mm:ss"),
                $J.Name, $(if ($tag) { "[$tag] " } else { " " })
            Write-Host $prefix$line
            if ($path -eq $J.Log -and $line -match "\[run_all\] stage \S+ -> (\S+)") {
                $J.StageLog = Join-Path $LogDir $Matches[1]   # follow stage detail
                $J.StagePos = 0
            }
        }
    }
}

# --- banner -----------------------------------------------------------------
function Show-Banner {
    $left = $DeadlineAt - (Get-Date)
    Write-Host ("=" * 78) -ForegroundColor DarkGray
    Write-Host ("  now {0} | hard stop {1} | {2:d\.hh\:mm\:ss} left" -f `
        (Get-Date -Format "HH:mm:ss"), $DeadlineAt.ToString("HH:mm:ss"), $left) `
        -ForegroundColor White
    foreach ($name in $JobNames) {
        $J = $procs[$name]
        $alive = Get-Process -Id $J.Pid -ErrorAction SilentlyContinue
        $state = if ($alive) { "running pid $($J.Pid)" } else { "EXITED" }
        Write-Host ("  {0,-6} {1,-14} lines={2,-6} last: {3}" -f `
            $name, $state, $J.Lines,
            $J.LastLine.Substring(0, [Math]::Min(70, $J.LastLine.Length))) `
            -ForegroundColor $(if ($alive) { "Green" } else { "Yellow" })
    }
    # coronagraph progress straight from the manifest
    $mf = Join-Path $Root "data\raw\coronagraph\download_manifest_coronagraph.csv"
    if (($JobNames -contains "CORO") -and (Test-Path $mf)) {
        $n = 0; $v = 0
        foreach ($line in [System.IO.File]::ReadLines($mf)) {
            if ($n++ -eq 0) { continue }
            if ($line -match ",verified,") { $v++ }
        }
        Write-Host ("  CORO   manifest {0} rows ({1} verified)" -f ($n - 1), $v) `
            -ForegroundColor Cyan
    }
    Write-Host ("=" * 78) -ForegroundColor DarkGray
}

# --- main loop --------------------------------------------------------------
$J = $null
foreach ($k in $procs.Keys) { $procs[$k].Name = $k }
Write-Host ("window runner: {0} until {1} (hard stop)" -f `
    ($JobNames -join " + "), $DeadlineAt.ToString('HH:mm:ss')) -ForegroundColor White
$nextBanner = Get-Date
while ($true) {
    foreach ($name in $JobNames) { Read-New $procs[$name] }
    if ((Get-Date) -ge $DeadlineAt) { break }
    if ((Get-Date) -ge $nextBanner) { Show-Banner; $nextBanner = (Get-Date).AddSeconds($BannerSeconds) }
    Start-Sleep -Milliseconds 500
}

# --- hard stop --------------------------------------------------------------
Write-Host "DEADLINE $DeadlineAt reached - killing job trees" -ForegroundColor Red
foreach ($name in $JobNames) {
    $J = $procs[$name]
    if (Get-Process -Id $J.Pid -ErrorAction SilentlyContinue) {
        & taskkill /PID $J.Pid /T /F 2>&1 | Out-Null
        Write-Host "  killed $name pid $($J.Pid)" -ForegroundColor Red
    }
}
foreach ($name in $JobNames) { Read-New $procs[$name] }  # final flush
Show-Banner
Write-Host "window runner done. Logs: results\logs\window_train.log, window_coro.log" `
    -ForegroundColor White
