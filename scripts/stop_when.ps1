<#
.SYNOPSIS
Stop a scripts\detach.ps1 job once a set of files exists: a queue paused after the runs now in flight.

.DESCRIPTION
Polls until every path in -Exists is there (for a training run, its done.json), then stops the job with
detach.ps1 -Stop. A queue starts its next run the moment one ends, so a run started in the gap is stopped a
minute or two in; it has no result and the queue trains it from step 0 when it is started again. If the job ends
by itself first, this script ends too. Start it through detach.ps1 so that it outlives the shell.

.EXAMPLE
powershell -File scripts\detach.ps1 -Name good-seeds-pause -Command "powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stop_when.ps1 -Name good-seeds -Exists runs\d0c275f93001\done.json,runs\67cafa283011\done.json"
#>
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][string]$Exists,
    [int]$PollSeconds = 20
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$detach = Join-Path $PSScriptRoot 'detach.ps1'
$pidFile = Join-Path $root "runs\_detached\$Name.pid"
$paths = $Exists.Split(',') | ForEach-Object { $_.Trim() } | Where-Object { $_ } |
    ForEach-Object { if ([IO.Path]::IsPathRooted($_)) { $_ } else { Join-Path $root $_ } }
if (-not $paths) { throw "give -Exists a comma-separated list of files" }

function Test-Job {
    if (-not (Test-Path $pidFile)) { return $false }
    $id = [int](Get-Content $pidFile)
    [bool](Get-CimInstance Win32_Process -Filter "ProcessId=$id" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -eq 'cmd.exe' })
}

"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') stop_when: $Name stops when these exist: $($paths -join ', ')"
while ($true) {
    $missing = @($paths | Where-Object { -not (Test-Path $_) })
    if (-not $missing) { break }
    if (-not (Test-Job)) {
        "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') stop_when: $Name is no longer running; nothing to stop"
        exit 0
    }
    Start-Sleep -Seconds $PollSeconds
}
"$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') stop_when: all files exist; stopping $Name"
& $detach -Name $Name -Stop
