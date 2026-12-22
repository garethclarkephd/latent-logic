<#
.SYNOPSIS
Start a long job as a standalone process that no terminal and no Claude session owns.

.DESCRIPTION
The job is created through WMI, so its parent is the WMI host and not the calling shell: closing the shell, the
session or the app does not stop it. It runs in the repository root under cmd.exe with PYTHONUTF8=1 and
PYTHONUNBUFFERED=1, output appended to runs\_detached\<Name>.log, its process id written to
runs\_detached\<Name>.pid.

Command is one cmd.exe line; chain steps with && (stop on failure) or & (run regardless), set variables with
"set X=1&& ".

.EXAMPLE
powershell -File scripts\detach.ps1 -Name good-full -Command ".venv\Scripts\python.exe scripts\good_pilot.py --variant full"

.EXAMPLE
powershell -File scripts\detach.ps1 -Name good-full -Stop
#>
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [string]$Command,
    [switch]$Stop
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dir = Join-Path $root 'runs\_detached'
$log = Join-Path $dir "$Name.log"
$pidFile = Join-Path $dir "$Name.pid"

function Get-Tree([int]$Id) {
    # the process and every descendant, children first
    $kids = Get-CimInstance Win32_Process -Filter "ParentProcessId=$Id" -ErrorAction SilentlyContinue
    foreach ($k in $kids) { Get-Tree $k.ProcessId }
    $Id
}

$running = $null
if (Test-Path $pidFile) {
    $old = [int](Get-Content $pidFile)
    $running = Get-CimInstance Win32_Process -Filter "ProcessId=$old" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like "*$log*" }
}

if ($Stop) {
    if (-not $running) { "$Name is not running"; exit 0 }
    foreach ($id in Get-Tree $running.ProcessId) { Stop-Process -Id $id -Force -Confirm:$false -ErrorAction SilentlyContinue }
    "$Name stopped (pid $($running.ProcessId) and its children)"
    exit 0
}

if (-not $Command) { throw "give -Command, or -Stop" }
if ($running) { throw "$Name is already running (pid $($running.ProcessId)); stop it first with -Stop" }

New-Item -ItemType Directory -Force $dir | Out-Null
Add-Content $log "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') detach: $Command" -Encoding utf8
$line = "cmd.exe /d /s /c `"set PYTHONUTF8=1&& set PYTHONUNBUFFERED=1&& ( $Command ) >> `"$log`" 2>&1`""
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $line; CurrentDirectory = $root; ProcessStartupInformation = $startup
}
if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create returned $($r.ReturnValue)" }
Set-Content $pidFile $r.ProcessId -Encoding ascii
"$Name started: pid $($r.ProcessId), log $log"
