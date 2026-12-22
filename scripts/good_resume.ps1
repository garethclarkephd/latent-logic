<#
.SYNOPSIS
Resume the paused work on task good: the remaining seed runs, then the written-working pass on the large models.

.DESCRIPTION
Paused by the owner on 2026-11-21 until better hardware is available (ledgers of
docs\plans\2026-11-14-good-task.md and docs\plans\2026-11-21-good-working.md). This starts two standalone jobs
through detach.ps1:

  good-seeds     scripts\good_pilot.py --variant seeds (finished runs are skipped), then good_checks.py and
                 good_report.py on docs\results\good-seeds-runs.json
  good-working   scripts\good_probe_working.py --after good-seeds, then good_probe_working_report.py

It first brings the checkout up to date (fetch, fast-forward when the tree is clean and behind; stops on a dirty or
diverged tree) and refuses to start on battery power, where the GPU is throttled to a crawl.

On another machine, before running this: scripts\setup_venv.py; copy the folder runs\ from the old machine (the
finished runs and the gate cache live there and are not in git; without them every seed is trained again);
scripts\good_probe_models.py --download for the four checkpoints. A pulled change under src\latent_logic\models,
train or eval changes every run id, so the finished seed runs would no longer match: the script stops and says so.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\good_resume.ps1

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\good_resume.ps1 -Only seeds
#>
param(
    [ValidateSet('both', 'seeds', 'working')][string]$Only = 'both',
    [switch]$AllowBattery
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$detach = Join-Path $PSScriptRoot 'detach.ps1'
$py = '.venv\Scripts\python.exe'
Set-Location $root

# 1. the checkout
git fetch --quiet
$dirty = git status --porcelain
$behind = [int](git rev-list --count 'HEAD..@{u}')
$ahead = [int](git rev-list --count '@{u}..HEAD')
if ($behind -gt 0) {
    if ($dirty -or $ahead -gt 0) { throw "the checkout is behind its remote and also dirty or ahead; bring it up to date by hand first" }
    $touched = git diff --name-only 'HEAD..@{u}' | Where-Object { $_ -match '^src/latent_logic/(models|train|eval)/.*\.py$' }
    if ($touched) { throw "the remote changes training code ($($touched -join ', ')): run ids would change and the finished seed runs would not match. Decide that with the owner first." }
    git pull --ff-only --quiet
    "checkout fast-forwarded by $behind commit(s)"
}

# 2. the machine
if (-not (Test-Path (Join-Path $root $py))) { throw "no .venv here: run py -3.13 scripts\setup_venv.py first" }
Add-Type -AssemblyName System.Windows.Forms
if ([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Offline' -and -not $AllowBattery) {
    throw "on battery power: the GPU is throttled and the runs crawl. Plug in, or pass -AllowBattery."
}

# 3. the jobs
if ($Only -ne 'working') {
    $m = 'docs\results\good-seeds-runs.json'
    & $detach -Name good-seeds -Command "$py scripts\good_pilot.py --variant seeds && $py scripts\good_checks.py --manifest $m && $py scripts\good_report.py --manifest $m --out docs\results\good-seeds.md"
}
if ($Only -ne 'seeds') {
    & $detach -Name good-working -Command "set HF_HUB_OFFLINE=1&& $py scripts\good_probe_working.py --after good-seeds && $py scripts\good_probe_working_report.py"
}
"logs: runs\_detached\good-seeds.log, runs\_detached\good-working.log"
