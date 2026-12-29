<#
Schedule scripts/snapshot_kalshi.py to run by itself several times a day.

Usage (from the project root, in a normal PowerShell window):
    .\scripts\schedule_snapshots.ps1            # create or update the schedule
    .\scripts\schedule_snapshots.ps1 -Remove    # delete it

What it does
    Registers one Windows Task Scheduler task with several daily triggers.
    Times are your laptop's local time. They bunch up in the evening because
    prices move most in the hours before games start.

Good to know
    - It runs only while you are logged in, so no password is stored.
    - If the laptop was asleep at a scheduled time, Windows runs the task
      soon after it wakes up (StartWhenAvailable). Several missed times give
      one catch-up run, not several.
    - pythonw.exe is Python without a console window, so nothing pops up.
      Results go to data/logs/snapshot_kalshi.log.
#>
param([switch]$Remove)

$ErrorActionPreference = "Stop"
$TaskName = "NBA Kalshi price snapshots"
$Times = "11:00", "14:00", "17:00", "18:30", "20:00", "21:30"

if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed '$TaskName'."
    return
}

# This file lives in <project root>\scripts, so the root is one folder up.
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $Python)) {
    throw "Cannot find $Python. Create the virtual environment first (docs/SETUP_WINDOWS.md)."
}

$Action = New-ScheduledTaskAction -Execute $Python -Argument "scripts\snapshot_kalshi.py" -WorkingDirectory $Root
$Triggers = foreach ($t in $Times) { New-ScheduledTaskTrigger -Daily -At $t }
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 10)

# -Force replaces an existing task with the same name, so re-running is safe.
Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Triggers -Settings $Settings -Force | Out-Null
Write-Host "Scheduled '$TaskName' daily at: $($Times -join ', ')"
