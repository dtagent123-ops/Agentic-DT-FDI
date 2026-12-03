# ONE command that runs the whole system from the laptop, over an encrypted SSH link:
#   powershell -ExecutionPolicy Bypass -File run_twin.ps1
#
# What it does:
#   1. creates two random API keys once (.dtg_keys, kept on this laptop)
#   2. over SSH: sends the keys to the codespace and starts the agent + Ollama LLM (start_agent.sh)
#   3. opens the SSH tunnel in the background (reconnects by itself if it drops)
#        -L 8000  laptop -> cloud agent        (digital twin sends readings)
#        -R 8001  cloud  -> laptop Local API   (agent sends quarantine / rollback / release)
#   4. waits until the agent answers, then runs digital_twin.py (dashboard: http://127.0.0.1:8050)
#   5. when the twin stops (or Ctrl+C), closes the tunnel. The agent keeps running on the codespace.
#
# Protection: all traffic goes inside SSH (gh, your GitHub login); nothing is open to the internet
# (agent, Local API and dashboard listen on 127.0.0.1 only); every request carries an API key.

$CS      = ""                                    # codespace name; empty = your first codespace
$WORKDIR = "/workspaces/Agentic-DT-FDI/cloud"   # folder of security_agent.py on the codespace
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# ---------------------------------------------------------------- 0. codespace
if (-not $CS) { $CS = (gh codespace list --json name -q ".[0].name" | Out-String).Trim() }
if (-not $CS) { Write-Host "No codespace found. Run: gh auth login   then   gh codespace list" -ForegroundColor Red; exit 1 }
Write-Host "codespace: $CS" -ForegroundColor Cyan

# ---------------------------------------------------------------- 1. API keys
function New-Key { $b = New-Object byte[] 24; [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b); ($b | ForEach-Object { $_.ToString("x2") }) -join "" }
$KEYS = Join-Path $PSScriptRoot ".dtg_keys"
if (-not (Test-Path $KEYS)) { Set-Content -Path $KEYS -Value @((New-Key), (New-Key)) -Encoding ascii }
$k = Get-Content $KEYS
$env:AGENT_API_KEY = $k[0]; $env:LOCAL_API_KEY = $k[1]

# ---------------------------------------------------------------- 2. agent + LLM on the codespace
Write-Host "starting the agent and the LLM on the codespace (first time may take a minute) ..."
"export AGENT_API_KEY=$($k[0])`nexport LOCAL_API_KEY=$($k[1])`n" |
    gh codespace ssh -c $CS -- "bash $WORKDIR/start_agent.sh --keys-stdin"
if ($LASTEXITCODE -ne 0) { Write-Host "the agent did not start (see the message above)" -ForegroundColor Red; exit 1 }

# ---------------------------------------------------------------- 3. SSH tunnel (background)
$TLOG = Join-Path $PSScriptRoot "tunnel.log"
function Start-Tunnel {
    Start-Process -FilePath "gh" -NoNewWindow -PassThru `
        -RedirectStandardOutput "$TLOG.out" -RedirectStandardError $TLOG `
        -ArgumentList @("codespace", "ssh", "-c", $CS, "--", "-N",
                        "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3", "-o", "ExitOnForwardFailure=yes",
                        "-L", "8000:127.0.0.1:8000", "-R", "8001:127.0.0.1:8001")
}
function Stop-Tree($p) { if ($p -and -not $p.HasExited) { taskkill /PID $p.Id /T /F | Out-Null } }

$tunnel = Start-Tunnel
$twin = $null
try {
    Write-Host "opening the SSH tunnel ..."
    $ok = $false
    for ($i = 0; $i -lt 40 -and -not $ok; $i++) {
        Start-Sleep -Seconds 1
        if ($tunnel.HasExited) { break }
        try { Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Headers @{ "X-API-Key" = $env:AGENT_API_KEY } -TimeoutSec 3 | Out-Null; $ok = $true } catch {}
    }
    if (-not $ok) {
        Write-Host "the tunnel did not come up. Is another tunnel window (tunnel.ps1) still open? Close it and retry." -ForegroundColor Red
        if (Test-Path $TLOG) { Get-Content $TLOG -Tail 10 }
        exit 1
    }
    Write-Host "secure link up: laptop <-> cloud agent" -ForegroundColor Green

    # ------------------------------------------------------------ 4. digital twin
    $py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }
    $twin = Start-Process -FilePath $py -ArgumentList "digital_twin.py" -NoNewWindow -PassThru
    while (-not $twin.HasExited) {
        Start-Sleep -Seconds 3
        if ($tunnel.HasExited) {                         # the link dropped: reopen it, the twin holds readings meanwhile
            Write-Host "$(Get-Date -Format T)  tunnel dropped - reconnecting ..." -ForegroundColor Yellow
            $tunnel = Start-Tunnel
        }
    }
}
finally {
    # ------------------------------------------------------------ 5. clean up
    Stop-Tree $twin
    Stop-Tree $tunnel
    Write-Host "tunnel closed. The agent keeps running on the codespace (stop it there with: bash start_agent.sh stop)."
}
