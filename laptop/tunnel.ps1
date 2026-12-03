# Laptop <-> codespace link, kept open (reconnects by itself). Run in its own PowerShell window:
#   powershell -ExecutionPolicy Bypass -File tunnel.ps1
# Each round it (1) starts the codespace if it is stopped, (2) starts the agent if it is not running,
# (3) opens the tunnel:
#   -L 8000  laptop  -> cloud agent        (digital_twin.py sends readings)
#   -R 8001  cloud   -> laptop Local API   (agent sends quarantine / rollback / release)
#   (the LLM runs on the codespace itself, next to the agent)
# Ctrl+C stops it.

$CS      = ""                                          # codespace name; empty = your first codespace
$WORKDIR = "/workspaces/Agentic-DT-FDI/cloud"   # folder of security_agent.py on the codespace
if (-not $CS) { $CS = (gh codespace list --json name -q ".[0].name" | Out-String).Trim() }
if (-not $CS) { Write-Host "No codespace found. Run: gh auth login   then   gh codespace list" -ForegroundColor Red; exit 1 }
Write-Host "codespace: $CS"

while ($true) {
    Write-Host "$(Get-Date -Format T)  starting the agent on $CS (if needed) ..."
    gh codespace ssh -c $CS -- "bash $WORKDIR/start_agent.sh"

    Write-Host "$(Get-Date -Format T)  opening the tunnel (leave this window open) ..."
    gh codespace ssh -c $CS -- -N `
        -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes `
        -L 8000:127.0.0.1:8000 -R 8001:127.0.0.1:8001

    Write-Host "$(Get-Date -Format T)  tunnel closed - reconnecting in 5 s (Ctrl+C to stop)"
    Start-Sleep -Seconds 5
}
