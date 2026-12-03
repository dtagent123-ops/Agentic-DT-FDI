#!/usr/bin/env bash
# Keeps the cloud security agent running on the codespace, in the background.
#   bash start_agent.sh          start it (does nothing if it is already running)
#   bash start_agent.sh stop     stop it
#   tail -f agent.log            watch it
#   ... | bash start_agent.sh --keys-stdin   (used by run_twin.ps1) sets the API keys of the agent;
#                                            if they changed, the running agent is restarted with them
# If the agent crashes it is restarted after 3 s. Closing the terminal does not stop it.
cd "$(dirname "$(readlink -f "$0")")" || exit 1

if [ "$1" = "stop" ]; then
    pkill -f "agent-keepalive" && echo "agent stopped" || echo "agent was not running"
    pkill -f "security_agent.py serve" 2>/dev/null
    exit 0
fi

# API keys sent by the laptop (run_twin.ps1) through the SSH connection, never on the command line
KEYFILE=.agent_keys
if [ "$1" = "--keys-stdin" ]; then
    NEW="$(head -n 2 | tr -d '\r')"
    if [ ! -f "$KEYFILE" ] || [ "$NEW" != "$(cat "$KEYFILE")" ]; then
        (umask 077; printf '%s\n' "$NEW" > "$KEYFILE")
        if pgrep -f "security_agent.py serve" >/dev/null; then
            echo "new API keys - restarting the agent"
            pkill -f "agent-keepalive"; pkill -f "security_agent.py serve"; sleep 2
        fi
    fi
fi

if pgrep -f "security_agent.py serve" >/dev/null; then
    echo "agent already running (log: $(pwd)/agent.log)"
    exit 0
fi

[ -f .venv/bin/activate ] && source .venv/bin/activate

# the LLM runs on this codespace too: start Ollama if it is installed and not running yet
MODEL="${OLLAMA_MODEL:-llama3.2}"
if command -v ollama >/dev/null 2>&1; then
    if ! curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        nohup ollama serve >> ollama.log 2>&1 &
        for _ in $(seq 1 15); do curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break; sleep 1; done
    fi
    curl -s http://127.0.0.1:11434/api/tags | grep -q "\"$MODEL" || ollama pull "$MODEL"
    echo "Ollama running with $MODEL"
else
    echo "WARNING: ollama not installed - the agent will use rule-based analysis"
fi
if [ ! -f models/xgb_noref.json ]; then
    echo "models/ is missing: run  python train_agent.py --data ../data/attacked_whole-network3_campaigns.json  first"
    exit 1
fi

nohup bash -c 'exec -a agent-keepalive bash -c "
    while true; do
        echo \"[\$(date +%T)] starting agent\"
        [ -f .agent_keys ] && . ./.agent_keys
        python security_agent.py serve
        echo \"[\$(date +%T)] agent stopped - restarting in 3 s\"
        sleep 3
    done"' >> agent.log 2>&1 &

for _ in $(seq 1 20); do
    if curl -s http://127.0.0.1:8000/health >/dev/null 2>&1; then
        echo "agent running on 127.0.0.1:8000 (log: $(pwd)/agent.log)"
        exit 0
    fi
    sleep 1
done
echo "agent did not answer within 20 s - see agent.log:"
tail -n 20 agent.log
exit 1
