# An Agentic AI-Based Framework for Detecting and Mitigating False Data Injection Attacks in IoT Digital Twins

Graduation project (CYB 499), King Saud University, College of Applied Studies, Department of Computer Science and Engineering, Fall 2026.
Supervisor: Dr. Fatimah Alakeel. Team: Amjad Alfifi, Aljawharah Alghamdi, Ekram Althrwi, Faizah Ghazwani, Rawa Khateeb.

An Agentic AI stands as a security gate between an IoT device and its digital twin. Every sensor reading goes to the agent before it can update the twin. The agent:

1. **monitors** each reading (37 features, including a CUSUM drift feature),
2. **detects** fake readings with XGBoost and names the attack type (bias offset, replay, stealthy drift),
3. **responds** with fixed safety rules: it isolates the attacked device and rolls back the fake readings that already entered the twin,
4. **explains** each attack with a local language model (Llama 3.2 on Ollama), in the background,
5. **recovers**: after 60 clean readings it releases the device and restores the held normal readings.

---

## 1. How the system is split

| Part | Where it runs | Folder | What it does |
|---|---|---|---|
| Digital twin layer | Your **Windows laptop** | `laptop/` | The digital twin, the local service that carries out the agent's commands, and the web dashboard |
| Cloud Agentic AI layer | A **GitHub Codespace** | `cloud/` | The security agent (XGBoost + rules) and the language model (Llama 3.2 on Ollama) |
| Link | Between the two | | An encrypted SSH tunnel opened by the GitHub CLI |

```
 laptop (Windows)                                     GitHub Codespace (cloud)
 ┌──────────────────────────────┐   SSH tunnel   ┌───────────────────────────────┐
 │ digital_twin.py              │ -L 8000 ─────► │ security_agent.py  :8000      │
 │ local_executor.py  :8001     │ ◄───── -R 8001 │   XGBoost + safety rules      │
 │ dashboard          :8050     │                │ Ollama + Llama 3.2 :11434     │
 └──────────────────────────────┘                └───────────────────────────────┘
```

Every service listens on `127.0.0.1` only, so nothing is open to the internet. Every request carries an API key. The keys are created on the laptop the first time you run the system.

## 2. Repository structure

```
Agentic-DT-FDI/
├── README.md
├── laptop/                         runs on the Windows laptop
│   ├── run_twin.ps1                ONE command that runs the whole system
│   ├── tunnel.ps1                  opens the SSH tunnel only (used for evaluation)
│   ├── digital_twin.py             the digital twin (replays the sensor readings)
│   ├── local_executor.py           carries out the agent's commands on the twin
│   ├── dashboard.py, dashboard.html   security dashboard (http://127.0.0.1:8050)
│   ├── evaluate_agent.py           scores a run and writes the result tables
│   └── requirements-local.txt
├── cloud/                          runs on the GitHub Codespace
│   ├── start_agent.sh              starts Ollama + the agent in the background
│   ├── security_agent.py           the Agentic AI (detection, rules, LLM explanations)
│   ├── train_agent.py              trains the XGBoost detector
│   ├── dataset_summary.py          class distribution of the data (report tables)
│   ├── models/                     the trained models used for the reported results
│   └── requirements-cloud.txt
├── data/
│   ├── attacked_whole-network3_campaigns.json.gz         sensor readings with FDI attacks (compressed)
│   └── attacked_whole-network3_campaigns_campaigns.json  list of the attack campaigns
└── data_preparation/
    └── inject_campaigns.py         injects the FDI attack campaigns into the benign readings
```

## 3. Requirements

**Laptop (Windows 10/11)**
- Python 3.10 or newer: <https://www.python.org/downloads/> (tick *Add python.exe to PATH* while installing)
- Git: <https://git-scm.com/download/win>
- GitHub CLI: `winget install --id GitHub.cli`

**Cloud**
- A GitHub account with access to GitHub Codespaces. The default machine type works; 4 cores make the language model faster.

---

## 4. One-time setup

Do these steps once, in this order.

### Step 1. Create the codespace (cloud)

1. Open this repository on GitHub.
2. Click **Code → Codespaces → Create codespace on main**.
3. Wait until the editor opens in the browser. The repository is now in `/workspaces/Agentic-DT-FDI`.

### Step 2. Install the agent and the language model (in the codespace terminal)

```bash
cd /workspaces/Agentic-DT-FDI/cloud
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-cloud.txt
curl -fsSL https://ollama.com/install.sh | sh
```

You do not need to download the model yourself: `start_agent.sh` downloads `llama3.2` the first time it runs.

The trained models are already in `cloud/models/`, so you do **not** need to train. To train again, see [Section 7](#7-optional-rebuild-the-data-and-retrain).

### Step 3. Prepare the laptop (in PowerShell)

```powershell
gh auth login                                   # choose GitHub.com, HTTPS, log in with the browser
gh auth refresh -h github.com -s codespace      # allows SSH to your codespace
gh codespace list                               # your codespace must appear here

git clone https://github.com/<your-username>/Agentic-DT-FDI.git
cd Agentic-DT-FDI\laptop
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-local.txt
```

### Step 4. Unpack the data (on the laptop, inside `Agentic-DT-FDI\laptop`)

```powershell
python -c "import gzip,shutil; shutil.copyfileobj(gzip.open('../data/attacked_whole-network3_campaigns.json.gz','rb'), open('../data/attacked_whole-network3_campaigns.json','wb'))"
```

This writes `data/attacked_whole-network3_campaigns.json` (about 390 MB). `digital_twin.py` finds it there by itself.

> If you have more than one codespace, open `laptop\run_twin.ps1` and `laptop\tunnel.ps1` and write the codespace name (from `gh codespace list`) in `$CS = ""`.
> If you named the repository differently, change `$WORKDIR` in the same two files to `/workspaces/<repository-name>/cloud`.

---

## 5. Run the system

On the laptop, in PowerShell, inside `Agentic-DT-FDI\laptop`, run **one command**:

```powershell
powershell -ExecutionPolicy Bypass -File run_twin.ps1
```

It does everything in order:

1. **API keys:** creates two random keys the first time and keeps them in `laptop\.dtg_keys`.
2. **Codespace:** sends the keys to the codespace over SSH and starts Ollama and the agent with `start_agent.sh`. The first run takes a few minutes because it downloads Llama 3.2.
3. **Tunnel:** opens the SSH tunnel in the background, and reconnects by itself if it drops.
4. **Twin:** starts `digital_twin.py` and opens the dashboard at <http://127.0.0.1:8050>.
5. **Clean-up:** when the twin finishes, it closes the tunnel. The agent keeps running on the codespace.

When the replay ends, the twin window waits for **Enter** so you can keep looking at the dashboard.

**Demo speed (optional).** By default the readings are sent as fast as possible, in batches of 500. For a presentation, set the speed before the command:

```powershell
$env:SHOW_SPEED = "60"     # 60x real speed: the 12 hours of data take about 12 minutes
# or
$env:SHOW_HOURS = "1"      # spread the whole replay over 1 hour
powershell -ExecutionPolicy Bypass -File run_twin.ps1
```

## 6. Evaluate the run (result tables)

The run writes `laptop\run_log.jsonl`, `run_log.removed.json` and `run_log.restored.json`. The evaluation also asks the running agent for its incidents and the language model results, so the tunnel must be open.

1. Wait until the language model has explained every incident. This line should show `"llm_pending":0`:

   ```powershell
   curl.exe -s http://127.0.0.1:8000/health -H "X-API-Key: $((Get-Content .dtg_keys)[0])"
   ```

2. Run the evaluation. Do this **before** you press Enter in the twin window, because the tunnel is still open then. Open a second PowerShell window, inside `Agentic-DT-FDI\laptop`:

   ```powershell
   .venv\Scripts\activate
   $env:AGENT_API_KEY = (Get-Content .dtg_keys)[0]
   python evaluate_agent.py run_log.jsonl --agent http://127.0.0.1:8000
   ```

3. If you already closed the twin, open the tunnel first in its own window, then run step 2:

   ```powershell
   powershell -ExecutionPolicy Bypass -File tunnel.ps1
   ```

**Output:**
- `evaluation_report.html`: the result tables of Chapter 7 of the report.
- `evaluation_report.json`, `evaluation_tables.csv`, `llm_explanations.csv`, `confusion_matrix.svg`.

The tables are computed only on the test part (the last 40 % of the data in time), which the detector never saw in training.

**Stop the agent and the codespace when you finish:**

```powershell
gh codespace ssh -- "bash /workspaces/Agentic-DT-FDI/cloud/start_agent.sh stop"
gh codespace stop
```

---

## 7. (Optional) Rebuild the data and retrain

You only need this to reproduce the data preparation and training from the start. All commands run **in the codespace**.

1. **Inject the FDI attacks into the benign readings.** The benign capture comes from the DataSense CIC IIoT 2025 dataset of the Canadian Institute for Cybersecurity. The seed is fixed, so the output is the same every time.

   ```bash
   cd /workspaces/Agentic-DT-FDI/data_preparation
   python inject_campaigns.py <benign_capture.json> ../data/attacked_whole-network3_campaigns.json
   ```

   If you skip step 1, unpack the file that is already in the repository:

   ```bash
   gunzip -k ../data/attacked_whole-network3_campaigns.json.gz
   ```

2. **Train the detector.** The default split trains on the first 60 % of the data in time and keeps the last 40 % for testing.

   ```bash
   cd /workspaces/Agentic-DT-FDI/cloud
   source .venv/bin/activate
   python train_agent.py --data ../data/attacked_whole-network3_campaigns.json
   ```

   This writes `models/xgb_noref.json`, `models/channel_stats.json`, `models/eval_split.json` and `models/training_report.json`.

3. **Class distribution and attack campaigns (the data tables of Chapter 6 of the report):**

   ```bash
   python dataset_summary.py --data ../data/attacked_whole-network3_campaigns.json --device ard-w-01
   ```

4. **Restart the agent** so it loads the new models:

   ```bash
   bash start_agent.sh stop
   bash start_agent.sh
   ```

---

## 8. Troubleshooting

| Problem | Solution |
|---|---|
| `No codespace found` | Run `gh auth login`, then `gh auth refresh -h github.com -s codespace`, then `gh codespace list`. |
| `the tunnel did not come up` | Another tunnel window (`tunnel.ps1`) is still open. Close it and run again. |
| `the agent did not start` | In the codespace: `tail -n 30 /workspaces/Agentic-DT-FDI/cloud/agent.log`. |
| `None of [...] found` | The data is not unpacked. Do [Step 4](#step-4-unpack-the-data-on-the-laptop-inside-agentic-dt-fdilaptop). |
| `WARNING: ollama not installed` | Install Ollama in the codespace (Step 2). Without it the agent still works, but uses rule-based explanations instead of the language model. |
| PowerShell blocks the script | Always start the scripts with `powershell -ExecutionPolicy Bypass -File ...`. |

## 9. Security notes

- `laptop/.dtg_keys` and `cloud/.agent_keys` hold the API keys. They are listed in `.gitignore` and must **never** be uploaded.
- No service listens on a public address: the agent (8000), the local service (8001), the dashboard (8050) and Ollama (11434) all use `127.0.0.1`. They talk only through the SSH tunnel of your GitHub login.
- If the link to the agent breaks, the twin holds the readings instead of accepting them (fail-safe).

## 10. Data source

DataSense CIC IIoT 2025: A. Firouzi, S. Dadkhah, S. A. Maret, and A. A. Ghorbani, "DataSense: A Real-Time Sensor-Based Benchmark Dataset for Attack Analysis in IIoT with Multi-Objective Feature Selection," *Electronics*, vol. 14, no. 20, 2025, doi: 10.3390/electronics14204095.
The FDI attack campaigns were injected by this project (`data_preparation/inject_campaigns.py`), because the original dataset contains no FDI attacks.
