import http.client
import json
import os
import socket
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from dashboard import Monitor, start_dashboard
from local_executor import LocalExecutor, start_local_api

# ===== Settings =====
DEVICE = "ard-w-01"                 # the physical sensor station mirrored by the digital twin
CHANNELS = [                        # all numeric channels of the station
    "iiot/weather/temp",
    "iiot/weather/bmp180/temp",
    "iiot/weather/lineartemp",
    "iiot/weather/analogtemp",
    "iiot/weather/humidity",
    "iiot/weather/bmp180/pressure",
    "iiot/weather/bmp180/altitude",
]
SCENARIO = os.getenv("SCENARIO", "combined")      # "bias" | "replay" | "stealthy" | "combined"
FAST = os.getenv("FAST", "1") == "1"              # 1 = fast mode: readings go to the agent in batches, no waiting
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "50"))   #     (the agent's decisions are exactly the same as one by one)
SPEED = float(os.getenv("SPEED", "20"))           # only when FAST = 0: 1 = real speed, 20 = 20x faster
SHOW_SPEED = float(os.getenv("SHOW_SPEED", "0"))  # FAST mode for a demo: replay at this many times real speed
                                                  # (e.g. 60 -> the 12 h of data in 12 min); 0 = as fast as possible
SHOW_HOURS = float(os.getenv("SHOW_HOURS", "0"))  # FAST mode for a demo: spread the whole replay over this many hours
                                                  # (e.g. 6 -> the 12 h of data in 6 h); overrides SHOW_SPEED; 0 = off
MAX_UPDATES = None                  # None = run everything (e.g. 3000 for a quick test)
SHOW_NORMAL_RECORDS = False         # False = print only the readings held by the agent (True prints ~276k records: slow)
OPEN_DASHBOARD = True               # open the security console (http://127.0.0.1:8050) in the browser at start
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8050"))
KEEP_DASHBOARD_OPEN = True          # after the run, keep the dashboard alive until Enter is pressed

# --- Cloud agent (reached through the SSH tunnel: laptop 127.0.0.1:8000 -> cloud 127.0.0.1:8000) ---
PROTECTED_TOPICS = CHANNELS          # every channel above is checked by the agent (trained on these 7 weather channels)
AGENT_URL = os.getenv("AGENT_URL", "http://127.0.0.1:8000")
AGENT_API_KEY = os.getenv("AGENT_API_KEY", "")   # same value as on the cloud
AGENT_TIMEOUT = 20
# False: the "physical reference" was fdi_attack.original_value, i.e. the ground truth itself -> it leaks the label
# (resid_nonzero = 1 exactly on attacked readings). Turn on only with an INDEPENDENT reference (redundant sensor / model).
USE_PHYSICAL_REFERENCE = False

# --- Local FastAPI (the cloud reaches it through the reverse tunnel: cloud 127.0.0.1:8001 -> laptop) ---
LOCAL_API_HOST = os.getenv("LOCAL_API_HOST", "127.0.0.1")
LOCAL_API_PORT = int(os.getenv("LOCAL_API_PORT", "8001"))
LOCAL_API_KEY = os.getenv("LOCAL_API_KEY", "")   # same value as on the cloud

# --- Evaluation log (read afterwards by evaluate_agent.py) ---
EVAL_LOG_FILE = "run_log.jsonl"     # one line per reading sent to the agent, with the ground truth; None = off

FILES = {   # first name found is used (weather station ard-w-01, campaign-based attacks)
    "combined": ["attacked_whole-network3_campaigns.json", "attacked_weather_campaigns.json"],
}
DATA_DIRS = ["dataset", "data", ".", "../data"]   # folders searched for the file (../data = data/ of the repository)

class AgentGate:
    """Talks to the cloud agent (FastAPI). Fail-closed: no valid answer -> the reading is held."""

    def __init__(self, url):
        u = urlsplit(url)
        self.https, self.host = u.scheme == "https", u.hostname
        self.port = u.port or (443 if self.https else 80)
        self.conn, self.errors, self.last_error = None, 0, None

    def _request(self, method, path, payload=None):
        headers = {"Content-Type": "application/json"}
        if AGENT_API_KEY:
            headers["X-API-Key"] = AGENT_API_KEY
        body = json.dumps(payload) if payload is not None else None
        for _ in range(2):
            fresh = self.conn is None
            try:
                if fresh:
                    cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
                    self.conn = cls(self.host, self.port, timeout=AGENT_TIMEOUT)
                    self.conn.connect()
                    self.conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.conn.request(method, path, body=body, headers=headers)
                resp = self.conn.getresponse()
                data = json.loads(resp.read() or b"null")
                if resp.status != 200:
                    self.last_error = f"HTTP {resp.status}: {data}"
                    return None
                return data
            except (OSError, http.client.HTTPException, ValueError) as e:
                self.last_error = f"{type(e).__name__}: {e}"
                if self.conn is not None:
                    self.conn.close()
                self.conn = None
                # retry only a stale kept-alive connection; never re-send after a timeout (the agent may have
                # processed the reading already, and processing it twice would corrupt its state)
                if fresh or isinstance(e, TimeoutError):
                    return None
        return None

    def check_batch(self, items):
        """items: list of (timestamp, sensor_id, value, physical). Returns [(verdict, reply)] in the same order.
        One request for many readings; if it fails, every reading of the batch is held (fail-closed)."""
        payload = {"readings": [{"timestamp": t, "sensor_id": s, "value": v, **({"physical_value": p} if p is not None else {})}
                                for t, s, v, p in items]}
        t0 = time.perf_counter()
        out = self._request("POST", "/process_batch", payload)
        rtt = round((time.perf_counter() - t0) * 1000, 3)
        res = out.get("results") if isinstance(out, dict) else None
        if not isinstance(res, list) or len(res) != len(items):
            self.errors += len(items)
            return [("error", None)] * len(items)
        pairs = []
        for r in res:
            if not isinstance(r, dict) or "decision" not in r:
                self.errors += 1
                pairs.append(("error", r))
                continue
            r["rtt_ms"], r["batch"] = rtt, len(items)
            pairs.append(("normal" if r["decision"] == "normal" else "suspicious", r))
        return pairs

    def get(self, path):
        return self._request("GET", path)

    def reset(self):
        return self._request("POST", "/reset", {})

    def check(self, timestamp, sensor_id, value, physical_value=None):
        """Returns (verdict, reply). verdict: 'normal' | 'suspicious' | 'error'."""
        payload = {"timestamp": timestamp, "sensor_id": sensor_id, "value": value}
        if physical_value is not None:
            payload["physical_value"] = physical_value
        t0 = time.perf_counter()
        out = self._request("POST", "/process", payload)
        if isinstance(out, dict):
            out["rtt_ms"] = round((time.perf_counter() - t0) * 1000, 3)    # reading -> verdict, through the tunnel
        if not out or "decision" not in out:
            self.errors += 1
            return "error", out
        return ("normal" if out["decision"] == "normal" else "suspicious"), out


AGENT = AgentGate(AGENT_URL)


class SensorTwin:
    """Digital twin of the sensor station: keeps every ACCEPTED record exactly as received."""

    def __init__(self, device_name):
        self.device_name = device_name
        self.current = None        # latest accepted record
        self.state = {}            # latest accepted record per channel
        self.history = []          # all accepted records, in order
        self.lock = threading.RLock()   # the Local FastAPI thread may roll the twin back

    def update(self, record):
        with self.lock:
            self.current = record
            self.state[record["mqtt"]["topic"]] = record
            self.history.append(record)


def parse_time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def physical_reading(record):
    """What the physical sensor really measured (before any manipulation on the way)."""
    fa = record.get("fdi_attack") or {}
    if fa.get("is_attack") and "original_value" in fa:
        return float(fa["original_value"])
    return float(record["mqtt"]["message_value"])


def true_label(record):
    """Ground truth (same rule as in training: an 'attack' that changed nothing counts as normal)."""
    fa = record.get("fdi_attack") or {}
    if fa.get("is_attack") and float(record["mqtt"]["message_value"]) != float(fa.get("original_value", record["mqtt"]["message_value"])):
        return fa.get("attack_type") or "normal"
    return "normal"


def log_eval(record, current_time, sensor_id, verdict, reply, applied):
    """Writes what happened to one reading, so the run can be scored afterwards."""
    if EVAL_LOG is None:
        return
    try:
        float(record["mqtt"]["message_value"])
    except (TypeError, ValueError):
        return                                   # a non-numeric reading cannot be scored
    st = twin.state.get(record["mqtt"]["topic"])
    reply = reply or {}
    EVAL_LOG.write(json.dumps({
        "ts": current_time.timestamp(), "sensor_id": sensor_id,
        "value": float(record["mqtt"]["message_value"]), "physical_true": physical_reading(record),
        "label": true_label(record), "decision": "error" if verdict == "error" else reply.get("decision"),
        "p": reply.get("probability"), "attack_type": reply.get("attack_type"), "alert_id": reply.get("alert_id"),
        "incident_status": reply.get("incident_status"), "quarantined_twin": EXECUTOR.is_quarantined(sensor_id),
        "applied": applied,
        # accepted by the agent, but inside a window it had just rolled back: dropped by the twin (= removed)
        "dropped": bool(not applied and verdict == "normal" and not reply.get("hold")
                        and EXECUTOR.rolled_back(sensor_id, current_time.timestamp())),
        "twin_value": float(st["mqtt"]["message_value"]) if st else None,
        "rtt_ms": reply.get("rtt_ms"), "agent_ms": reply.get("agent_ms"), "batch": reply.get("batch", 1),
        "campaign": (record.get("fdi_attack") or {}).get("campaign_id")}) + "\n")


def show_record(record):
    """Print every field of the record and its value, in a clear order."""
    orders = {"general": ["device_name", "application", "ip", "mac", "full_id"],
              "mqtt": ["topic", "message_value", "message_type", "retained", "qos", "message_id", "duplicate"]}
    keys = [k for k in ("@timestamp", "general", "mqtt") if k in record]
    for key in keys + [k for k in record if k not in keys]:
        value = record[key]
        if not isinstance(value, dict):
            print(f"  {key}: {json.dumps(value)}")
            continue
        print(f"  {key}:")
        nested = [f for f in orders.get(key, []) if f in value]
        for field in nested + [f for f in value if f not in nested]:
            print(f"    {field}: {json.dumps(value[field])}")


def check_cloud_link():
    """Fails early with a clear message if the tunnel / agent / reverse tunnel is not working."""
    h = AGENT.get("/health")
    if not h:
        raise SystemExit(f"Cloud agent not reachable at {AGENT_URL} ({AGENT.last_error}).\n"
                         "Is the SSH tunnel open and is `python security_agent.py serve` running on the cloud?")
    unknown = [f"{DEVICE} {t}" for t in PROTECTED_TOPICS if f"{DEVICE} {t}" not in h.get("known_sensors", [])]
    if unknown:
        raise SystemExit(f"The agent was not trained on {unknown} (check models/ on the cloud).")
    print(f"Cloud agent reachable at {AGENT_URL}")
    loc = AGENT.get("/health/local") or {}
    if loc.get("local") != "reachable":
        print("WARNING: the cloud agent cannot reach this laptop's Local FastAPI "
              f"({loc.get('error')}). Readings will still be held, but quarantine/rollback commands will fail "
              "-> add  -R 8001:127.0.0.1:8001  to the SSH tunnel.")
    else:
        print("Cloud agent -> Local FastAPI: reachable (reverse tunnel OK)")
    llm = AGENT.get("/health/llm") or {}
    if llm.get("ollama") != "reachable" or not llm.get("model_found"):
        print(f"NOTE: LLM not usable from the cloud ({llm.get('error') or 'model ' + str(llm.get('configured_model')) + ' not found'})"
              " -> the agent falls back to rule-based analysis.")
    else:
        print(f"Cloud agent -> Ollama: reachable (model {llm.get('configured_model')})")


# ===== Section 1: read the attacked file (records are not modified) =====
here = Path(__file__).resolve().parent
SCENARIO = "combined"
candidates = [here / d / name for d in DATA_DIRS for name in FILES[SCENARIO]]
json_path = next((p for p in candidates if p.exists()), None)

if json_path is None:
    for d in DATA_DIRS:
        if (here / d).is_dir():
            print(f"Files seen in {d}/:", [p.name for p in (here / d).iterdir() if p.suffix == ".json"])
    raise SystemExit(f"None of {FILES[SCENARIO]} found in {DATA_DIRS} next to {here}")

print("Scenario:", SCENARIO, "| file:", json_path.name)

records = []
with open(json_path, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if record["general"]["device_name"] == DEVICE and record["mqtt"]["topic"] in CHANNELS:
            records.append(record)

# ===== Section 2: order by time =====
records.sort(key=lambda r: r["@timestamp"])
FIRST_TIME = parse_time(records[0]["@timestamp"]) if records else None
if SHOW_HOURS > 0 and len(records) > 1:
    span = (parse_time(records[-1]["@timestamp"]) - FIRST_TIME).total_seconds()
    SHOW_SPEED = span / (SHOW_HOURS * 3600)
    print(f"Demo pace: {span / 3600:.1f} h of data shown in {SHOW_HOURS:g} h (x{SHOW_SPEED:.2f})")
print(f"Readings of {DEVICE} ({len(CHANNELS)} channels):", len(records))
print("Channels sent to the agent:", PROTECTED_TOPICS)
print("Physical reference sent:", USE_PHYSICAL_REFERENCE)
print()

# ===== Section 3: the twin updates at the original timing, protected by the cloud agent =====
twin = SensorTwin(DEVICE)
EXECUTOR = LocalExecutor(twin)
start_local_api(EXECUTOR, LOCAL_API_HOST, LOCAL_API_PORT, LOCAL_API_KEY)
print(f"Local FastAPI listening on {LOCAL_API_HOST}:{LOCAL_API_PORT}")
check_cloud_link()
print("Agent reset:", AGENT.reset())
EXECUTOR.reset()
MONITOR = Monitor(DEVICE, CHANNELS, PROTECTED_TOPICS, len(records), SCENARIO, AGENT_URL, AGENT_API_KEY,
                  USE_PHYSICAL_REFERENCE)
DASHBOARD_URL = start_dashboard(MONITOR, "127.0.0.1", DASHBOARD_PORT)
print(f"Security console: {DASHBOARD_URL}")
print()
if OPEN_DASHBOARD:
    import webbrowser
    webbrowser.open(DASHBOARD_URL)
previous_time = None
held = {topic: 0 for topic in CHANNELS}
received = {topic: 0 for topic in CHANNELS}
EVAL_LOG = open(here / EVAL_LOG_FILE, "w", encoding="utf-8", buffering=1) if EVAL_LOG_FILE else None
prefetch = {}            # fast mode: record number -> (verdict, reply), filled one batch ahead
print(f"Mode: {'FAST (batches of ' + str(BATCH_SIZE) + ' readings' + (f', shown at x{SHOW_SPEED:g}' if SHOW_SPEED else '') + ')' if FAST else 'real time x' + str(SPEED)}")
t_start = time.time()


def fetch_batch(first):
    """Sends records[first-1 : first-1+BATCH_SIZE] to the agent in one request (fast mode)."""
    items, where = [], []
    for k in range(first, min(first + BATCH_SIZE, len(records) + 1)):
        rec = records[k - 1]
        if rec["mqtt"]["topic"] not in PROTECTED_TOPICS:
            continue
        try:
            v = float(rec["mqtt"]["message_value"])
        except (TypeError, ValueError):
            prefetch[k] = ("error", None)
            continue
        ref = physical_reading(rec) if USE_PHYSICAL_REFERENCE else None
        items.append((parse_time(rec["@timestamp"]).timestamp(), f"{DEVICE} {rec['mqtt']['topic']}", v, ref))
        where.append(k)
    for k, pair in zip(where, AGENT.check_batch(items) if items else []):
        prefetch[k] = pair


for count, record in enumerate(records, start=1):
    current_time = parse_time(record["@timestamp"])
    topic = record["mqtt"]["topic"]

    if FAST:
        if SHOW_SPEED > 0:                                        # demo pace; the decisions are the same
            # wait until this reading's place on the wall clock, so the replay keeps the exact total time
            wait = t_start + (current_time - FIRST_TIME).total_seconds() / SHOW_SPEED - time.time()
            if wait > 0:
                time.sleep(wait)
        if count not in prefetch and topic in PROTECTED_TOPICS:
            fetch_batch(count)
    elif previous_time is not None:
        gap = (current_time - previous_time).total_seconds()
        if gap > 0:
            time.sleep(gap / SPEED)

    reply = None
    eval_ctx = None

    if topic in PROTECTED_TOPICS:
        sensor_id = f"{DEVICE} {topic}"                           # same key the agent was trained with
        try:
            value = float(record["mqtt"]["message_value"])
        except (TypeError, ValueError):
            value = None

        if value is None:
            verdict = "error"
        elif FAST:
            verdict, reply = prefetch.pop(count, ("error", None))
        else:
            reference = physical_reading(record) if USE_PHYSICAL_REFERENCE else None
            verdict, reply = AGENT.check(current_time.timestamp(), sensor_id, value, reference)

        # the agent says whether the channel is contained ("hold"); the Local executor's state is the fallback
        if isinstance(reply, dict) and "hold" in reply:
            quarantined = bool(reply["hold"]) and verdict == "normal"
        else:
            quarantined = EXECUTOR.is_quarantined(sensor_id)          # channel locked by a cloud command
        if verdict == "normal" and EXECUTOR.rolled_back(sensor_id, current_time.timestamp()):
            quarantined = True                                        # inside a window the agent already rolled back
        eval_ctx = (sensor_id, verdict, reply)
        if verdict != "normal" or quarantined:
            held[topic] += 1
            EXECUTOR.note_held(sensor_id)
            st_now = twin.state.get(topic)
            try:
                MONITOR.record(topic, current_time.timestamp(), value, physical_reading(record), true_label(record),
                               verdict, reply, False, quarantined, st_now["mqtt"]["message_value"] if st_now else None)
            except (TypeError, ValueError):
                pass
            log_eval(record, current_time, sensor_id, verdict, reply, False)
            previous_time = current_time
            if FAST:                       # printing every held reading would slow the fast mode down
                if count % 5000 == 0:
                    print(f"... {count}/{len(records)} updates processed (held so far: {sum(held.values())}, "
                          f"{count / max(time.time() - t_start, 1e-9):,.0f} readings/s)")
                continue
            print("-" * 70)
            print(f"Update {count}  >>> HELD by the agent (not applied to the twin)")
            show_record(record)
            if verdict == "suspicious":
                act = reply.get("action", {})
                print("  agent decision:")
                print(f"    decision: {json.dumps(reply.get('decision'))}")
                print(f"    attack_type: {json.dumps(reply.get('attack_type'))}")
                if reply.get("source"):
                    print(f"    detected by: {json.dumps(reply.get('source'))}")
                print(f"    probability: {reply.get('probability')}")
                print(f"    action: {json.dumps(act.get('action'))}")
                print(f"    severity: {json.dumps(act.get('severity'))}")
                print(f"    reason: {json.dumps(act.get('reason'))}")
                print(f"    alert_id: {reply.get('alert_id')}")
                print(f"    incident_status: {reply.get('incident_status')}")
            elif verdict == "normal":
                print("  agent decision: normal, but the channel is QUARANTINED by a cloud command -> reading held")
                print(f"    alert_id: {reply.get('alert_id')}")
            else:
                print(f"  agent decision: no valid answer ({AGENT.last_error}) -> reading held")
            print("-" * 70)
            print()
            continue   # suspicious, quarantined or agent unreachable: never reaches the twin

    twin.update(record)
    received[topic] += 1
    previous_time = current_time
    try:
        MONITOR.record(topic, current_time.timestamp(), record["mqtt"]["message_value"], physical_reading(record),
                       true_label(record), eval_ctx[1] if eval_ctx else "unchecked", reply, True,
                       EXECUTOR.is_quarantined(f"{DEVICE} {topic}"), record["mqtt"]["message_value"])
    except (TypeError, ValueError):
        pass
    if eval_ctx is not None:
        log_eval(record, current_time, eval_ctx[0], eval_ctx[1], eval_ctx[2], True)

    if SHOW_NORMAL_RECORDS:
        print("-" * 70)
        print(f"Update {count}")
        show_record(record)
        if reply is not None:
            print(f"  agent decision: normal (probability {reply.get('probability')})")
        print("-" * 70)
        print()
    elif count % 5000 == 0:
        print(f"... {count}/{len(records)} updates processed (held so far: {sum(held.values())}, "
              f"{count / max(time.time() - t_start, 1e-9):,.0f} readings/s)")

    if MAX_UPDATES is not None and count >= MAX_UPDATES:
        break


# ===== Section 4: last accepted record of each channel =====
print("-" * 70)
print(f"Last accepted record for each channel of {DEVICE}:")
print("-" * 70)
for number, topic in enumerate(CHANNELS, start=1):
    print(f"Channel {number}/{len(CHANNELS)}: {topic}")
    if topic in twin.state:
        show_record(twin.state[topic])
    else:
        print("No records received for this channel.")
    print("-" * 70)

print()
print(f"{'channel':<34s}{'received by twin':>18s}{'held by agent':>15s}")
for topic in CHANNELS:
    print(f"{topic:<34s}{received[topic]:>18d}{held[topic]:>15d}")
print()
print("Records received by the twin:", len(twin.history))
print("Records held by the agent (not applied to the twin):", sum(held.values()))
print("Agent communication errors:", AGENT.errors)
print("Cloud commands executed by the Local FastAPI:")
for a in EXECUTOR.audit:
    print("  ", a)
if EVAL_LOG is not None:
    EVAL_LOG.close()
    # readings that a rollback later took out of the twin (evaluate_agent.py counts them as removed)
    (here / (Path(EVAL_LOG_FILE).stem + ".removed.json")).write_text(json.dumps(EXECUTOR.removed))
    # held readings the agent verified as clean and put back after a release (deferred acceptance)
    (here / (Path(EVAL_LOG_FILE).stem + ".restored.json")).write_text(json.dumps(EXECUTOR.restored))
print(f"Run time: {time.time() - t_start:,.0f} s")
h = AGENT.get("/health") or {}
if h.get("llm_pending"):
    print(f"NOTE: the LLM is still explaining {h['llm_pending']} incident(s) on the cloud. The protection is complete; "
          "wait until  curl -s http://127.0.0.1:8000/health  shows \"llm_pending\":0  before evaluate_agent.py.")
    print(f"Evaluation log written to {EVAL_LOG_FILE}  ->  python evaluate_agent.py {EVAL_LOG_FILE}")
MONITOR.finish()
if KEEP_DASHBOARD_OPEN:
    try:
        input(f"\nRun finished. The dashboard stays open at {DASHBOARD_URL} - press Enter to close it. ")
    except (EOFError, KeyboardInterrupt):
        pass
