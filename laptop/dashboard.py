import json
import re
import threading
import time
import urllib.request
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALYSIS_RE = re.compile(r"^\[(?P<src>[^\]]+)\] (?P<type>\S+) \| (?P<sev>\S+) \| (?P<exp>.*) \| suggests: (?P<act>\S+)$")


def _num(x):
    try:
        return round(float(x), 6)
    except (TypeError, ValueError):
        return None


class Monitor:
    """Collects what the twin sees (record) and what the agent did (polled), and serves it as one JSON snapshot."""

    def __init__(self, device, channels, protected, total, scenario, agent_url, api_key="", reference=True, keep=400):
        self.lock = threading.Lock()
        self.meta = {"device": device, "scenario": scenario, "total": total, "protected": list(protected),
                     "reference": reference, "agent_url": agent_url}
        self.agent_url, self.api_key = agent_url.rstrip("/"), api_key
        self.ch = {t: {"topic": t, "protected": t in protected, "status": "normal" if t in protected else "unprotected",
                       "value": None, "twin": None, "p": None, "atype": None, "incident": None,
                       "received": 0, "held": 0, "points": deque(maxlen=keep)} for t in channels}
        self.alerts, self.notes = deque(maxlen=300), deque(maxlen=600)
        self.incidents, self.llm, self.agent_ok = [], {}, None
        self.alert_ids, self.inc_topic = set(), {}
        self.seen_events = deque(maxlen=4000)
        self.processed, self.started, self.finished = 0, time.time(), False
        self.note_seq = 0

    # ------------------------------------------------------------------ fed by the twin, once per reading
    def record(self, topic, ts, value, phys, label, verdict, reply, applied, quarantined, twin_value):
        reply = reply or {}
        with self.lock:
            c = self.ch.get(topic)
            if c is None:
                return
            self.processed += 1
            held = not applied
            c["received"] += 1
            c["held"] += int(held)
            c["value"], c["twin"] = _num(value), _num(twin_value)
            if c["protected"]:
                c["p"], c["incident"] = reply.get("probability"), reply.get("alert_id")
                if reply.get("attack_type"):
                    c["atype"] = reply["attack_type"]
                st = reply.get("incident_status")
                c["status"] = ("offline" if verdict == "error" else "quarantined" if quarantined
                               else "under_attack" if verdict == "suspicious" else "recovering" if st == "probation"
                               else "investigating" if st in ("open", "analyzing", "rejected", "alert_only", "escalated")
                               else "normal")
            c["points"].append([round(ts * 1000), _num(value), _num(twin_value), _num(phys), int(held), int(label != "normal")])
            aid = reply.get("alert_id")
            if aid and aid not in self.alert_ids:               # requirement 3: a NEW incident = an alert
                self.alert_ids.add(aid)
                self.inc_topic[aid] = topic
                self.alerts.appendleft({"id": aid, "topic": topic, "attack_type": reply.get("attack_type"),
                                        "p": reply.get("probability"), "data_ts": round(ts * 1000),
                                        "time": time.strftime("%H:%M:%S")})

    def finish(self):
        with self.lock:
            self.finished = True

    # ------------------------------------------------------------------ read from the cloud agent (requirement 6)
    def _get(self, path):
        req = urllib.request.Request(self.agent_url + path, headers={"X-API-Key": self.api_key} if self.api_key else {})
        return json.loads(urllib.request.urlopen(req, timeout=5).read())

    def _note(self, ev):
        stage, msg, iid = ev.get("stage"), ev.get("msg", ""), ev.get("incident")
        n = {"kind": "info", "title": msg, "body": "", "incident": iid, "topic": self.inc_topic.get(iid),
             "time": time.strftime("%H:%M:%S"), "agent_time": ev.get("ts"), "stage": stage, "fields": {}}
        if stage == "detect":
            n.update(kind="critical", title="Attack detected", body=msg.split(": ", 1)[-1])
            n["topic"] = n["topic"] or next((t for t in self.ch if t in msg), None)
        elif stage == "analyze":
            m = ANALYSIS_RE.match(msg)
            if m:
                src = m["src"]
                n.update(kind="llm", title="LLM analysis" if src.startswith("ollama") else "Rule-based analysis (LLM unavailable)",
                         body=m["exp"], fields={"attack type": m["type"], "severity": m["sev"],
                                                "suggested action": m["act"], "source": src})
            else:
                n.update(kind="info", title="Analysing incident", body=msg)
        elif stage == "safety":
            if msg.startswith("APPROVED"):
                n.update(kind="good", title="Safety layer approved", body=msg.split(": ", 1)[-1].replace("_", " "))
            elif msg.startswith("REJECTED"):
                n.update(kind="warning", title="Safety layer rejected the proposal", body=msg.split(": ", 1)[-1])
            elif msg.startswith("note:"):
                n.update(kind="info", title="Safety policy", body=msg[5:].strip())
            else:
                n.update(kind="info", title="Safety layer", body=msg)
        elif stage == "mitigate":
            n.update(kind="action", title="Data stream isolated", body=msg.replace("Local applied ", "Twin executor applied "))
        elif stage == "verify":
            if "protection in place" in msg:
                n.update(kind="good", title="Last trusted state frozen", body=msg)
            elif "protection succeeded" in msg:
                n.update(kind="good", title="Recovered and re-synchronised", body=msg)
            elif "resumed" in msg:
                n.update(kind="critical", title="Attack resumed - isolated again", body=msg)
            elif "transient" in msg:
                n.update(kind="info", title="False alarm dismissed", body=msg)
            else:
                n.update(kind="info", title="Verification", body=msg)
        elif stage == "recover":
            n.update(kind="action", title="Channel released - probation", body=msg)
        elif stage == "escalate":
            n.update(kind="critical", title="Escalated to a human", body=msg)
        elif stage == "monitor":
            n.update(kind="info", title="Back to monitoring" if "closed" in msg else "Monitoring", body=msg)
        self.note_seq += 1
        n["seq"] = self.note_seq
        return n

    def _poll(self):
        tick = 0
        while True:
            try:
                events = self._get("/events?limit=400")
                with self.lock:
                    self.agent_ok = True
                    for ev in events:
                        key = (ev.get("ts"), ev.get("stage"), ev.get("incident"), ev.get("msg"))
                        if key in self.seen_events:
                            continue
                        self.seen_events.append(key)
                        self.notes.appendleft(self._note(ev))
                if tick % 3 == 0:
                    inc = self._get("/incidents?limit=0")
                    rows = []
                    for s in inc.get("active", []) + list(reversed(inc.get("closed", []))):
                        an, act = s.get("analysis") or {}, s.get("action") or {}
                        rows.append({"id": s["id"], "topic": s["sensor_id"].split(" ", 1)[-1], "status": s["status"],
                                     "attack_type": an.get("attack_type") or (max(s["votes"], key=s["votes"].get) if s.get("votes") else None),
                                     "severity": an.get("severity"),
                                     "action": act.get("action") if (an or s["status"] not in ("open", "analyzing", "dismissed")) else None,
                                     "suggested": an.get("recommended_action"),
                                     "explanation": an.get("explanation") or (act.get("reason") if s["status"] in
                                                    ("rejected", "escalated", "escalated_closed") else None),
                                     "source": an.get("source"), "readings": s.get("readings"),
                                     "suspicious": s.get("suspicious_readings"), "requarantines": s.get("requarantines")})
                    with self.lock:
                        self.incidents = rows
                if tick % 15 == 0:
                    llm = self._get("/health/llm")
                    with self.lock:
                        self.llm = llm
            except Exception:
                with self.lock:
                    self.agent_ok = False
            tick += 1
            time.sleep(2)

    # ------------------------------------------------------------------ one JSON for the page
    def snapshot(self):
        with self.lock:
            chans = [{k: (list(v) if k == "points" else v) for k, v in c.items()} for c in self.ch.values()]
            prot = [c for c in chans if c["protected"]]
            inc_status = Counter(i["status"] for i in self.incidents)
            return {"meta": self.meta, "processed": self.processed, "elapsed": time.time() - self.started,
                    "finished": self.finished, "agent_ok": self.agent_ok, "llm": self.llm,
                    "kpi": {"checked": sum(c["received"] for c in prot), "held": sum(c["held"] for c in prot),
                            "quarantined": sum(c["status"] == "quarantined" for c in prot),
                            "active": sum(1 for i in self.incidents if i["status"] in
                                          ("open", "analyzing", "quarantined", "probation", "rejected", "alert_only", "escalated")),
                            "alerts": len(self.alert_ids),
                            "analyses": sum(1 for i in self.incidents if i["source"]),
                            "llm_analyses": sum(1 for i in self.incidents if (i["source"] or "").startswith("ollama")),
                            "resolved": inc_status.get("resolved", 0), "escalated": inc_status.get("escalated", 0)
                            + inc_status.get("escalated_closed", 0)},
                    "channels": chans, "alerts": list(self.alerts)[:60], "notes": list(self.notes)[:250],
                    "incidents": self.incidents[:300]}


class _Handler(BaseHTTPRequestHandler):
    monitor = None

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(200, (HERE / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/state":
            self._send(200, json.dumps(self.monitor.snapshot()).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")


def start_dashboard(monitor, host="127.0.0.1", port=8050):
    """Starts the page server and the agent poller in background threads. Returns the URL."""
    _Handler.monitor = monitor
    server = ThreadingHTTPServer((host, port), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=monitor._poll, daemon=True).start()
    return f"http://{host}:{port}"
