import threading
import time
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone

ALLOWED_ACTIONS = {"quarantine_channel", "quarantine_and_rollback"}


def _epoch(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


class LocalExecutor:
    def __init__(self, twin=None):
        self.twin = twin
        self.quarantined, self.held, self.audit = {}, defaultdict(int), []
        self.removed = []          # (topic, timestamp) of every accepted record a rollback took out of the twin
        self.windows = defaultdict(list)   # sensor_id -> [(from_ts, until_ts)] rolled-back windows
        self.restored = []         # (topic, timestamp) of every held reading put back into the twin after verification

    def _lock(self):
        lock = getattr(self.twin, "lock", None)
        return lock if lock is not None else nullcontext()

    @staticmethod
    def topic_of(sensor_id):
        return sensor_id.split(" ", 1)[1] if " " in sensor_id else sensor_id

    def is_quarantined(self, sensor_id):
        return sensor_id in self.quarantined

    def rolled_back(self, sensor_id, ts):
        """True if a reading of this time was inside a window the agent rolled back. In fast mode the twin can still
        be applying readings of that window (decided before the rollback) when the command arrives: they are dropped."""
        return any(a <= ts <= b for a, b in self.windows.get(sensor_id, ()))

    def note_held(self, sensor_id):
        self.held[sensor_id] += 1

    def reset(self):
        with self._lock():
            self.quarantined.clear()
            self.windows.clear()
            self.held.clear()
            self.audit.clear()

    def _snapshot(self, sensor_id):
        rec = self.twin.state.get(self.topic_of(sensor_id)) if self.twin is not None else None
        return {"sensor_id": sensor_id, "quarantined": sensor_id in self.quarantined,
                "twin_value": float(rec["mqtt"]["message_value"]) if rec else None,
                "twin_ts": _epoch(rec["@timestamp"]) if rec else None,
                "held_count": self.held[sensor_id]}

    def _rollback(self, topic, from_ts):
        """Remove the topic's accepted records with timestamp >= from_ts; the twin falls back to the one before."""
        if self.twin is None:
            return 0
        hist, remove = self.twin.history, []
        for i in range(len(hist) - 1, -1, -1):
            if _epoch(hist[i]["@timestamp"]) < from_ts:
                break
            if hist[i]["mqtt"]["topic"] == topic:
                remove.append(i)
        for i in remove:                       # indices are descending, so deleting is safe
            self.removed.append((topic, hist[i]["@timestamp"]))
            del hist[i]
        last = next((r for r in reversed(hist) if r["mqtt"]["topic"] == topic), None)
        if last is None:
            self.twin.state.pop(topic, None)
        else:
            self.twin.state[topic] = last
        return len(remove)

    def execute(self, cmd):
        action, sensor_id = cmd.get("action"), cmd.get("sensor_id")
        if action not in ALLOWED_ACTIONS:
            raise ValueError(f"action not allowed: {action}")
        if not sensor_id:
            raise ValueError("sensor_id is required")
        frm = (cmd.get("params") or {}).get("rollback_from_ts")
        if action == "quarantine_and_rollback" and frm is None:
            raise ValueError("rollback_from_ts is required")
        with self._lock():
            rolled = self._rollback(self.topic_of(sensor_id), float(frm)) if action == "quarantine_and_rollback" else 0
            if action == "quarantine_and_rollback":
                until = (cmd.get("params") or {}).get("until_ts")
                self.windows[sensor_id].append((float(frm), float(until) if until is not None else float("inf")))
            self.quarantined[sensor_id] = {"incident_id": cmd.get("incident_id"), "action": action, "since": time.time()}
            self.audit.append({"incident_id": cmd.get("incident_id"), "action": action, "sensor_id": sensor_id,
                               "rolled_back": rolled})
            return {**self._snapshot(sensor_id), "status": "applied", "action": action, "rolled_back": rolled}

    def release(self, sensor_id, incident_id=None):
        with self._lock():
            was = self.quarantined.pop(sensor_id, None) is not None
            self.audit.append({"incident_id": incident_id, "action": "release", "sensor_id": sensor_id})
            return {**self._snapshot(sensor_id), "status": "released", "was_quarantined": was}

    def state(self, sensor_id):
        with self._lock():
            return self._snapshot(sensor_id)

    def restore(self, sensor_id, readings, incident_id=None):
        """Put back held readings the agent verified as clean (deferred acceptance). Only for a released channel and
        never inside a rolled-back window. Records are inserted in time order; the channel's state moves to the
        newest one only if it is newer than what the twin holds."""
        topic, done = self.topic_of(sensor_id), 0
        with self._lock():
            if sensor_id in self.quarantined:
                return {**self._snapshot(sensor_id), "status": "refused", "reason": "channel still quarantined", "restored": 0}
            if self.twin is None:
                return {**self._snapshot(sensor_id), "status": "restored", "restored": 0}
            hist = self.twin.history
            for ts, value in sorted((float(t), float(v)) for t, v in readings):
                if self.rolled_back(sensor_id, ts):
                    continue
                iso = datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")
                rec = {"@timestamp": iso, "mqtt": {"topic": topic, "message_value": value}, "restored": True}
                lo, hi = 0, len(hist)                  # keep the history in time order (rollbacks rely on it)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if _epoch(hist[mid]["@timestamp"]) <= ts:
                        lo = mid + 1
                    else:
                        hi = mid
                hist.insert(lo, rec)
                cur = self.twin.state.get(topic)
                if cur is None or _epoch(cur["@timestamp"]) <= ts:
                    self.twin.state[topic] = rec
                self.restored.append((topic, iso))
                done += 1
            self.audit.append({"incident_id": incident_id, "action": "restore", "sensor_id": sensor_id, "restored": done})
            return {**self._snapshot(sensor_id), "status": "restored", "restored": done}


def build_app(executor, api_key=""):
    from typing import Optional
    from fastapi import Depends, FastAPI, Header, HTTPException
    from pydantic import BaseModel

    class Command(BaseModel):
        incident_id: str
        action: str
        sensor_id: str
        params: dict = {}

    class ReleaseReq(BaseModel):
        sensor_id: str
        incident_id: Optional[str] = None

    class RestoreReq(BaseModel):
        sensor_id: str
        incident_id: Optional[str] = None
        readings: list = []          # [[timestamp, value], ...]

    def check_key(x_api_key: Optional[str] = Header(default=None)):
        if api_key and x_api_key != api_key:
            raise HTTPException(401, "bad API key")

    app = FastAPI(title="Local Twin Executor")

    @app.get("/health")
    def health():
        return {"status": "ok", "twin_attached": executor.twin is not None, "quarantined": list(executor.quarantined)}

    @app.post("/execute", dependencies=[Depends(check_key)])
    def execute(cmd: Command):
        try:
            return executor.execute(cmd.model_dump())
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/release", dependencies=[Depends(check_key)])
    def release(req: ReleaseReq):
        return executor.release(req.sensor_id, req.incident_id)

    @app.post("/restore", dependencies=[Depends(check_key)])
    def restore(req: RestoreReq):
        return executor.restore(req.sensor_id, req.readings, req.incident_id)

    @app.get("/state", dependencies=[Depends(check_key)])
    def state(sensor_id: str):
        return executor.state(sensor_id)

    return app


def start_local_api(executor, host="127.0.0.1", port=8001, api_key="", extra=None):
    """Runs the Local FastAPI in a background thread of the twin process. Raises if it cannot start.
    extra(app) can add more routes (digital_twin.py uses it for the dashboard)."""
    import uvicorn
    app = build_app(executor, api_key)
    if extra is not None:
        extra(app)
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started or not thread.is_alive():
            break
        time.sleep(0.1)
    if not server.started:
        raise RuntimeError(f"Local FastAPI could not start on {host}:{port} (port already in use?)")
    return server


if __name__ == "__main__":
    print("This module is started by digital_twin.py (it needs the twin). Run:  python digital_twin.py")
