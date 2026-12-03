"""
Scores a run of the Agentic Digital Twin Guardian and writes the result tables of the paper.

    python evaluate_agent.py run_log.jsonl --agent http://127.0.0.1:8000

run_log.jsonl is written by digital_twin.py (one line per reading checked by the agent, with the ground truth).
The test part: train_agent.py trains the detector only on the first part of the capture (--test-from 0.6) and
writes the cut-off time; the agent reports it in /health. Tables 2-6 are computed on the readings AFTER the
cut-off only (data the detector never saw). Without a cut-off the whole run is scored and a warning is printed.

Tables
  1  Dataset and scenario
  2  Detection performance          XGBoost only vs. the proposed agentic AI
  3  Performance per attack type
  4  Response time
  5  Protection of the digital twin  no defence vs. XGBoost filter only vs. the proposed agentic AI
  6  Results per attack campaign
  7  Agent and LLM behaviour         (needs --agent)

Writes evaluation_report.html (the tables, ready to copy into Word), evaluation_report.json and
evaluation_tables.csv.
"""
import argparse
import csv
import json
import math
import os
import statistics
import sys
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

TYPES = ["bias_offset", "replay", "stealthy_fdi"]
TYPE_NAME = {"bias_offset": "Bias offset", "replay": "Replay", "stealthy_fdi": "Stealthy drift"}
CAMPAIGN_GAP_S = 120          # used only when the log has no campaign id
CONTAINED = 0.95              # a campaign is contained when >= 95 % of its attacked readings never reached the twin
MARGIN_S = 300                # an incident up to 5 min after a campaign still belongs to it

nan = float("nan")
mean = lambda x: statistics.fmean(x) if x else nan                     # noqa: E731
ratio = lambda a, b: a / b if b else nan                                # noqa: E731


# ------------------------------------------------------------------------------------------- loading
def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass                                  # last line of an interrupted run
    if not rows:
        raise SystemExit(f"{path} has no readings. Run digital_twin.py first (EVAL_LOG_FILE = 'run_log.jsonl').")
    rows.sort(key=lambda r: r["ts"])
    rem = Path(path).with_name(Path(path).stem + ".removed.json")      # written by digital_twin.py at the end
    removed = set()
    if rem.exists():
        for topic, ts in json.loads(rem.read_text(encoding="utf-8")):
            removed.add((topic, round(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp(), 3)))
    rst = Path(path).with_name(Path(path).stem + ".restored.json")     # held readings put back after verification
    restored = set()
    if rst.exists():
        for topic, ts in json.loads(rst.read_text(encoding="utf-8")):
            restored.add((topic, round(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp(), 3)))
    for r in rows:
        r["is_attack"] = r["label"] != "normal"
        r["flag"] = r.get("decision") == "suspicious"    # XGBoost said "attack"
        r["restored"] = (r["sensor_id"].split(" ", 1)[-1], round(r["ts"], 3)) in restored   # held, then put back
        dropped = bool(r.get("dropped"))                  # accepted, but inside a window already rolled back
        r["held"] = not r.get("applied", True) and not r["restored"] and not dropped   # never reached the twin
        r["removed"] = dropped or (r["sensor_id"].split(" ", 1)[-1], round(r["ts"], 3)) in removed   # rolled back
    return rows


def agent_get(url, key, path):
    req = urllib.request.Request(url.rstrip("/") + path, headers={"X-API-Key": key} if key else {})
    return json.loads(urllib.request.urlopen(req, timeout=15).read())


def campaigns(rows):
    """Attack campaigns: by campaign id when the log has it, else by type and time gaps."""
    groups = {}
    if any(r.get("campaign") for r in rows):
        for r in rows:
            if r["is_attack"] and r.get("campaign"):
                groups.setdefault(r["campaign"], []).append(r)
    else:
        k, last = 0, None
        for r in rows:
            if not r["is_attack"]:
                continue
            if last is None or r["label"] != last["label"] or r["ts"] - last["ts"] > CAMPAIGN_GAP_S:
                k += 1
            groups.setdefault(f"C{k:03d}", []).append(r)
            last = r
    out = []
    for cid, rs in sorted(groups.items(), key=lambda kv: kv[1][0]["ts"]):
        out.append({"id": cid, "type": Counter(r["label"] for r in rs).most_common(1)[0][0],
                    "t0": rs[0]["ts"], "t1": rs[-1]["ts"], "rows": rs, "sensors": sorted({r["sensor_id"] for r in rs})})
    return out


# ------------------------------------------------------------------------------------------- metrics
def confusion(rows, pred):
    tp = sum(1 for r in rows if r["is_attack"] and pred(r))
    fp = sum(1 for r in rows if not r["is_attack"] and pred(r))
    fn = sum(1 for r in rows if r["is_attack"] and not pred(r))
    tn = len(rows) - tp - fp - fn
    p, rc = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {"accuracy": ratio(tp + tn, len(rows)), "precision": p, "recall": rc,
            "f1": 2 * p * rc / (p + rc) if p == p and rc == rc and p + rc else nan,
            "fpr": ratio(fp, fp + tn), "fnr": ratio(fn, fn + tp), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def filter_only_twin(rows):
    """Twin value of every reading if the twin simply skipped the readings XGBoost flagged (no agent)."""
    last, out = {}, {}
    for i, r in enumerate(rows):
        if not r["flag"] or r["sensor_id"] not in last:
            last[r["sensor_id"]] = r["value"]
        out[i] = last[r["sensor_id"]]
    return out


def table_rows(R):
    """All tables as (title, header, rows) - used for the console, the HTML and the CSV."""
    pc = lambda x: "—" if x is None or x != x else f"{100 * x:.2f}%"          # noqa: E731
    f3 = lambda x: "—" if x is None or x != x else f"{x:.3f}"                  # noqa: E731
    f1 = lambda x, u="": "—" if x is None or x != x else f"{x:,.1f}{u}"        # noqa: E731
    T = []
    d = R["dataset"]
    T.append(("Table 1. Dataset and attack scenario",
              ["Dataset", "Device", "Channels", "Readings", "Test readings", "Attack campaigns (test)", "Attacked readings (test)"],
              [["DataSense CIC IIoT 2025 + injected FDI", d["device"], d["channels"], f"{d['readings']:,}", f"{d['test_readings']:,}",
                " · ".join(f"{TYPE_NAME[t]} {d['campaigns_test'].get(t, 0)}" for t in TYPES),
                f"{d['attacked_test']:,} ({pc(d['attacked_share'])})"]]))
    T.append(("Table 2. Detection performance on unseen data",
              ["Method", "Accuracy", "Precision", "Recall", "F1-score", "FPR", "FPR outside attacks", "FNR"],
              [[name, pc(m["accuracy"]), f3(m["precision"]), f3(m["recall"]), f3(m["f1"]), pc(m["fpr"]), pc(m["fpr_calm"]), pc(m["fnr"])]
               for name, m in (("XGBoost only", R["detection"]["xgboost"]), ("Proposed Agentic AI", R["detection"]["agent"]))]))
    T.append(("Table 3. Performance per attack type",
              ["Attack type", "Readings", "Detected by XGBoost", "Kept out of the twin by the agent", "Type accuracy"],
              [[TYPE_NAME[t], f"{x['readings']:,}", pc(x["xgb_recall"]), pc(x["agent_recall"]), pc(x["type_accuracy"])]
               for t, x in R["per_type"].items()]))
    rt = R["response"]
    T.append(("Table 4. Response time",
              ["Stage", "Average", "Median"],
              [["Agent decision per reading (cloud)", f1(rt["agent_ms"]["mean"], " ms"), f1(rt["agent_ms"]["median"], " ms")],
               [f"Request round trip through the SSH tunnel ({rt['batch']} reading(s) per request)", f1(rt["rtt_ms"]["mean"], " ms"), f1(rt["rtt_ms"]["median"], " ms")],
               ["Throughput (readings per second)", f1(rt["throughput"]), "—"],
               ["LLM analysis of an incident", f1(rt["llm_s"]["mean"], " s"), f1(rt["llm_s"]["median"], " s")],
               ["Attack start → first detection (data time)", f1(rt["detect_s"]["mean"], " s"), f1(rt["detect_s"]["median"], " s")],
               ["Attack start → channel isolated (data time)", f1(rt["isolate_s"]["mean"], " s"), f1(rt["isolate_s"]["median"], " s")]]))
    p = R["protection"]
    T.append(("Table 5. Protection of the digital twin",
              ["Metric", "No defence", "XGBoost filter only", "Proposed Agentic AI"],
              [["Attacked readings reaching the twin", pc(1.0), pc(p["filter"]["leak"]), pc(p["agent"]["leak"])],
               ["Attacked readings left in the twin after rollback", pc(1.0), pc(p["filter"]["left"]), pc(p["agent"]["left"])],
               ["Twin error during attacks (MAE, in channel SDs)", f3(p["none"]["mae"]), f3(p["filter"]["mae"]), f3(p["agent"]["mae"])],
               ["Campaigns contained", pc(0.0), pc(p["filter"]["contained"]), pc(p["agent"]["contained"])],
               ["Normal readings held (all)", pc(0.0), pc(p["filter"]["normal_held"]), pc(p["agent"]["normal_held"])],
               ["Normal readings held outside attacks (availability cost)", pc(0.0), pc(p["filter"]["calm_held"]), pc(p["agent"]["calm_held"])],
               ["Held readings restored after verification (normal / attacked)", "-", "-",
                f'{p["agent"].get("restored_normal", 0):,} / {p["agent"].get("restored_attack", 0):,}']]))
    T.append(("Table 6. Results per attack campaign (test part)",
              ["Campaign", "Attack type", "Start (UTC)", "Readings", "Detected", "Delay (s)", "Coverage", "Blocked", "Predicted type"],
              [[c["id"], TYPE_NAME.get(c["type"], c["type"]), c["start"], f"{c['readings']:,}", "Yes" if c["detected"] else "No",
                f1(c["delay_s"]), pc(c["coverage"]), pc(c["blocked"]),
                TYPE_NAME.get(c["predicted"], c["predicted"] or "—") + (" ✓" if c["type_ok"] else "")] for c in R["campaigns"]]))
    a = R.get("agent")
    if a:
        T.append(("Table 7. Agent and LLM behaviour (whole run)",
                  ["Incidents", "Attack events explained (LLM)", "LLM proposal = action", "Kept by the safety rules instead", "Escalated to a human",
                   "Re-isolated", "False incidents per hour"],
                  [[a["incidents"], f"{a['llm']} ({pc(ratio(a['llm'], a['analysed']))})", a["kept"], a["changed"], a["escalated"],
                    a["requarantines"], f"{R['false_incidents_per_hour']:.2f}"]]))
    q = R.get("llm_quality")
    if q and q["explained"]:
        T.append(("Table 8. Quality of the LLM explanations (whole run)",
                  ["Metric", "Value"],
                  [["Attack events explained by the LLM", f"{q['explained']}"],
                   ["Valid structured answers (type, severity, action, text)", pc(q["valid"])],
                   [f"Attack type correct (vs. ground truth, {q['real']} real attacks)", pc(q["type_ok"])],
                   ["Agreement with the detector's attack type", pc(q["agree_detector"])],
                   ["Explanation cites the right evidence (keyword check)", pc(q["grounded"])],
                   ["Real attacks rated high severity", pc(q["high_sev"])],
                   ["Proposed action = safety-rule action", pc(q["action_agree"])],
                   ["Median time per explanation", f"{q['latency_median']:.1f} s"]]))
    return T


# ------------------------------------------------------------------------------------------- main
# words an explanation of each attack type should use (it names the evidence the agent saw)
EVIDENCE_WORDS = {"bias_offset": ("offset", "shift", "bias", "constant", "deviat", "jump", "higher", "lower", "baseline"),
                  "replay": ("replay", "repeat", "earlier", "recorded", "old ", "previous", "duplicate", "same sequence"),
                  "stealthy_fdi": ("drift", "gradual", "slow", "stealth", "trend", "creep", "subtle", "small")}


def evaluate(rows, cutoff, agent):
    test = [r for r in rows if cutoff is None or r["ts"] >= cutoff]
    camps_all = campaigns(rows)
    camps = [c for c in camps_all if cutoff is None or c["t0"] >= cutoff]
    att = [r for r in test if r["is_attack"]]
    R = {"cutoff_ts": cutoff,
         "dataset": {"device": rows[0]["sensor_id"].split(" ", 1)[0], "channels": len({r["sensor_id"] for r in rows}),
                     "readings": len(rows), "test_readings": len(test), "attacked_test": len(att),
                     "attacked_share": ratio(len(att), len(test)),
                     "campaigns_test": dict(Counter(c["type"] for c in camps))}}
    # table 2: the detector alone (its verdict) vs. what the agent let through (holds incl. quarantine)
    R["detection"] = {"xgboost": confusion(test, lambda r: r["flag"]), "agent": confusion(test, lambda r: r["held"] or r["removed"])}
    # readings inside a campaign that the attacker did not change are labelled "normal" but come from the compromised
    # device; holding them is right, so the false-positive rate is also given on the readings outside the attacks
    win_all = [(c["t0"], c["t1"] + MARGIN_S) for c in camps_all]
    calm_all = [r for r in test if not r["is_attack"] and not any(a_ <= r["ts"] <= b_ for a_, b_ in win_all)]
    R["detection"]["xgboost"]["fpr_calm"] = ratio(sum(r["flag"] for r in calm_all), len(calm_all))
    R["detection"]["agent"]["fpr_calm"] = ratio(sum(r["held"] for r in calm_all), len(calm_all))
    # table 3 - per attack type: what XGBoost flags, and what the agent kept out of the twin (held or rolled back).
    # (no per-type F1: a false alarm has no attack type, so a per-type precision is not defined)
    normals = [r for r in test if not r["is_attack"]]
    fp = sum(r["held"] for r in normals)
    R["per_type"] = {}
    for t in TYPES:
        sub = [r for r in test if r["label"] == t]
        typed = [r for r in sub if r["flag"] and r.get("attack_type")]
        R["per_type"][t] = {"readings": len(sub), "xgb_recall": ratio(sum(r["flag"] for r in sub), len(sub)),
                            "agent_recall": ratio(sum(r["held"] or r["removed"] for r in sub), len(sub)),
                            "type_accuracy": ratio(sum(r["attack_type"] == t for r in typed), len(typed))}
    # table 6 (+ parts of 4 and 5)
    tw = filter_only_twin(rows)
    idx = {id(r): i for i, r in enumerate(rows)}
    R["campaigns"], det_delays, iso_delays = [], [], []
    for c in camps:
        rs = c["rows"]
        first = next((r for r in rs if r["flag"]), None)
        votes = Counter(r.get("attack_type") for r in rs if r["flag"] and r.get("attack_type"))
        pred = votes.most_common(1)[0][0] if votes else None
        iso = next((r for r in rows if c["t0"] <= r["ts"] <= c["t1"] + MARGIN_S and r["sensor_id"] in c["sensors"]
                    and r.get("quarantined_twin")), None)
        if first:
            det_delays.append(first["ts"] - c["t0"])
        if iso:
            iso_delays.append(iso["ts"] - c["t0"])
        R["campaigns"].append({"id": c["id"], "type": c["type"],
                               "start": datetime.fromtimestamp(c["t0"], timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                               "readings": len(rs), "detected": bool(first), "delay_s": first["ts"] - c["t0"] if first else None,
                               "coverage": ratio(sum(r["flag"] for r in rs), len(rs)),
                               "blocked": ratio(sum(r["held"] or r["removed"] for r in rs), len(rs)),   # never reached, or rolled back
                               "blocked_filter": ratio(sum(r["flag"] for r in rs), len(rs)),
                               "predicted": pred, "type_ok": pred == c["type"]})
    # table 5 - twin error in units of each channel's own standard deviation, so pressure (Pa) and temperature (°C)
    # weigh the same
    sd = {}
    for s_ in {r["sensor_id"] for r in rows}:
        v = [r["physical_true"] for r in rows if r["sensor_id"] == s_]
        sd[s_] = statistics.pstdev(v) or 1.0
    err = {"none": [], "filter": [], "agent": []}
    for r in att:
        k = sd[r["sensor_id"]]
        err["none"].append(abs(r["value"] - r["physical_true"]) / k)
        err["filter"].append(abs(tw[idx[id(r)]] - r["physical_true"]) / k)
        if r.get("twin_value") is not None:
            err["agent"].append(abs(r["twin_value"] - r["physical_true"]) / k)
    n_c = len(R["campaigns"])
    windows_t = [(c["t0"], c["t1"] + MARGIN_S) for c in camps]
    calm = [r for r in normals if not any(a_ <= r["ts"] <= b_ for a_, b_ in windows_t)]
    R["protection"] = {
        "none": {"mae": mean(err["none"])},
        "filter": {"leak": ratio(sum(not r["flag"] for r in att), len(att)), "mae": mean(err["filter"]),
                   "left": ratio(sum(not r["flag"] for r in att), len(att)),
                   "calm_held": ratio(sum(r["flag"] for r in calm), len(calm)),
                   "contained": ratio(sum(c["blocked_filter"] >= CONTAINED for c in R["campaigns"]), n_c),
                   "normal_held": ratio(sum(r["flag"] for r in normals), len(normals))},
        "agent": {"leak": ratio(sum(not r["held"] for r in att), len(att)), "mae": mean(err["agent"]),
                  "left": ratio(sum(not r["held"] and not r["removed"] for r in att), len(att)),
                  "calm_held": ratio(sum(r["held"] for r in calm), len(calm)),
                  "contained": ratio(sum(c["blocked"] >= CONTAINED for c in R["campaigns"]), n_c),
                  "normal_held": ratio(fp, len(normals)),
                  "restored_normal": sum(r["restored"] for r in normals), "restored_attack": sum(r["restored"] for r in att)}}
    # table 4
    stat = lambda xs: {"mean": mean(xs), "median": statistics.median(xs) if xs else nan, "n": len(xs)}   # noqa: E731
    llm = [((s.get("analysis") or {}).get("latency_s")) for s in (agent or {}).get("rows", []) if not s.get("parent")]
    R["response"] = {"agent_ms": stat([r["agent_ms"] for r in test if r.get("agent_ms") is not None]),
                     "rtt_ms": stat([r["rtt_ms"] for r in test if r.get("rtt_ms") is not None]),
                     "batch": int(statistics.median([r.get("batch") or 1 for r in test])) if test else 1,
                     "throughput": ratio(sum(1 for r in test if r.get("rtt_ms")), sum(r["rtt_ms"] / (r.get("batch") or 1) / 1000
                                                                                    for r in test if r.get("rtt_ms"))),
                     "llm_s": stat([float(x) for x in llm if isinstance(x, (int, float))]),
                     "detect_s": stat(det_delays), "isolate_s": stat(iso_delays)}
    # false incidents: alerts that started outside every campaign window (whole run)
    windows = [(c["t0"] - 5, c["t1"] + MARGIN_S) for c in camps_all]
    first_seen = {}
    for r in rows:
        if r.get("alert_id") and r["alert_id"] not in first_seen:
            first_seen[r["alert_id"]] = r["ts"]
    hours = (rows[-1]["ts"] - rows[0]["ts"]) / 3600
    R["false_incidents_per_hour"] = ratio(sum(not any(a <= t <= b for a, b in windows) for t in first_seen.values()), hours)
    # table 7
    if agent:
        rs = agent["rows"]
        an = [s for s in rs if s.get("analysis") and not s.get("parent")]      # one LLM analysis per attack event
        both = [s for s in an if s.get("action")]
        R["agent"] = {"incidents": len(rs), "analysed": len(an),
                      "llm": sum((s["analysis"].get("source") or "").startswith("ollama") for s in an),
                      "kept": sum(s["analysis"].get("recommended_action") == s["action"].get("action") for s in both),
                      "changed": sum(s["analysis"].get("recommended_action") != s["action"].get("action") for s in both),
                      "escalated": sum(s.get("status") in ("escalated", "escalated_closed") for s in rs),
                      "requarantines": sum(s.get("requarantines") or 0 for s in rs)}
        # table 8 - quality of the LLM's explanations (one per attack event). The true attack type is the campaign
        # the incident started in; an incident outside every campaign is a false alarm the LLM still had to explain.
        def true_type(iid):
            t = first_seen.get(iid)
            return next((c["type"] for c in camps_all if t is not None and c["t0"] - 5 <= t <= c["t1"] + MARGIN_S), None)
        llm_rows = [s for s in an if (s["analysis"].get("source") or "").startswith("ollama")]
        ex = []
        for s in llm_rows:
            a_ = s["analysis"]
            votes = s.get("votes") or {}
            det = max(votes, key=votes.get) if votes else None
            tt = true_type(s.get("id"))
            text = (a_.get("explanation") or "").lower()
            valid = (a_.get("attack_type") in TYPES and a_.get("severity") in ("low", "medium", "high")
                     and a_.get("recommended_action") in ("quarantine_channel", "quarantine_and_rollback", "alert_only")
                     and len(text) >= 20)
            ex.append({"id": s.get("id"), "sensor": s.get("sensor_id"), "true": tt, "llm": a_.get("attack_type"),
                       "detector": det, "severity": a_.get("severity"), "action": a_.get("recommended_action"),
                       "rules": (s.get("action") or {}).get("action"), "valid": valid,
                       "grounded": bool(tt) and any(k in text for k in EVIDENCE_WORDS.get(tt, ())),
                       "latency_s": a_.get("latency_s"), "explanation": a_.get("explanation") or ""})
        real = [e for e in ex if e["true"]]
        lat = [float(e["latency_s"]) for e in ex if isinstance(e["latency_s"], (int, float))]
        R["llm_quality"] = {"explained": len(ex), "valid": ratio(sum(e["valid"] for e in ex), len(ex)),
                            "real": len(real), "type_ok": ratio(sum(e["llm"] == e["true"] for e in real), len(real)),
                            "agree_detector": ratio(sum(e["llm"] == e["detector"] for e in ex if e["detector"]),
                                                    sum(1 for e in ex if e["detector"])),
                            "grounded": ratio(sum(e["grounded"] for e in real), len(real)),
                            "high_sev": ratio(sum(e["severity"] == "high" for e in real), len(real)),
                            "action_agree": ratio(sum(e["action"] == e["rules"] for e in ex if e["rules"]),
                                                  sum(1 for e in ex if e["rules"])),
                            "latency_median": statistics.median(lat) if lat else nan, "rows": ex}
    return R


def confusion_svg(panels):
    """Confusion matrices side by side (rows = actual, columns = predicted), like the figures in papers.
    panels: [(title, tp, fp, fn, tn)]. Pure SVG: opens in a browser and can be inserted into Word."""
    W, H, cell, ox, oy = 360, 330, 120, 80, 40
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W * len(panels)}" height="{H + 30}" viewBox="0 0 {W * len(panels)} {H + 30}" '
           'font-family="Arial, Helvetica, sans-serif">', f'<rect width="{W * len(panels)}" height="{H + 30}" fill="#ffffff"/>']
    for k, (title, tp, fp, fn, tn) in enumerate(panels):
        x0 = k * W + ox
        cells = [[tn, fp], [fn, tp]]
        hi = max(tn, fp, fn, tp) or 1
        out.append(f'<text x="{x0 + cell}" y="{oy - 14}" text-anchor="middle" font-size="15" font-weight="bold">{title}</text>')
        for i in range(2):
            for j in range(2):
                v = cells[i][j]
                a = 0.12 + 0.88 * (v / hi) ** 0.5
                light = a < 0.55
                out.append(f'<rect x="{x0 + j * cell}" y="{oy + i * cell}" width="{cell}" height="{cell}" fill="#1f3a6e" fill-opacity="{a:.3f}" stroke="#ffffff"/>')
                out.append(f'<text x="{x0 + j * cell + cell / 2}" y="{oy + i * cell + cell / 2 + 6}" text-anchor="middle" font-size="17" '
                           f'fill="{"#111111" if light else "#ffffff"}">{v:,}</text>')
        for j, lab in enumerate(("Normal", "Attack")):
            out.append(f'<text x="{x0 + j * cell + cell / 2}" y="{oy + 2 * cell + 22}" text-anchor="middle" font-size="14">{lab}</text>')
            out.append(f'<text x="{x0 - 12}" y="{oy + j * cell + cell / 2}" text-anchor="middle" font-size="14" '
                       f'transform="rotate(-90 {x0 - 12} {oy + j * cell + cell / 2})">{lab}</text>')
        out.append(f'<text x="{x0 + cell}" y="{oy + 2 * cell + 44}" text-anchor="middle" font-size="13">Predicted</text>')
        out.append(f'<text x="{x0 - 40}" y="{oy + cell}" text-anchor="middle" font-size="13" transform="rotate(-90 {x0 - 40} {oy + cell})">Actual</text>')
    out.append("</svg>")
    return "".join(out)


def matrices(R):
    x, a = R["detection"]["xgboost"], R["detection"]["agent"]
    return confusion_svg([("XGBoost only", x["tp"], x["fp"], x["fn"], x["tn"]),
                          ("Proposed Agentic AI", a["tp"], a["fp"], a["fn"], a["tn"])])


def write_html(R, tables, path, source):
    cut = R["cutoff_ts"]
    note = (f"Tables 2–6: readings after {datetime.fromtimestamp(cut, timezone.utc):%Y-%m-%d %H:%M} UTC only (never seen in training)."
            if cut else "Warning: no train/test cut-off found — the whole run is scored, including data the detector was trained on.")
    fig = (f'<h2>Figure 1. Confusion matrices on the test part (actual vs. predicted)</h2><div style="text-align:center">{matrices(R)}</div>'
           '<p style="font:13px Arial,sans-serif;color:#555;text-align:center">Agentic AI: a reading counts as "Attack" when the agent kept it out of the twin '
           '(held, or removed by a rollback).</p>')
    body = "".join(
        f"<h2>{t}</h2><table><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr>"
        + "".join("<tr" + (' class="ours"' if str(row[0]).startswith("Proposed") else "") + ">"
                  + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows) + "</table>"
        for t, head, rows in tables)
    body = body.replace("<h2>Table 3.", fig + "<h2>Table 3.", 1)
    Path(path).write_text(f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Evaluation · Agentic Digital Twin Guardian</title>
<style>body{{margin:0;background:#f4f5f7;font:15px/1.5 "Times New Roman",Times,serif;color:#111}} .w{{max-width:1050px;margin:0 auto;padding:32px;background:#fff;min-height:100vh}}
h1{{font:700 24px Arial,sans-serif;margin:0 0 4px}} .n{{font:13px Arial,sans-serif;color:#555;margin-bottom:24px}} h2{{font-size:16px;margin:28px 0 8px;text-align:center}}
table{{border-collapse:collapse;margin:0 auto;font-size:15px}} th,td{{border:1px solid #000;padding:5px 12px;text-align:left}} th{{font-weight:700}}
tr.ours td{{font-weight:700}}</style></head><body><div class="w"><h1>Agentic Digital Twin Guardian — Evaluation</h1>
<div class="n">{source} · {R["dataset"]["readings"]:,} readings · generated {datetime.now():%Y-%m-%d %H:%M} · {note}</div>{body}</div></body></html>''', encoding="utf-8")


def clean(o):
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", default="run_log.jsonl")
    ap.add_argument("--agent", help="cloud agent through the tunnel, e.g. http://127.0.0.1:8000 (cut-off + table 7)")
    ap.add_argument("--key", default=os.getenv("AGENT_API_KEY", ""))
    ap.add_argument("--cutoff", help="test part starts at this UTC time, e.g. 2025-09-09T21:21:00 (else asked from the agent)")
    ap.add_argument("--incidents", help="JSON file with the agent's incidents (instead of asking a running agent)")
    ap.add_argument("--out", default="evaluation_report")
    a = ap.parse_args()
    keys = Path(__file__).resolve().parent / ".dtg_keys"                # made by run_twin.ps1
    if a.agent and not a.key and keys.exists():
        a.key = keys.read_text(encoding="ascii").split()[0]

    rows = load(a.log)
    cutoff, agent = None, None
    if a.cutoff:
        cutoff = datetime.fromisoformat(a.cutoff.replace("Z", "")).replace(tzinfo=timezone.utc).timestamp()
    if a.agent:
        try:
            cutoff = cutoff or agent_get(a.agent, a.key, "/health").get("eval_cutoff_ts")
            inc = agent_get(a.agent, a.key, "/incidents?limit=0")
            agent = {"rows": inc.get("active", []) + inc.get("closed", [])}
        except Exception as e:
            print(f"(agent not reachable, table 7 skipped: {e})", file=sys.stderr)
    if a.incidents and agent is None:
        inc = json.loads(Path(a.incidents).read_text(encoding="utf-8"))
        agent = {"rows": inc.get("active", []) + inc.get("closed", [])}
    if cutoff is None:
        print("WARNING: no train/test cut-off (train with --test-from 0.6, or pass --cutoff). Scoring the whole run.\n")

    R = evaluate(rows, cutoff, agent)
    tables = table_rows(R)
    for title, head, trows in tables:                                   # console
        w = [max(len(str(x)) for x in col) for col in zip(head, *trows)]
        print(f"\n{title}\n" + "  ".join(str(h).ljust(n) for h, n in zip(head, w)))
        for row in trows:
            print("  ".join(str(v).ljust(n) for v, n in zip(row, w)))
    write_html(R, tables, a.out + ".html", a.log)
    Path("confusion_matrix.svg").write_text(matrices(R), encoding="utf-8")
    Path(a.out + ".json").write_text(json.dumps(clean(R), indent=2, default=str), encoding="utf-8")
    with open("evaluation_tables.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        for title, head, trows in tables:
            wr.writerow([title]); wr.writerow(head); wr.writerows(trows); wr.writerow([])
    extra = ""
    q = R.get("llm_quality")
    if q and q["rows"]:
        # every LLM explanation, with empty columns the team fills in (human rating, 1 = poor ... 5 = excellent)
        with open("llm_explanations.csv", "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.writer(f)
            wr.writerow(["Incident", "Sensor", "True attack type", "LLM attack type", "Severity", "LLM action",
                         "Rules action", "Explanation", "Clarity (1-5)", "Correctness (1-5)", "Usefulness (1-5)"])
            for e in q["rows"]:
                wr.writerow([e["id"], e["sensor"], TYPE_NAME.get(e["true"], "false alarm") if e["true"] else "false alarm",
                             TYPE_NAME.get(e["llm"], e["llm"]), e["severity"], e["action"], e["rules"], e["explanation"], "", "", ""])
        extra = ", llm_explanations.csv"
    print(f"\nwritten: {a.out}.html, {a.out}.json, evaluation_tables.csv, confusion_matrix.svg{extra}")


if __name__ == "__main__":
    main()
