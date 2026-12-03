#!/usr/bin/env python3
"""
Trains the XGBoost detector used by security_agent.py.

    python train_agent.py --data data/attacked_whole-network3_campaigns.json

Writes to models/ (the folder security_agent.py reads):
    channel_stats.json   per-channel statistics (key = "<device> <topic>")
    xgb_noref.json       detector WITHOUT a physical reference  (the one used when USE_PHYSICAL_REFERENCE = False)
    xgb_ref.json         detector WITH a physical reference     (kept for compatibility, see the warning below)
    training_report.json metrics on held-out campaigns

How it works
  1. All readings are replayed in time order (the order digital_twin.py sends them) through the SAME
     ChannelState + DeviceBoard code the agent runs, so the features are exactly what the agent computes.
     The features depend only on the raw readings - never on the detector's own decisions - so there is no
     difference between training and run time.
  2. Evaluation is done on whole campaigns the model has never seen: one campaign of every attack type
     (plus the quiet period after it) is held out, the model is trained on the rest and scored on them.
  3. The final model is trained on the first part of the data in time only (--test-from, default 0.6 = the first
     60 % of the capture). The rest is never seen in training: evaluate_agent.py scores the live run on it.
     --test-from 1 trains on everything (for deployment, not for reporting results).

Label rule (same as digital_twin.true_label): an attack reading whose value was not changed counts as normal.
"""
import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

STEALTHY_MIN_OFFSET = 0.2   # in channel SDs
from security_agent import CLASSES, FEATURES_COMMON, FEATURES_REF, ChannelState, DeviceBoard, compute_stats

XGB_PARAMS = dict(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, objective="multi:softprob", tree_method="hist", eval_metric="mlogloss",
                  n_jobs=-1, random_state=42)
from security_agent import C
ATTACK_THRESHOLD = C.ATTACK_THRESHOLD
CAMPAIGN_HIT = 3            # a campaign counts as detected when >= this many of its readings are flagged


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


# --------------------------------------------------------------------------- 1. read
def load(path, devices):
    chans = defaultdict(list)       # sensor_id -> [(t, value, physical, label, campaign_id)]
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            m, g = r["mqtt"], r["general"]
            if m.get("message_type") != "numeric" or (devices and g["device_name"] not in devices):
                continue
            try:
                v = float(m["message_value"])
            except (TypeError, ValueError):
                continue
            fa = r.get("fdi_attack") or {}
            phys = float(fa["original_value"]) if fa.get("is_attack") and "original_value" in fa else v
            label = fa.get("attack_type") if fa.get("is_attack") and v != phys else "normal"
            chans[f"{g['device_name']} {m['topic']}"].append((ts(r["@timestamp"]), v, phys, label,
                                                             fa.get("campaign_id")))
    for rows in chans.values():
        rows.sort(key=lambda x: x[0])
    return chans



# --------------------------------------------------------------------------- 2. features
def channel_stats(chans, until=None):
    """Per-channel statistics, from the training part only (until = cut-off time) so nothing leaks from the test part."""
    stats = {}
    for sid, rows in chans.items():
        phys_vals = [p for t, _, p, _, _ in rows if until is None or t < until]
        if len(set(phys_vals)) > 2:             # constant / binary channel: nothing to learn
            stats[sid] = compute_stats(phys_vals)
    return stats


def partners(chans, stats, until=None, min_r2=0.5):
    """For every channel: a sibling on the same device that moves WITH it physically (e.g. pressure and altitude),
    chosen on the training part by how well the 5-minute CHANGES of one predict the changes of the other (a slow
    common trend over the evening does not count). At run time a reading is checked against what its partner implies:
    an attacker who shifts channels independently breaks that relation."""
    per = {}
    for s, rows in chans.items():
        b = defaultdict(list)
        for t, _, p, lab, _ in rows:
            if (until is None or t < until) and lab == "normal":
                b[int(t // 300)].append(p)
        per[s] = {k: float(np.median(v)) for k, v in b.items()}
    for s in stats:
        dev, best = s.split(" ", 1)[0], None
        for o in stats:
            if o == s or o.split(" ", 1)[0] != dev:
                continue
            ks = [k for k in sorted(set(per[s]) & set(per[o])) if k + 1 in per[s] and k + 1 in per[o]]
            if len(ks) < 30:
                continue
            dx = np.array([per[o][k + 1] - per[o][k] for k in ks])
            dy = np.array([per[s][k + 1] - per[s][k] for k in ks])
            if dx.std() == 0 or dy.std() == 0:
                continue
            r2 = float(np.corrcoef(dx, dy)[0, 1] ** 2)
            if r2 >= min_r2 and (best is None or r2 > best[0]):
                a = float(np.polyfit(dx, dy, 1)[0])
                x, y = np.array([per[o][k] for k in ks]), np.array([per[s][k] for k in ks])
                b0 = float(np.median(y - a * x))
                best = (r2, o, a, b0, float(max(np.std(y - a * x - b0), stats[s]["res"])))
        stats[s].pop("partner", None)
        if best:
            stats[s]["partner"] = {"sid": best[1], "a": best[2], "b": best[3], "rsd": best[4], "r2": round(best[0], 3)}
    return stats


def build(chans, stats):
    """Features of every reading, replayed in global time order across all channels - exactly the order in which
    digital_twin.py sends them to the agent - so the cross-channel context (DeviceBoard) matches run time.
    The features never depend on the detector's decisions, so no closed-loop pass is needed."""
    sids = [s for s in chans if s in stats]
    states, board = {s: ChannelState(stats[s]) for s in sids}, DeviceBoard(stats)
    order = sorted((r[0], s, i) for s in sids for i, r in enumerate(chans[s]))
    feats = {s: [None] * len(chans[s]) for s in sids}
    for _, s, i in order:
        r = chans[s][i]
        f = states[s].compute(r[1], r[2], board.context(s))
        board.update(s, f, r[1])
        states[s].commit(r[1], trusted=True)
        feats[s][i] = [f[c] for c in FEATURES_REF]
    X, y, meta = [], [], []
    for s in sids:
        for r, f in zip(chans[s], feats[s]):
            X.append(f)
            y.append(CLASSES.index(r[3]))
            meta.append((s, r[0], r[4]))
    return np.asarray(X, dtype=np.float32), np.asarray(y), meta


def weights(y):
    cnt = Counter(y.tolist())
    w = {k: len(y) / (len(cnt) * c) for k, c in cnt.items()}
    return np.array([w[k] for k in y.tolist()], dtype=np.float32)


def train(X, y):
    import xgboost as xgb
    m = xgb.XGBClassifier(num_class=len(CLASSES), **XGB_PARAMS)
    m.fit(X, y, sample_weight=weights(y))
    return m


# --------------------------------------------------------------------------- 3. held-out campaigns
def split(meta, y, seed):
    """Hold out one campaign of every attack type, plus the quiet period after it, on every channel."""
    camps = {}                                 # cid -> (type, start, end)
    for (sid, t, cid), lab in zip(meta, y):
        if cid:
            typ, a, b = camps.get(cid, (None, t, t))
            camps[cid] = (typ if typ else (CLASSES[lab] if lab else None), min(a, t), max(b, t))
    if not camps:
        raise SystemExit("no campaign_id in the data: use a file made by inject_campaigns.py")
    order = sorted(camps.items(), key=lambda kv: kv[1][1])
    rng = random.Random(seed)
    test = []
    for typ in CLASSES[1:]:
        pool = [i for i, (cid, (t_, a, b)) in enumerate(order) if t_ == typ]
        if pool:
            test.append(rng.choice(pool))
    windows = []
    for i in test:
        a = order[i][1][1]
        b = order[i + 1][1][1] if i + 1 < len(order) else float("inf")    # until the next campaign starts
        windows.append((a, b))
    is_test = np.array([any(a <= t < b for a, b in windows) for (_, t, _) in meta])
    return is_test, [order[i][0] for i in test]


def report(y_true, proba, meta):
    p_attack = 1.0 - proba[:, 0]
    pred_bin = p_attack >= ATTACK_THRESHOLD
    pred_cls = np.where(pred_bin, np.argmax(proba[:, 1:], axis=1) + 1, 0)
    true_bin = y_true > 0
    tp, fp = int((pred_bin & true_bin).sum()), int((pred_bin & ~true_bin).sum())
    fn, tn = int((~pred_bin & true_bin).sum()), int((~pred_bin & ~true_bin).sum())
    out = {"readings": int(len(y_true)), "attack_readings": int(true_bin.sum()),
           "detection": {"precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(tp + fn, 1), 4),
                         "false_alarm_rate": round(fp / max(fp + tn, 1), 5), "tp": tp, "fp": fp, "fn": fn, "tn": tn},
           "per_class": {}}
    outside = np.array([cid is None for (_, _, cid) in meta])
    out["false_alarm_outside_campaigns"] = round(float((pred_bin & outside).sum() / max(outside.sum(), 1)), 5)
    for k, name in enumerate(CLASSES):
        t, p = y_true == k, pred_cls == k
        prec, rec = (t & p).sum() / max(p.sum(), 1), (t & p).sum() / max(t.sum(), 1)
        out["per_class"][name] = {"n": int(t.sum()), "precision": round(float(prec), 4), "recall": round(float(rec), 4),
                                  "f1": round(float(2 * prec * rec / max(prec + rec, 1e-9)), 4)}
    camp = defaultdict(lambda: [0, 0, None])            # cid -> [readings, flagged, type]
    for (sid, t, cid), yt, pb in zip(meta, y_true, pred_bin):
        if cid and yt > 0:
            c = camp[cid]
            c[0] += 1
            c[1] += int(pb)
            c[2] = CLASSES[yt]
    out["campaigns"] = {cid: {"type": c[2], "attack_readings": c[0], "flagged": c[1],
                              "detected": c[1] >= CAMPAIGN_HIT} for cid, c in sorted(camp.items())}
    return out


def main():
    ap = argparse.ArgumentParser(description="Train the XGBoost detector for security_agent.py")
    ap.add_argument("--data", required=True, help="attacked JSONL file made by inject_campaigns.py")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "models"))
    ap.add_argument("--devices", nargs="*", help="only these devices (default: every device in the file)")
    ap.add_argument("--seed", type=int, default=7, help="which campaigns are held out for the evaluation")
    ap.add_argument("--no-eval", action="store_true", help="skip the held-out evaluation")
    ap.add_argument("--test-from", type=float, default=0.6,
                    help="train the saved model only on data before this fraction of the time span (1 = all data)")
    a = ap.parse_args()

    t0 = time.time()
    n = len(FEATURES_COMMON)
    log = lambda msg: print(f"{msg}  ({time.time() - t0:.0f}s)", flush=True)  # noqa: E731
    log(f"reading {a.data} ...")
    chans = load(a.data, set(a.devices or []))
    t_all = [r[0] for rows in chans.values() for r in rows]
    cutoff = (min(t_all) + a.test_from * (max(t_all) - min(t_all))) if t_all and a.test_from < 1 else None
    stats = channel_stats(chans, cutoff)
    chans = {s: r for s, r in chans.items() if s in stats}
    stats = partners(chans, stats, cutoff)
    for s_, st in stats.items():
        if st.get("partner"):
            log(f"  partner of {s_.split(' ', 1)[-1]}: {st['partner']['sid'].split(' ', 1)[-1]} (R2 {st['partner']['r2']})")
    if not chans:
        raise SystemExit(f"no numeric readings found in {a.data} - is the file empty or the wrong one? "
                         f"({Path(a.data).stat().st_size:,} bytes)")
    log(f"  {len(chans)} numeric channels, {sum(map(len, chans.values())):,} readings")
    X, y, meta = build(chans, stats)
    log(f"  features: {len(y):,} rows | labels {dict(Counter(CLASSES[k] for k in y))}")

    # readings sent DURING a campaign whose value the attacker happened not to change (coarse channels) are labelled
    # "normal" but come from a compromised device: ambiguous, so they are left out of the training (not of the tests)
    clear = np.array([not (lab == 0 and cid) for lab, (_, _, cid) in zip(y.tolist(), meta)])
    # v3: the first and last moments of a slow drift change the value by almost nothing (well under the sensor's
    # noise): labelled "stealthy" but indistinguishable from normal, they only teach the model to flag normal
    # readings. They are left out of the training too (the tests still count them as attacks).
    off = np.abs(X[:, FEATURES_REF.index("abs_resid")])
    tiny = (y == CLASSES.index("stealthy_fdi")) & (off < STEALTHY_MIN_OFFSET)
    clear &= ~tiny
    log(f"  left out of training: {int((~clear).sum()):,} ambiguous rows ({int(tiny.sum()):,} near-zero stealthy offsets)")
    rep = {"data": str(a.data), "channels": sorted(stats), "threshold": ATTACK_THRESHOLD,
           "label_counts": {CLASSES[k]: int(v) for k, v in Counter(y.tolist()).items()}}
    if not a.no_eval:
        is_test, held = split(meta, y, a.seed)
        test_meta = [m for m, s in zip(meta, is_test) if s]
        log(f"\nevaluation on held-out campaigns {held} ({int(is_test.sum()):,} test rows)")
        fit = ~is_test & clear
        runs = [("noref = realistic", "heldout_noref", train(X[fit, :n], y[fit]), X[is_test, :n]),
                ("ref (uses original_value = leak)", "heldout_ref", train(X[fit], y[fit]), X[is_test])]
        for name, key, m, Xt in runs:
            rep[key] = r = report(y[is_test], m.predict_proba(Xt), test_meta)
            d = r["detection"]
            print(f"  [{name}] precision {d['precision']:.3f}  recall {d['recall']:.3f}  "
                  f"false alarms {d['false_alarm_rate']:.2%} (outside campaigns {r['false_alarm_outside_campaigns']:.2%})")
            for c, v in r["per_class"].items():
                print(f"      {c:13s} n={v['n']:>7,}  P={v['precision']:.3f}  R={v['recall']:.3f}  F1={v['f1']:.3f}")
            for cid, v in r["campaigns"].items():
                print(f"      {cid} {v['type']:13s} flagged {v['flagged']:>5}/{v['attack_readings']:<5} "
                      f"{'DETECTED' if v['detected'] else 'missed'}")
        rep["heldout_campaigns"] = held

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tt = np.array([t for (_, t, _) in meta])
    if cutoff is not None:
        keep = tt < cutoff
        rep["eval_cutoff_ts"] = cutoff
        (out / "eval_split.json").write_text(json.dumps({"cutoff_ts": cutoff, "test_from": a.test_from,
                                                         "cutoff_utc": datetime.fromtimestamp(cutoff, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S') + "Z"}))
        log(f"\ntraining the final models on the data before {datetime.fromtimestamp(cutoff, timezone.utc):%Y-%m-%d %H:%M} UTC "
            f"({int(keep.sum()):,} rows); the rest is kept for evaluate_agent.py ...")
    else:
        keep = np.ones(len(tt), dtype=bool)
        (out / "eval_split.json").unlink(missing_ok=True)
        log("\ntraining the final models on all the data (no test part left for evaluate_agent.py) ...")
    keep &= clear
    train(X[keep, :n], y[keep]).save_model(str(out / "xgb_noref.json"))
    train(X[keep], y[keep]).save_model(str(out / "xgb_ref.json"))
    (out / "channel_stats.json").write_text(json.dumps(stats, indent=1))
    (out / "training_report.json").write_text(json.dumps(rep, indent=1))
    log(f"saved to {out}: xgb_noref.json, xgb_ref.json, channel_stats.json, training_report.json")


if __name__ == "__main__":
    sys.exit(main())
