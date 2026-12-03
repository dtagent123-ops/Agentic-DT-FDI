"""Dataset summary for the report (Tables 6.1 / 6.2).

Prints, for the device used in the project:
  1. readings per class (normal, bias offset, replay, stealthy drift): total, training, testing, with percentages
  2. the attack campaigns: type, start time, attacked readings, and whether each is in training or testing
  3. the training readings actually used after the "left out of training" step in train_agent.py

It uses the same loading, labelling and time split as train_agent.py, so the numbers match the models.
Put it next to train_agent.py and run:
    python dataset_summary.py
    python dataset_summary.py --excluded   # adds the left-out counts (slow)
    python dataset_summary.py --data attacked_whole-network3_campaigns.json --device ard-w-01
It also writes dataset_summary.csv (open it in Excel).
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import train_agent as T

NAMES = {"normal": "Normal", "bias_offset": "Bias offset", "replay": "Replay", "stealthy_fdi": "Stealthy drift"}
ORDER = ["normal", "bias_offset", "replay", "stealthy_fdi"]


def pct(a, b):
    return f"{100 * a / b:.2f}%" if b else "-"


def utc(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="attacked_whole-network3_campaigns.json")
    ap.add_argument("--device", default="ard-w-01")
    ap.add_argument("--split", default="models/eval_split.json", help="the cutoff saved by train_agent.py")
    ap.add_argument("--excluded", action="store_true",
                    help="also count the readings left out of training (slow: builds the model features)")
    a = ap.parse_args()

    cutoff = json.loads(Path(a.split).read_text())["cutoff_ts"]
    print(f"reading {a.data} (device {a.device}) ...")
    chans = T.load(a.data, {a.device})
    stats = T.channel_stats(chans, cutoff)
    chans = {s: r for s, r in chans.items() if s in stats}
    # fast path: labels, times and campaigns straight from the file (same label rule as train_agent.py)
    flat = [(r[0], r[3], r[4] or "") for rows in chans.values() for r in rows]
    tt = np.array([f[0] for f in flat])
    labels = np.array([f[1] for f in flat])
    cids = np.array([f[2] for f in flat])
    train = tt < cutoff
    test = ~train
    rows_csv = []

    # ---- 1. classes -------------------------------------------------------------------------------------------
    n_all, n_tr, n_te = len(labels), int(train.sum()), int(test.sum())
    print(f"\nTime split: training = readings before {utc(cutoff)} UTC, testing = readings after it\n")
    print("Table A. Readings per class")
    head = f"{'Class':16s}{'Total':>18s}{'Training':>18s}{'Testing':>18s}"
    print(head + "\n" + "-" * len(head))
    rows_csv.append(["Table A. Readings per class"])
    rows_csv.append(["Class", "Total", "Total %", "Training", "Training %", "Testing", "Testing %"])
    for c in ORDER:
        t_, r_, e_ = int((labels == c).sum()), int(((labels == c) & train).sum()), int(((labels == c) & test).sum())
        print(f"{NAMES[c]:16s}{t_:>9,} ({pct(t_, n_all):>6s}){r_:>9,} ({pct(r_, n_tr):>6s}){e_:>9,} ({pct(e_, n_te):>6s})")
        rows_csv.append([NAMES[c], t_, pct(t_, n_all), r_, pct(r_, n_tr), e_, pct(e_, n_te)])
    att = labels != "normal"
    a_all, a_tr, a_te = int(att.sum()), int((att & train).sum()), int((att & test).sum())
    print("-" * len(head))
    print(f"{'All attacks':16s}{a_all:>9,} ({pct(a_all, n_all):>6s}){a_tr:>9,} ({pct(a_tr, n_tr):>6s}){a_te:>9,} ({pct(a_te, n_te):>6s})")
    print(f"{'Total':16s}{n_all:>9,} (100.00%){n_tr:>9,} ({pct(n_tr, n_all):>6s}){n_te:>9,} ({pct(n_te, n_all):>6s})")
    print("  (Training % and Testing % in the Total row = share of all readings)")
    rows_csv.append(["All attacks", a_all, pct(a_all, n_all), a_tr, pct(a_tr, n_tr), a_te, pct(a_te, n_te)])
    rows_csv.append(["Total", n_all, "100.00%", n_tr, pct(n_tr, n_all), n_te, pct(n_te, n_all)])

    # ---- 2. campaigns -----------------------------------------------------------------------------------------
    camp = defaultdict(lambda: {"start": None, "att": 0, "all": 0, "types": Counter(), "train": 0, "test": 0})
    for c, lab, t, is_tr in zip(cids, labels, tt, train):
        if not c:
            continue
        d = camp[c]
        d["all"] += 1
        d["start"] = t if d["start"] is None else min(d["start"], t)
        d["train" if is_tr else "test"] += 1
        if lab != "normal":
            d["att"] += 1
            d["types"][lab] += 1
    print("\nTable B. Attack campaigns")
    head = f"{'Campaign':10s}{'Attack type':16s}{'Start (UTC)':22s}{'Attacked readings':>19s}{'All readings':>14s}  Part"
    print(head + "\n" + "-" * len(head))
    rows_csv += [[], ["Table B. Attack campaigns"],
                 ["Campaign", "Attack type", "Start (UTC)", "Attacked readings", "All readings in campaign", "Part"]]
    per_part = Counter()
    for c in sorted(camp):
        d = camp[c]
        typ = NAMES.get(d["types"].most_common(1)[0][0], "?") if d["types"] else "?"
        part = "Training" if d["test"] == 0 else "Testing" if d["train"] == 0 else "Split!"
        per_part[(part, typ)] += 1
        print(f"{c:10s}{typ:16s}{utc(d['start']):22s}{d['att']:>19,}{d['all']:>14,}  {part}")
        rows_csv.append([c, typ, utc(d["start"]), d["att"], d["all"], part])
    print("-" * len(head))
    for part in ("Training", "Testing"):
        s = ", ".join(f"{typ} {n}" for (p, typ), n in sorted(per_part.items()) if p == part)
        print(f"{part}: {sum(n for (p, _), n in per_part.items() if p == part)} campaigns ({s})")
    print("  'All readings' also counts readings sent during the campaign that the attacker did not change "
          "(labelled normal).")

    # ---- 3. after the "left out of training" step (optional, slow) ------------------------------------------
    if a.excluded:
        print("\nbuilding the model features to find the left-out readings (this takes a few minutes) ...")
        stats = T.partners(chans, stats, cutoff)
        X, y, meta = T.build(chans, stats)
        labels = np.array([T.CLASSES[k] for k in y])
        tt = np.array([t for (_, t, _) in meta])
        cids = np.array([c or "" for (_, _, c) in meta])
        train = tt < cutoff
        ambiguous = (labels == "normal") & (cids != "")
        tiny = np.zeros(len(labels), dtype=bool)
        if hasattr(T, "STEALTHY_MIN_OFFSET"):
            off = np.abs(X[:, T.FEATURES_REF.index("abs_resid")])
            tiny = (labels == "stealthy_fdi") & (off < T.STEALTHY_MIN_OFFSET)
        used = train & ~ambiguous & ~tiny
        print("\nTable C. Training readings left out by train_agent.py (they stay in testing)")
        print(f"  normal-labelled readings sent during a campaign : {int((train & ambiguous).sum()):,}")
        if hasattr(T, "STEALTHY_MIN_OFFSET"):
            print(f"  stealthy readings changed by < {T.STEALTHY_MIN_OFFSET} SD          : {int((train & tiny).sum()):,}")
        else:
            print("  (this train_agent.py has no STEALTHY_MIN_OFFSET step: no stealthy readings are left out)")
        print(f"  training readings actually used                 : {int(used.sum()):,}")
        for c in ORDER:
            print(f"    {NAMES[c]:16s}{int((used & (labels == c)).sum()):>9,}")
        rows_csv += [[], ["Table C. Training readings actually used (after the left-out step)"], ["Class", "Used"]]
        rows_csv += [[NAMES[c], int((used & (labels == c)).sum())] for c in ORDER]
        rows_csv.append(["Total", int(used.sum())])


    with open("dataset_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows_csv)
    print("\nwritten: dataset_summary.csv")


if __name__ == "__main__":
    main()
