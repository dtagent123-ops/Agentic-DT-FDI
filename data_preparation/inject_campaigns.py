#!/usr/bin/env python3
"""
Campaign-based FDI attack injector.

Reads the clean (benign) JSONL capture and writes an attacked copy in which
attacks look like a real adversary's activity:

  * Reconnaissance: no attacks during the first RECON_MIN minutes (the attacker
    is observing / recording traffic, which replay needs anyway).
  * Campaigns: an attacker compromises a DEVICE for a contiguous window
    (CAMPAIGN_MIN..CAMPAIGN_MAX minutes). Every numeric topic of that device
    is manipulated for the whole window, then the device is left alone for a
    quiet gap (GAP_MIN..GAP_MAX minutes).
  * bias_offset : one constant offset per campaign (per topic), sized to the
                  sensor's own variability, kept inside the sensor's real range.
  * stealthy_fdi: small drift that ramps up slowly, holds, and ramps back down
                  (trapezoid), peak well under the sensor's normal noise band.
  * replay      : the attacker re-sends real values recorded DELAY minutes
                  earlier from the same sensor, in the original order.

Output schema matches the earlier attacked file:
  fdi_attack = {is_attack, attack_type, original_value, offset_applied | replay_delay_messages, campaign_id}
Normal records: {is_attack: false, attack_type: null}.
"""
import json, sys, random, bisect, collections, statistics
from datetime import datetime

SEED = 42
TARGET_DEVICES = ["ard-w-01", "ard-w-02", "ard-w-03", "ard-w-05",
                  "ard-w-07", "ard-w-08", "ard-w-12", "ard-w-15"]
RECON_MIN = 60
CAMPAIGN_MIN, CAMPAIGN_MAX = 5, 25
GAP_MIN, GAP_MAX = 40, 120
REPLAY_DELAY_MIN, REPLAY_DELAY_MAX = 20, 60
TYPES = ["bias_offset", "stealthy_fdi", "replay"]


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def decimals(vals):
    d = 0
    for v in vals[:20000]:
        s = repr(float(v))
        if "e" in s:
            continue
        frac = s.split(".")[1].rstrip("0")
        d = max(d, len(frac))
    return min(d, 4)


def pct(sorted_vals, p):
    return sorted_vals[min(len(sorted_vals) - 1, int(p * len(sorted_vals)))]


def main(src, dst):
    rng = random.Random(SEED)

    # ---------- pass 1: collect target streams ----------
    streams = collections.defaultdict(list)   # (dev, topic) -> [(t, line_idx, value)]
    tmin, tmax = float("inf"), float("-inf")
    with open(src) as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            t = ts(r["@timestamp"])
            tmin, tmax = min(tmin, t), max(tmax, t)
            m = r["mqtt"]
            d = r["general"]["device_name"]
            if d in TARGET_DEVICES and m["message_type"] == "numeric":
                streams[(d, m["topic"])].append((t, i, float(m["message_value"])))

    # stream profiles
    prof = {}
    for k, rows in streams.items():
        rows.sort()
        vals = [v for _, _, v in rows]
        uniq = sorted(set(vals))
        if len(uniq) <= 2:          # binary / constant stream: not worth faking
            continue
        sv = sorted(vals)
        res = min(b - a for a, b in zip(uniq, uniq[1:]))
        is_int = all(v.is_integer() for v in vals)
        res = max(1.0, round(res)) if is_int else res
        scale = min(statistics.pstdev(vals), (pct(sv, .95) - pct(sv, .05)) / 4)
        scale = max(scale, res)
        prof[k] = dict(times=[t for t, _, _ in rows], vals=vals, idx=[i for _, i, _ in rows],
                       lo=sv[0], hi=sv[-1], res=res, scale=scale, is_int=is_int,
                       dec=0 if is_int else decimals(vals))

    dev_topics = collections.defaultdict(list)
    for (d, tp) in prof:
        dev_topics[d].append(tp)

    def fmt(k, v):
        p = prof[k]
        v = min(max(v, p["lo"]), p["hi"])
        return float(round(v)) if p["is_int"] else round(v, p["dec"])

    # ---------- schedule campaigns per device ----------
    mods = {}          # line_idx -> (new_value, fdi_dict)
    campaigns = []
    cid = 0
    for d in TARGET_DEVICES:
        if d not in dev_topics:
            continue
        t = tmin + RECON_MIN * 60 + rng.uniform(0, GAP_MAX) * 60   # staggered first strike
        bag = []
        while True:
            dur = rng.uniform(CAMPAIGN_MIN, CAMPAIGN_MAX) * 60
            if t + dur > tmax:
                break
            if not bag:
                bag = TYPES[:]
                rng.shuffle(bag)
            atype = bag.pop()
            cid += 1
            camp_id = f"C{cid:03d}"
            start, end = t, t + dur
            delay = None
            if atype == "replay":
                delay = rng.uniform(max(REPLAY_DELAY_MIN * 60, dur + 300), REPLAY_DELAY_MAX * 60 + dur)
            n_msgs = 0
            for tp in dev_topics[d]:
                k = (d, tp)
                p = prof[k]
                times = p["times"]
                a = bisect.bisect_left(times, start)
                b = bisect.bisect_right(times, end)
                if a >= b:
                    continue
                if atype == "bias_offset":
                    # room-aware sign so the fake value is not just clamped away
                    med = p["vals"][a]
                    up_room, down_room = p["hi"] - med, med - p["lo"]
                    sign = 1 if (up_room > down_room if rng.random() < .8 else rng.random() < .5) else -1
                    off = sign * max(p["res"], rng.uniform(1.5, 3.0) * p["scale"])
                elif atype == "stealthy_fdi":
                    sign = rng.choice([1, -1])
                    peak = sign * max(p["res"], rng.uniform(0.4, 0.9) * p["scale"])
                for j in range(a, b):
                    orig = p["vals"][j]
                    fdi = {"is_attack": True, "attack_type": atype, "original_value": orig}
                    if atype == "bias_offset":
                        new = fmt(k, orig + off)
                        fdi["offset_applied"] = round(new - orig, 6)
                    elif atype == "stealthy_fdi":
                        x = (times[j] - start) / dur
                        w = min(1.0, x / 0.4) if x < 0.8 else max(0.0, (1 - x) / 0.2)
                        new = fmt(k, orig + peak * w)
                        fdi["offset_applied"] = round(new - orig, 6)
                    else:  # replay
                        src_j = bisect.bisect_right(times, times[j] - delay) - 1
                        src_j = max(src_j, 0)
                        new = p["vals"][src_j]
                        fdi["replay_delay_messages"] = j - src_j
                    fdi["campaign_id"] = camp_id
                    mods[p["idx"][j]] = (new, fdi)
                    n_msgs += 1
            campaigns.append(dict(campaign_id=camp_id, device=d, attack_type=atype,
                                  start=datetime.utcfromtimestamp(start).isoformat() + "Z",
                                  end=datetime.utcfromtimestamp(end).isoformat() + "Z",
                                  minutes=round(dur / 60, 1),
                                  replay_delay_min=round(delay / 60, 1) if delay else None,
                                  messages=n_msgs))
            t = end + rng.uniform(GAP_MIN, GAP_MAX) * 60

    # ---------- pass 2: write ----------
    with open(src) as f, open(dst, "w") as out:
        for i, line in enumerate(f):
            r = json.loads(line)
            if i in mods:
                new, fdi = mods[i]
                r["mqtt"]["message_value"] = new
                r["fdi_attack"] = fdi
            else:
                r["fdi_attack"] = {"is_attack": False, "attack_type": None}
            out.write(json.dumps(r) + "\n")

    with open(dst.rsplit(".", 1)[0] + "_campaigns.json", "w") as f:
        json.dump(campaigns, f, indent=1)
    print("campaigns:", len(campaigns), "attacked records:", len(mods))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
