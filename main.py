#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (/input/<id>.in) and writes the ranked shortlist
(/output/<id>.out): the eligible games (under 25,000 visits) most likely to
pass 100,000 visits within the following 30 days, likeliest first, at most 10.

Method: a gradient-boosted-tree classifier (300 depth-3 trees) fitted on the
12 public practice snapshots, over 29 per-game features: recent daily-visit
level and growth (log-linear rates over 14/7/3 days, ratios, trend fit),
spike/fade shape, favorites conversion, session length, age, and the week's
platform drift measured on established games.  Games whose breakout
probability is at least 0.15 are ranked by that probability; when none
qualifies the answer is the empty list (a no-breakout week scores 1 only
when empty, and any pick scores 0).  The list is also capped at twice the
number of high-confidence games (p >= 0.5, at least 3, at most 10), which
trims low-confidence tail picks in quiet weeks.  If model.json cannot be
read, a simple geometric-growth fallback ranker is used instead of failing.

The fitted trees live in model.json beside this file (plain JSON data, read
at run time).  Inference is pure stdlib, deterministic, no randomness and no
network; two runs write identical bytes.
"""

import json
import math
import os
import statistics

THRESHOLD = 0.15
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000

# Feature order, as fitted.  Keep in sync with model.json.
FEATURES = [
    "log_visits", "log_med3", "log_med5", "log_last1", "lr14", "lr7", "lr3",
    "ratio7", "ratio3", "fav", "sess", "log_days", "spike", "last1_over_med",
    "up_frac", "resid", "npos", "lvl_ratio", "log_need", "drift",
    "accel", "last3_med_ratio", "age_nz", "max3_over_med", "trend_r2",
    "up7", "log_med7", "share", "sess_fav",
]


def _lograte(d, k):
    """Log-linear daily growth rate over the last k days (positive days only)."""
    y = d[-k:]
    pts = [(i, math.log(v)) for i, v in enumerate(y) if v > 0]
    if len(pts) < 3:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def _resid_std(d, k=14):
    """Spread of log daily visits around their log-linear trend."""
    y = d[-k:]
    pts = [(i, math.log(v)) for i, v in enumerate(y) if v > 0]
    if len(pts) < 4:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    b = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
    a = my - b * mx
    return statistics.pstdev([p[1] - (a + b * p[0]) for p in pts])


def _drift(games):
    """Platform drift: established games' recent daily visits vs two weeks ago."""
    est = [g for g in games if g["visits"] >= ELIGIBLE_VISITS]
    if not est:
        return 0.0
    n = min(len(g["daily_visits"]) for g in est)
    if n < 3:
        return 0.0
    totals = [sum(g["daily_visits"][i] for g in est) for i in range(n)]
    early = sum(totals[:3]) / 3
    late = sum(totals[-3:]) / 3
    return (late - early) / (early + 1)


def _features(g, dr):
    d = list(g["daily_visits"]) or [0]
    med3 = statistics.median(d[-3:])
    med5 = statistics.median(d[-5:])
    pos = [v for v in d if v > 0]
    ups = 0
    tot = 0
    for i in range(1, len(d)):
        if d[i] > 0 and d[i - 1] > 0:
            tot += 1
            if d[i] > d[i - 1]:
                ups += 1
    life_avg = g["visits"] / max(g["days_since_release"], 1)
    fav = g["favorites"] / g["visits"] if g["visits"] else 0.0
    sess = g["avg_session_min"]
    fv = {
        "log_visits": math.log(g["visits"] + 1),
        "log_med3": math.log(med3 + 1),
        "log_med5": math.log(med5 + 1),
        "log_last1": math.log(d[-1] + 1),
        "lr14": _lograte(d, 14),
        "lr7": _lograte(d, 7),
        "lr3": _lograte(d, 3) if len([v for v in d[-3:] if v > 0]) >= 2 else 0.0,
        "ratio7": math.log((sum(d[-7:]) / 7 + 1) / (sum(d[:7]) / 7 + 1)),
        "ratio3": math.log((sum(d[-3:]) / 3 + 1) / (sum(d[-7:-3]) / 4 + 1)),
        "fav": fav,
        "sess": sess,
        "log_days": math.log(g["days_since_release"]),
        "spike": max(d) / (statistics.median(d) + 1),
        "last1_over_med": d[-1] / (med5 + 1),
        "up_frac": ups / tot if tot else 0.0,
        "resid": _resid_std(d),
        "npos": len(pos),
        "lvl_ratio": math.log((med3 + 1) / (life_avg + 1)),
        "log_need": math.log(max(TARGET_VISITS - g["visits"], 1)),
        "drift": dr,
    }
    fv["accel"] = _lograte(d[-7:], 7) - _lograte(d[:7], 7)
    fv["last3_med_ratio"] = math.log((med3 + 1) / (statistics.median(d[-7:-3]) + 1))
    nz = [i for i, v in enumerate(d) if v > 0]
    fv["age_nz"] = (len(d) - 1 - nz[0]) if nz else 0
    fv["max3_over_med"] = max(d[-3:]) / (med5 + 1)
    pts = [(i, math.log(v)) for i, v in enumerate(d) if v > 0]
    if len(pts) >= 4:
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        den = sum((p[0] - mx) ** 2 for p in pts)
        b = sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else 0.0
        a = my - b * mx
        ss_tot = sum((p[1] - my) ** 2 for p in pts)
        ss_res = sum((p[1] - (a + b * p[0])) ** 2 for p in pts)
        fv["trend_r2"] = 1 - ss_res / ss_tot if ss_tot else 0.0
    else:
        fv["trend_r2"] = 0.0
    ups7 = sum(1 for i in range(len(d) - 6, len(d))
               if d[i] > 0 and d[i - 1] > 0 and d[i] > d[i - 1])
    tot7 = sum(1 for i in range(len(d) - 6, len(d))
               if d[i] > 0 and d[i - 1] > 0)
    fv["up7"] = ups7 / tot7 if tot7 else 0.0
    fv["log_med7"] = math.log(statistics.median(d[-7:]) + 1)
    fv["share"] = math.log((med3 + 1) / (g["visits"] + 1))
    fv["sess_fav"] = sess * fav
    return [fv[k] for k in FEATURES]


class _Model:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.baseline = float(data["baseline"])
        self.trees = data["trees"]

    def proba(self, x):
        raw = self.baseline
        for tree in self.trees:
            i = 0
            while True:
                feat, thr, left, right, val, is_leaf = tree[i]
                if is_leaf:
                    raw += val
                    break
                i = left if x[feat] <= thr else right
        return 1.0 / (1.0 + math.exp(-raw))


def _load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(here, "model.json"),
                 os.path.join(os.getcwd(), "model.json")):
        if os.path.exists(cand):
            return _Model(cand)
    raise FileNotFoundError("model.json not found beside main.py")


def rank_games(snapshot, model):
    games = snapshot.get("games") or []
    dr = _drift(games)
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_VISITS:
            continue
        p = model.proba(_features(g, dr))
        if p >= THRESHOLD:
            scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    strong = sum(1 for p, _ in scored if p >= 0.5)
    cap = max(3, min(MAX_PICKS, 2 * strong))
    return [gid for _, gid in scored[:cap]]


def _fallback_rank(snapshot):
    """Geometric-growth ranker, used only if model.json cannot be read.

    Median of the last 5 days as the base level, log-linear growth over the
    last 7 days clipped to [0, 0.12], growth sustained 20 days, then flat.
    Keeps games whose projected final visits reach 100,000.
    """
    games = snapshot.get("games") or []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_VISITS:
            continue
        d = list(g["daily_visits"]) or [0]
        base = statistics.median(d[-5:])
        if base <= 0:
            continue
        r = max(0.0, min(_lograte(d, 7), 0.12))
        gain = 0.0
        level = base
        for t in range(1, 31):
            if t <= 20:
                level = base * (1 + r) ** t
            gain += level
        proj = g["visits"] + gain
        if proj >= TARGET_VISITS:
            scored.append((proj, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:MAX_PICKS]]


def main():
    in_dir = (os.environ.get("MAKEFUN_INPUT_DIR")
              or os.environ.get("INPUT_DIR", "/input"))
    out_dir = (os.environ.get("MAKEFUN_OUTPUT_DIR")
               or os.environ.get("OUTPUT_DIR", "/output"))
    try:
        model = _load_model()
        rank = lambda snap: rank_games(snap, model)
    except (OSError, ValueError, KeyError):
        rank = _fallback_rank
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            snapshot = json.load(f)
        ranked = rank(snapshot)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
