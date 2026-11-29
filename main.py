#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from each .in
file in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the same-stem .out file in
MAKEFUN_OUTPUT_DIR (default /output). Python 3.13, standard library only.
Deterministic: identical input bytes always produce identical output bytes.
"""
import bisect
import json
import math
import os
import statistics

IN_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")


def median(xs):
    return statistics.median(xs)


def floor_split(t, v):
    """Separate inactive (floor) readings from active ones.

    The inactive level is a low absolute value (~0.02-0.2); active levels
    are much higher. Find the largest log-gap that splits off a low cluster
    (at least 3 readings on each side, lower cluster max <= 0.25). Returns
    (active readings as (time, value) pairs, threshold or None).
    """
    lv = sorted(math.log(x) for x in v)
    n = len(lv)
    cands = []
    for j in range(n - 1):
        g = lv[j + 1] - lv[j]
        if g >= 0.25:
            cands.append((g, j))
    cands.sort(reverse=True)
    for g, j in cands:
        below = j + 1
        above = n - below
        if below < 3 or above < 3:
            continue
        if math.exp(lv[j]) > 0.25:
            continue
        thr = math.exp((lv[j] + lv[j + 1]) / 2.0)
        return [(tt, vv) for tt, vv in zip(t, v) if vv >= thr], thr
    return list(zip(t, v)), None


def glitch_flags(act):
    """Flag isolated readings far from both time-neighbours (in log space)."""
    n = len(act)
    fl = [False] * n
    lv = [math.log(v) for _, v in act]
    for i in range(1, n - 1):
        lo = min(lv[i - 1], lv[i + 1])
        hi = max(lv[i - 1], lv[i + 1])
        if lv[i] > hi + 0.9 or lv[i] < lo - 0.9:
            fl[i] = True
    return fl


def smooth(tl, vl, w=5):
    """Running median over w readings."""
    h = w // 2
    return [median(vl[max(0, i - h): i + h + 1]) for i in range(len(vl))]


def envelope(tl, vl, days=30.0, q=0.85):
    """85th percentile of the backward 30-day window (tracks the high level
    through two-level oscillation and uneven sampling)."""
    out = []
    for i in range(len(vl)):
        lo_t = tl[i] - days
        win = [vl[j] for j in range(i, -1, -1) if tl[j] >= lo_t]
        win.sort()
        k = min(len(win) - 1, int(q * (len(win) - 1) + 0.5))
        out.append(win[k])
    return out


def fit_step(tl, vl, b, p, lo, hi):
    """Least-squares step fit (pre level b, post level p) via prefix sums."""
    n = len(tl)
    px = [0.0]
    px2 = [0.0]
    for x in vl:
        px.append(px[-1] + x)
        px2.append(px2[-1] + x * x)
    best = (1e18, None)
    for o in sorted(set(tl)):
        if o < lo or o > hi:
            continue
        k = bisect.bisect_left(tl, o)
        if k < 1 or n - k < 1:
            continue
        s_pre = px2[k] - 2.0 * b * px[k] + k * b * b
        s_post = (px2[n] - px2[k]) - 2.0 * p * (px[n] - px[k]) + (n - k) * p * p
        s = s_pre + s_post
        if s < best[0]:
            best = (s, o)
    return best[1]


def fit_rise_env(tl, env, lo, hi):
    """Log-linear envelope fit: onset + rate minimising SSE over a flat
    pre-onset level (median of envelope before onset) and a line after."""
    best = (1e18, None, None)
    for o in sorted(set(tl)):
        if o < lo or o > hi:
            continue
        pre = [x for tt, x in zip(tl, env) if tt < o]
        post = [(tt, x) for tt, x in zip(tl, env) if tt >= o]
        if len(pre) < 5 or len(post) < 5:
            continue
        b = median(pre)
        num = den = 0.0
        for tt, x in post:
            dt = tt - o
            num += dt * (x - b)
            den += dt * dt
        r = num / den if den > 0 else 0.0
        if r < 0:
            r = 0.0
        s = sum((x - b) ** 2 for x in pre)
        s += sum((x - (b + r * (tt - o))) ** 2 for tt, x in post)
        if s < best[0]:
            best = (s, o, r)
    return best[1], best[2]


def fit_spike(tl, vl, b, lo, hi):
    """Grid fit for a spike: onset x duration (2-30 days). Three segments
    (pre / elevated / recovered) with segment means; SSE via prefix sums."""
    n = len(tl)
    px = [0.0]
    px2 = [0.0]
    for x in vl:
        px.append(px[-1] + x)
        px2.append(px2[-1] + x * x)
    best = (1e18, None, None)
    for o in sorted(set(tl)):
        if o < lo or o > hi:
            continue
        k = bisect.bisect_left(tl, o)
        if k < 5:
            continue
        for d in (2, 3, 4, 5, 7, 10, 14, 21, 30):
            k2 = bisect.bisect_left(tl, o + d)
            if k2 - k < 3 or n - k2 < 5:
                continue
            s_pre = px2[k] - px[k] ** 2 / k
            s_mid = (px2[k2] - px2[k]) - (px[k2] - px[k]) ** 2 / (k2 - k)
            s_aft = (px2[n] - px2[k2]) - (px[n] - px[k2]) ** 2 / (n - k2)
            s = s_pre + s_mid + s_aft
            if s < best[0]:
                best = (s, o, d)
    return best[1], best[2]


def theil_sen(xs, ys):
    """Median pairwise slope (d log value / d time). xs = log values,
    ys = times."""
    n = len(xs)
    sl = []
    for i in range(n):
        for j in range(i + 1, n):
            if ys[j] != ys[i]:
                sl.append((xs[j] - xs[i]) / (ys[j] - ys[i]))
    return median(sl) if sl else 0.0


def check_rule_C(tl, vl, pre, t_act=None, clean_idx=None):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated active readings and too little time to confirm, is
    insufficient_data. When the full active timestamps are supplied,
    the time calculations use them (glitches included), as the brief
    requires; otherwise the cleaned timestamps are used."""
    thr_e = pre + math.log(1.25)
    n = len(tl)
    cnt = 0
    i = n - 1
    while i >= 0 and vl[i] > thr_e:
        cnt += 1
        i -= 1
    if 2 <= cnt <= 5 and i >= 0:
        if t_act is not None and clean_idx is not None:
            a_first = clean_idx[i + 1]
            mid = (t_act[a_first - 1] + t_act[a_first]) / 2.0
            span = t_act[-1] - mid
        else:
            mid = (tl[i] + tl[i + 1]) / 2.0
            span = tl[-1] - mid
        if span < 7:
            return 'insufficient_data', None
    return 'no_change', None


def subsample(tl, vl, m=500):
    """Evenly-spaced subsample (for the onset fits only, when n is large)."""
    n = len(tl)
    if n <= m:
        return tl, vl
    idx = [round(i * (n - 1) / (m - 1)) for i in range(m)]
    idx = sorted(set(idx))
    return [tl[i] for i in idx], [vl[i] for i in idx]


def classify(t, v):
    act, thr = floor_split(t, v)
    if len(act) < 4:
        return 'insufficient_data', None
    fl = glitch_flags(act)
    clean = [(tt, vv) for (tt, vv), f in zip(act, fl) if not f]
    # clean_idx maps each clean reading back to its position in the full
    # active series; rule C time calculations must use the full active
    # timestamps (glitches included), not the cleaned ones.
    clean_idx = [i for i, f in enumerate(fl) if not f]
    tl = [x[0] for x in clean]
    vl = [math.log(x[1]) for x in clean]
    n = len(tl)
    # Rule A: fewer than 15 active readings (glitch timestamps still count).
    if len(act) < 15:
        return 'insufficient_data', None
    # Rule B: active readings span less than 14 days.
    t_act = [tt for tt, _ in act]
    if t_act[-1] - t_act[0] < 14:
        return 'insufficient_data', None
    sm = smooth(tl, vl)
    k25 = max(6, n // 4)
    pre0 = median(vl[:k25])
    # Rule C pre-check: tail-only departure of 2-5 elevated readings,
    # no earlier departure. The elevated count excludes glitches, but
    # both time calculations use the full active timestamps (glitches
    # included), as the brief requires: the midpoint is between the last
    # active timestamp before the tail and the first elevated tail
    # timestamp, and the span runs to the last active timestamp.
    thr_c = pre0 + math.log(1.25)
    cnt_c = 0
    i_c = n - 1
    while i_c >= 0 and vl[i_c] > thr_c:
        cnt_c += 1
        i_c -= 1
    if 2 <= cnt_c <= 5 and i_c >= 0:
        a_first = clean_idx[i_c + 1]
        mid_c = (t_act[a_first - 1] + t_act[a_first]) / 2.0
        if t_act[-1] - mid_c < 7:
            tail_start = tl[i_c + 1]
            earlier = [sm[j] for j in range(n) if tl[j] < tail_start - 10]
            if not earlier or max(earlier) <= pre0 + math.log(1.25):
                return 'insufficient_data', None
    pre = median(vl[:k25])
    post_end = median(vl[-k25:])
    late = median(vl[-max(6, n // 4):])
    peak = max(sm)
    # CUSUM best-split median shift. A 6/6 split needs at least 13 clean
    # readings, and a split only exists when some k beats a zero score
    # (a perfectly flat series leaves best_k at -1, and slicing vl[-1:]
    # would silently fake a split). With no valid split, the step test
    # falls back to the end-to-end shift alone (split_med 0, sep_ok False).
    shift_e2e = abs(post_end - pre)
    split_med = 0.0
    sep_ok = False
    if n >= 13:
        pref = [0.0]
        for x in vl:
            pref.append(pref[-1] + x)
        best_s, best_k = 0.0, -1
        for k in range(6, n - 6):
            m1 = pref[k] / k
            m2 = (pref[n] - pref[k]) / (n - k)
            s = abs(m2 - m1) * math.sqrt(k * (n - k) / n)
            if s > best_s:
                best_s, best_k = s, k
        if best_k >= 0:
            split_med = abs(median(vl[best_k:]) - median(vl[:best_k]))
            mid = (median(vl[:best_k]) + median(vl[best_k:])) / 2.0
            f_pre = sum(1 for x in vl[:best_k] if x > mid) / max(1, best_k)
            f_post = sum(1 for x in vl[best_k:] if x < mid) / max(1, n - best_k)
            sep_ok = f_pre < 0.22 and f_post < 0.22
    step_rise = (shift_e2e >= 0.165 or split_med >= 0.165) and sep_ok
    # Spike: a clear peak that later returns toward baseline, with a
    # multi-reading, multi-day elevated group and a recovery after it.
    spike = False
    if math.exp(peak - pre) >= 1.45 and math.exp(late - pre) <= 1.35:
        thr_e = pre + math.log(1.4)
        idx = [i for i in range(n) if vl[i] > thr_e]
        if idx:
            i0 = idx[0]
            j = i0
            cnt = 0
            last_t = tl[i0]
            while j < n:
                if vl[j] > thr_e:
                    cnt += 1
                    last_t = tl[j]
                elif cnt >= 3 and tl[j] - last_t > 5:
                    break
                j += 1
            span_e = last_t - tl[i0]
            pre_cnt = sum(1 for tt in tl if tt < tl[i0])
            pre_span = (tl[i0 - 1] - tl[0]) if i0 > 0 else 0
            aft = [x for tt, x in zip(tl, vl) if tt > last_t]
            rec_ok = False
            if len(aft) >= 3:
                rec_med = median(aft)
                if math.exp(rec_med - pre) <= 1.45:
                    rec_ok = True
            if cnt >= 4 and span_e >= 2.5 and pre_cnt >= 6 and pre_span >= 10 and rec_ok:
                spike = True
    if not spike and not step_rise:
        return check_rule_C(tl, vl, pre, t_act, clean_idx)
    # Subsampled copies for the onset fits (identical when n <= 500).
    tl_f, vl_f = subsample(tl, vl)
    if spike:
        o, d = fit_spike(tl_f, vl_f, pre, tl_f[0] + 10, tl_f[-1] - 14)
        if o is None:
            return 'no_change', None
        return 'spike_recovery', o
    # Step vs sustained rise: transition duration (smoothed level from
    # pre+10% to pre+90% of the shift) and late Theil-Sen slope.
    lo_lvl = pre + 0.10 * (post_end - pre)
    hi_lvl = pre + 0.90 * (post_end - pre)
    t_hi = None
    for tt, s in zip(tl, sm):
        if s > hi_lvl:
            t_hi = tt
            break
    t_lo = None
    if t_hi is not None:
        for tt, s in zip(tl, sm):
            if tt >= t_hi:
                break
            if s < lo_lvl:
                t_lo = tt
    trans_dur = (t_hi - t_lo) if (t_lo is not None and t_hi is not None) else 0.0
    t_end = tl[-1]
    t_start_late = t_end - max(10.0, 0.25 * (tl[-1] - tl[0]))
    xs = [x for tt, x in zip(tl, vl) if tt >= t_start_late]
    ys = [tt for tt in tl if tt >= t_start_late]
    if len(xs) > 150:
        step_i = len(xs) / 150.0
        idx = sorted(set(int(i * step_i) for i in range(150)))
        xs = [xs[i] for i in idx]
        ys = [ys[i] for i in idx]
    slope = theil_sen(xs, ys) if len(xs) >= 5 else 0.0
    if trans_dur > 10.0 or slope > 0.008:
        lab = 'sustained_rise'
    else:
        lab = 'step_stable'
    if lab == 'sustained_rise':
        env = envelope(tl_f, vl_f, days=30.0, q=0.85)
        o, r = fit_rise_env(tl_f, env, tl_f[0] + 10, tl_f[-1] - 14)
        if o is None:
            return 'no_change', None
        # Gap refinement: if the next reading is far after the fitted onset,
        # back-extrapolate from the envelope level at that reading.
        try:
            i_o = tl_f.index(o)
        except ValueError:
            i_o = None
        if i_o is not None and i_o + 1 < len(tl_f) and tl_f[i_o + 1] - o > 7 and r and r > 0:
            t_next = tl_f[i_o + 1]
            e_next = env[i_o + 1]
            b_env = median(env[:max(5, i_o)])
            if e_next > b_env:
                o2 = t_next - (e_next - b_env) / r
                if o < o2 < t_next:
                    o = o2
        return lab, o
    p = post_end
    o = fit_step(tl_f, vl_f, pre, p, tl_f[0] + 10, tl_f[-1] - 5)
    if o is None:
        return 'no_change', None
    return lab, o


def run_one(data):
    t = data.get("timestamps")
    v = data.get("values")
    if not isinstance(t, list) or not isinstance(v, list):
        return {"label": "insufficient_data", "onset_time": None}
    if len(t) < 4 or len(v) < 4 or len(t) != len(v):
        return {"label": "insufficient_data", "onset_time": None}
    try:
        t = [float(x) for x in t]
        v = [float(x) for x in v]
    except (TypeError, ValueError):
        return {"label": "insufficient_data", "onset_time": None}
    if any(not math.isfinite(x) for x in t) or any(not math.isfinite(x) for x in v):
        return {"label": "insufficient_data", "onset_time": None}
    if any(x <= 0 for x in v):
        return {"label": "insufficient_data", "onset_time": None}
    lab, on = classify(t, v)
    if on is not None:
        on = round(float(on), 6)
        on = min(max(on, t[0]), t[-1])
    return {"label": lab, "onset_time": on}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in sorted(os.listdir(IN_DIR)):
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(IN_DIR, name)
        out_path = os.path.join(OUT_DIR, name[:-3] + ".out")
        with open(in_path, "r", encoding="utf-8") as f:
            line = f.read().strip()
        if not line:
            result = {"label": "insufficient_data", "onset_time": None}
        else:
            try:
                data = json.loads(line.splitlines()[0])
            except (ValueError, IndexError):
                result = {"label": "insufficient_data", "onset_time": None}
            else:
                result = run_one(data)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
