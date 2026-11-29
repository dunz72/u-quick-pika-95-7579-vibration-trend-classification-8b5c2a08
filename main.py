"""Vibration trend classification and onset estimation.

Stdlib only. Reads one JSON line per case from MAKEFUN_INPUT_DIR/<id>.in
(keys: timestamps, values) and writes one JSON line to
MAKEFUN_OUTPUT_DIR/<id>.out with the same stem (keys: label, onset_time).

Pipeline:
  1. Separate active readings from low floor readings (inactive periods)
     via the largest multiplicative gap in the lower part of the sorted
     values, accepted only when the low cluster is far below the rest.
  2. Rules A/B (fewer than 15 active readings, or active span < 14 days)
     take precedence -> insufficient_data.
  3. Remove isolated sensor glitches (a reading far from BOTH neighbours'
     local levels while the two sides agree).
  4. Spike detection: a run of readings clearly above the causal upper
     envelope, multi-reading and multi-day, followed by a return toward
     the earlier envelope -> spike_recovery. A decaying run right after a
     restart gap is a restart transient, not a spike.
  5. Step vs sustained rise vs no change from the smoothed (5-point
     median) log series: total rise, then whether the series reaches its
     final level within a few readings of crossing the midpoint (a step
     jumps fast and then holds; a sustained rise keeps climbing), with a
     flatness check on the post-transition level as a second test.
     Sustained onset = the walk-back start from the 50% anchor, moved
     earlier when both the guarded slope trigger and the segmented
     breakpoint agree the rise began earlier (accelerating rises).
  6. Rule C: a clear upward departure only at the very end, with 2-5
     elevated tail readings and under 7 days from the departure midpoint
     to the last active reading -> insufficient_data (unless it is a
     decaying restart transient or a return to an earlier high regime,
     which are no_change).
"""

import json
import math
import os
import sys
from bisect import insort, bisect_left

# --- thresholds (log space unless noted) -----------------------------------
ACTIVE_GAP_RATIO = 3.0     # min multiplicative gap to split floor readings
ACTIVE_MED_RATIO = 0.20    # low cluster median must be below this x high median
GLITCH_DEV = 0.70          # a glitch deviates this much from both sides
GLITCH_SIDE_AGREE = 0.35   # ... while the two sides agree within this much
MIN_ACTIVE = 15            # rule A
MIN_SPAN_DAYS = 14.0       # rule B
NO_CHANGE_TOTAL = 0.15     # overall rise below this is no change
RISE_FRAC = 0.15           # walk-back stop = first crossing of this fraction
SUSTAINED_MIN_TOTAL = 0.45  # a gradual rise needs at least this to count
SPIKE_ENV_MARGIN = 0.25    # elevated = above causal q90 by this much
SPIKE_ABS_MARGIN = 0.50    # ... and above the early baseline by this much
SPIKE_PEAK_MARGIN = 0.50   # a spike's peak sits this far above the envelope
SPIKE_MED_MARGIN = 0.30    # ... and its median elevated reading this far
SPIKE_MIN_READINGS = 4
SPIKE_MIN_DAYS = 2.0
SPIKE_RECOVER_MARGIN = 0.35
C_ELEV = 0.35              # tail readings elevated above baseline by this
C_MAX_READINGS = 5
C_SPAN_DAYS = 7.0


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile_sorted(s, q):
    """q-quantile of an already sorted list (linear interpolation)."""
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - pos) + s[hi] * (pos - lo)


def detect_active(values):
    """Return indices of active readings (True) vs low floor readings.

    Finds the largest multiplicative gap in the sorted values within the
    bottom 70%; accepts the split only if the gap is large and the low
    cluster sits far below the high cluster's median.
    """
    n = len(values)
    sv = sorted(values)
    best_ratio = 0.0
    best_j = -1
    limit = int(0.7 * n)
    for j in range(min(limit, n - 1)):
        if sv[j] > 0:
            r = sv[j + 1] / sv[j]
            if r > best_ratio:
                best_ratio = r
                best_j = j
    active = [True] * n
    if best_j >= 0 and best_ratio >= ACTIVE_GAP_RATIO:
        low = sv[:best_j + 1]
        high = sv[best_j + 1:]
        if high and median(low) < ACTIVE_MED_RATIO * median(high):
            thr = sv[best_j]
            for i, v in enumerate(values):
                if v <= thr:
                    active[i] = False
    return active


def recurring_levels(lv, tol=0.20, frac=0.15):
    """Centres of value clusters holding >= frac of readings within a
    tol-wide band (recurring operating levels). A reading at such a
    level is a genuine operating mode, not a glitch or burst, even when
    it alternates with another level."""
    s = sorted(lv)
    n = len(s)
    centers = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] - s[i] <= tol:
            j += 1
        if j - i + 1 >= frac * n:
            centers.append(median(s[i:j + 1]))
        i = j + 1
    return centers


def detect_glitches(lv):
    """Indices (into lv) of isolated glitches.

    A glitch deviates strongly from the median of the 3 readings on each
    side while those two sides agree with each other, so genuine steps
    and spikes (where one side moves) are not flagged. A reading at a
    recurring operating level is never a glitch.
    """
    n = len(lv)
    gl = set()
    rec = recurring_levels(lv)
    for i in range(n):
        if i < 3 or i > n - 4:
            continue
        if any(abs(lv[i] - c) < 0.15 for c in rec):
            continue
        left = median(lv[i - 3:i])
        right = median(lv[i + 1:i + 4])
        if (abs(lv[i] - left) > GLITCH_DEV and abs(lv[i] - right) > GLITCH_DEV
                and abs(left - right) < GLITCH_SIDE_AGREE):
            gl.add(i)
    return gl


def smooth5(xs):
    """5-point running median (shrinking window at the edges)."""
    n = len(xs)
    out = []
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        out.append(median(xs[lo:hi]))
    return out


def detect_bursts(lv):
    """Indices (into lv) of short elevated/depressed bursts (2-4 readings)
    that deviate from BOTH neighbouring sides while the two sides agree
    with each other. A genuine step or spike moves one side, so its
    readings are never flagged; a brief transient burst is. A burst at a
    recurring operating level is a mode switch, not a burst."""
    n = len(lv)
    gl = set()
    rec = recurring_levels(lv)
    i = 0
    while i < n:
        # try run lengths 2..4 starting at i
        done = False
        for ln in (2, 3, 4):
            if i + ln > n or i < 3 or i + ln + 3 > n:
                continue
            left = median(lv[i - 3:i])
            right = median(lv[i + ln:i + ln + 3])
            if abs(left - right) >= GLITCH_SIDE_AGREE:
                continue
            side = median(lv[i - 3:i] + lv[i + ln:i + ln + 3])
            if all(abs(lv[k] - side) > 0.30 for k in range(i, i + ln)):
                burst_med = median([lv[k] for k in range(i, i + ln)])
                if any(abs(burst_med - c) < 0.15 for c in rec):
                    continue
                for k in range(i, i + ln):
                    gl.add(k)
                i += ln
                done = True
                break
        if not done:
            i += 1
    return gl


def detect_spike(ct, cl, l_pre):
    """Return onset time of a spike, or None.

    A spike is a run of >= SPIKE_MIN_READINGS readings spanning
    >= SPIKE_MIN_DAYS, clearly above the upper envelope, followed by a
    return toward the earlier envelope. The envelope is frozen at the
    run's start: a causal window would adapt to the spike itself and
    hide its later readings. A candidate run must peak well above the
    frozen envelope (so ordinary high operating-level readings, which
    sit near the envelope, never qualify). A decaying run right after a
    restart gap is a restart transient, not a spike.
    """
    n = len(cl)
    if n < 12:
        return None
    # causal q90 envelope, sliding sorted window of the 21 prior readings
    win = []
    env = [None] * n
    for i in range(n):
        if len(win) >= 5:
            env[i] = quantile_sorted(win, 0.90)
        insort(win, cl[i])
        if len(win) > 21:
            del win[bisect_left(win, cl[i - 21])]
    elevated = []
    for i in range(n):
        if env[i] is None:
            elevated.append(False)
        else:
            elevated.append(cl[i] > env[i] + SPIKE_ENV_MARGIN
                            and cl[i] > l_pre + SPIKE_ABS_MARGIN)
    # candidate runs (allow up to 2 interleaved non-elevated readings)
    runs = []
    i = 0
    while i < n:
        if not elevated[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and elevated[j + 1]:
            j += 1
        runs.append([i, j])
        i = j + 1
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= 2 and ct[r[0]] - ct[merged[-1][1]] <= 2.0:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    for i, j in merged:
        if sum(1 for k in range(i, j + 1) if elevated[k]) < 3:
            continue
        frozen = env[i] if env[i] is not None else l_pre
        # extend the run under the frozen envelope (allow <=2 interleaved)
        k = j + 1
        gap = 0
        end = j
        while k < n and gap <= 2:
            if cl[k] > frozen + SPIKE_ENV_MARGIN:
                end = k
                gap = 0
            else:
                gap += 1
            k += 1
        run_idx = [x for x in range(i, end + 1) if cl[x] > frozen + SPIKE_ENV_MARGIN]
        run_span = ct[end] - ct[i]
        if len(run_idx) < SPIKE_MIN_READINGS or run_span < SPIKE_MIN_DAYS:
            continue
        # the run must peak and sit clearly above the frozen envelope
        peak = max(cl[x] for x in run_idx)
        med = median([cl[x] for x in run_idx])
        if peak < frozen + SPIKE_PEAK_MARGIN or med < frozen + SPIKE_MED_MARGIN:
            continue
        # recovery: readings after the run return near the frozen envelope
        after = [cl[x] for x in range(end + 1, min(n, end + 8))]
        if len(after) < 3 or median(after) > frozen + SPIKE_RECOVER_MARGIN:
            continue
        # restart transient guard: decaying from the start right after a gap
        if i >= 1:
            gap_before = ct[i] - ct[i - 1]
            peak_at_start = max(run_idx, key=lambda x: cl[x]) <= i + 1
            decaying = cl[end] < cl[i] - 0.30
            if gap_before > 7.0 and peak_at_start and decaying:
                continue
            # transient shape guard: a run that jumps suddenly to its peak
            # at the very first reading is a restart transient, not a
            # spike (a genuine spike rises to its peak over several
            # readings). This also covers a transient at the end of the
            # series, where there is no gap before it. No decay test is
            # needed: the sudden jump to the peak is the signature, and
            # a decay test is noise-dominated on a short run.
            sudden = cl[i] - cl[i - 1] > 0.50
            if peak_at_start and sudden:
                continue
        return ct[i]
    return None


def walk_back(m, hi_idx, level):
    """Walk back from hi_idx while the series stays above level; return
    the first index of the sustained above-level run (the transition
    start). Unlike a first-crossing scan, this is immune to early noise
    crossings: it anchors on the robust high-level crossing and looks
    back only to where the rise actually began."""
    i = hi_idx
    while i > 0 and m[i - 1] > level:
        i -= 1
    return i


def last_crossing(series, level, dip=2):
    """Start of the final sustained above-level run: walk back from the
    end, skipping trailing below-level points, then through the high
    run, tolerating up to `dip` consecutive below-level readings (the
    smoothed series wobbles around a level that sits inside its noise
    band, e.g. the 80% level of a small step). A noise excursion
    mid-series cannot anchor it."""
    n = len(series)
    i = n - 1
    while i >= 0 and series[i] <= level:
        i -= 1
    if i < 0:
        return None
    j = i
    gap = 0
    while j > 0:
        if series[j - 1] > level:
            j -= 1
            gap = 0
        else:
            gap += 1
            if gap > dip:
                break
            j -= 1
    return j + gap


def is_two_mode(ct, cl):
    """Gap threshold (a log value) when the clean values form two
    clusters (operating levels) interleaved in time, else None. The
    largest gap in the middle 80% of sorted values must be wide, both
    sides must hold >=15% of readings, and each side must appear in
    both the first and last thirds of the time span. A step also forms
    two clusters, but they are time-separated, not interleaved."""
    n = len(cl)
    if n < 20:
        return None
    s = sorted(cl)
    lo = s[int(0.10 * n)]
    hi = s[int(0.90 * n)]
    best_gap = 0.0
    best_j = -1
    for j in range(n - 1):
        if s[j] < lo or s[j + 1] > hi:
            continue
        g = s[j + 1] - s[j]
        if g > best_gap:
            best_gap = g
            best_j = j
    if best_gap < 0.40 or best_j < 0:
        return None
    thr = s[best_j]
    low = [k for k in range(n) if cl[k] <= thr]
    high = [k for k in range(n) if cl[k] > thr]
    if min(len(low), len(high)) < 0.15 * n:
        return None
    t0, t1 = ct[0], ct[-1]
    if t1 <= t0:
        return None

    def frac(idx, third):
        a = t0 + third * (t1 - t0) / 3.0
        b = t0 + (third + 1) * (t1 - t0) / 3.0
        return sum(1 for k in idx if a <= ct[k] < b) / max(1, len(idx))

    if (frac(low, 0) >= 0.10 and frac(low, 2) >= 0.10
            and frac(high, 0) >= 0.10 and frac(high, 2) >= 0.10):
        return thr
    return None


def slope_onset_guarded(st, s, l_pre, total, t_start):
    """First slope trigger at or after t_start - 15 days: the first time
    the slope of the series over a centred +-7 reading window exceeds a
    quarter of the average rise rate and stays above for the next 3
    windows. A trigger far before the walk-back start is pre-onset
    noise, so it is skipped rather than returned. Only when a +-7
    window spans >= 5 days; otherwise the slope is noise-dominated and
    None is returned."""
    n = len(s)
    if n < 15:
        return None
    spans = []
    for i in range(0, n, 5):
        lo = max(0, i - 7)
        hi = min(n, i + 8)
        spans.append(st[hi - 1] - st[lo])
    if not spans or median(spans) < 5.0:
        return None
    avg_rate = total / max(1.0, st[-1] - t_start)
    thresh = 0.25 * avg_rate
    slopes = []
    for i in range(n):
        lo = max(0, i - 7)
        hi = min(n, i + 8)
        xs = st[lo:hi]
        ys = s[lo:hi]
        if len(xs) < 5:
            slopes.append(0.0)
            continue
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        slopes.append(num / den if den > 0 else 0.0)
    earliest = t_start - 15.0
    for i in range(n):
        if st[i] < earliest:
            continue
        # the rise must have measurably started at the trigger time
        # (the centred window sees the future, so a slope trigger alone
        # can fire days before the series leaves its baseline)
        if slopes[i] > thresh and s[i] > l_pre + 0.02:
            if all(slopes[j] > thresh for j in range(i + 1, min(n, i + 4))):
                # backward-slope confirmation: the centred window sees
                # the future rise, so a trigger whose past window is
                # flat is a lookahead artefact, not the onset
                lo = max(0, i - 7)
                xs = st[lo:i + 1]
                ys = s[lo:i + 1]
                if len(xs) >= 3:
                    mx = sum(xs) / len(xs)
                    my = sum(ys) / len(ys)
                    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                    den = sum((x - mx) ** 2 for x in xs)
                    back = num / den if den > 0 else 0.0
                else:
                    back = 0.0
                if back > 0.5 * thresh:
                    # forward confirmation: a genuine rise must
                    # materialise after the trigger; a noise trigger
                    # is still at baseline a few days later
                    j = i
                    while j < n and st[j] < st[i] + 5.0:
                        j += 1
                    if j < n and s[j] > l_pre + 0.10:
                        return st[i]
    return None


def segmented_onset(st, s):
    """Onset of a gradual rise as the breakpoint of the best
    flat-then-linear fit (constant before, line after), computed in O(n)
    with prefix sums. The breakpoint is where the series stops being
    flat and starts rising, which is robust for linear, accelerating,
    two-stage and slowing rises alike. Constrained to >= 6 readings
    spanning >= 10 days before and >= 7 readings spanning >= 14 days
    after, mirroring the confirmation constraints."""
    n = len(s)
    if n < 13:
        return None
    S1 = [0.0] * (n + 1)
    S2 = [0.0] * (n + 1)
    T1 = [0.0] * (n + 1)
    T2 = [0.0] * (n + 1)
    TS = [0.0] * (n + 1)
    for i in range(n):
        S1[i + 1] = S1[i] + s[i]
        S2[i + 1] = S2[i] + s[i] * s[i]
        T1[i + 1] = T1[i] + st[i]
        T2[i + 1] = T2[i] + st[i] * st[i]
        TS[i + 1] = TS[i] + st[i] * s[i]
    t0, t1 = st[0], st[-1]
    best = None
    best_k = None
    for k in range(6, n - 6):
        if st[k] - t0 < 10.0 or t1 - st[k] < 14.0:
            continue
        m1 = S1[k] / k
        pre = S2[k] - k * m1 * m1
        n2 = n - k
        St = T1[n] - T1[k]
        Ss = S1[n] - S1[k]
        Stt = T2[n] - T2[k]
        Sts = TS[n] - TS[k]
        Sss = S2[n] - S2[k]
        var_t = n2 * Stt - St * St
        if var_t <= 0:
            continue
        tot = Sss - Ss * Ss / n2
        reg = (n2 * Sts - St * Ss) ** 2 / (n2 * var_t)
        post = tot - reg
        if post < 0:
            post = 0.0
        sse = pre + post
        if best is None or sse < best:
            best = sse
            best_k = k
    return st[best_k] if best_k is not None else None


def tail_departure(ct, cl, at, l_pre):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated tail readings and under 7 days from the departure midpoint
    to the last active reading. Returns ('insufficient_data', None),
    ('no_change', None) for the rule's exclusions (a decaying restart
    transient, or a return to an earlier high regime), or None when the
    tail is not a C case. The elevation bar is set above the earlier
    upper envelope, so ordinary high operating-level readings do not
    count as a departure."""
    n = len(ct)
    if n < 8:
        return None
    t0, t1 = at[0], at[-1]
    first80 = [x for tt, x in zip(ct, cl) if tt <= t0 + 0.8 * (t1 - t0)]
    env = quantile_sorted(sorted(first80), 0.90) if first80 else l_pre
    bar = max(l_pre + C_ELEV, env + 0.25)
    lo = max(0, n - 8)
    elev_idx = [i for i in range(lo, n) if cl[i] > bar]
    if len(elev_idx) < 2 or len(elev_idx) > C_MAX_READINGS:
        return None
    if elev_idx[-1] != n - 1:
        return None
    first = elev_idx[0]
    pre = [cl[i] for i in range(max(0, first - 3), first)]
    if pre and max(abs(x - l_pre) for x in pre) > 0.30:
        return None
    pre_act = [tt for tt in at if tt < ct[first]]
    first_tail_act = [tt for tt in at if tt >= ct[first]]
    if not pre_act or not first_tail_act:
        return None
    mid = 0.5 * (pre_act[-1] + first_tail_act[0])
    if at[-1] - mid >= C_SPAN_DAYS:
        return None
    tail_vals = [cl[i] for i in elev_idx]
    decaying = tail_vals[-1] < tail_vals[0] - 0.30
    gap_before = first_tail_act[0] - pre_act[-1]
    if decaying and gap_before > 7.0:
        return "no_change", None
    early_level = median(cl[:max(3, len(cl) // 4)])
    if abs(median(tail_vals) - early_level) < 0.25:
        return "no_change", None
    return "insufficient_data", None


def low_mode_trace(ct, cl, thr, window=15, step=3):
    """Low-mode trace for a two-level series: in each window, the median
    of the readings below the inter-cluster gap threshold. Unlike a
    quantile trace it can never jump to the high level, even when the
    low mode is a minority of readings. Windows with fewer than 2 low
    readings contribute no point. Returns (times, values)."""
    n = len(cl)
    times, vals = [], []
    for s in range(0, n - window + 1, step):
        low = [cl[k] for k in range(s, s + window) if cl[k] <= thr]
        if len(low) >= 2:
            times.append(ct[s + window // 2])
            vals.append(median(low))
    if times and times[-1] < ct[-1]:
        low = [cl[k] for k in range(max(0, n - window), n) if cl[k] <= thr]
        if len(low) >= 2:
            times.append(ct[-1])
            vals.append(median(low))
    return times, vals


def q10_trace(ct, cl, window=15, step=3):
    """Rolling 10th-percentile trace (low-mode tracker): robust when the
    series alternates between two operating levels, where the median
    jumps with the mix. The window is wide enough that the low mode
    (even as a minority) still supplies several readings per window.
    Returns (times, values)."""
    n = len(cl)
    if n < window:
        return ct[:], cl[:]
    times, vals = [], []
    for s in range(0, n - window + 1, step):
        w = sorted(cl[s:s + window])
        times.append(ct[s + window // 2])
        vals.append(quantile_sorted(w, 0.10))
    if not times or times[-1] < ct[-1]:
        w = sorted(cl[-window:])
        times.append(ct[-1])
        vals.append(quantile_sorted(w, 0.10))
    return times, vals


def classify(t, v):
    n = len(t)
    active = detect_active(v)
    at = [t[i] for i in range(n) if active[i]]
    av = [v[i] for i in range(n) if active[i]]
    n_act = len(at)
    # rules A / B take precedence regardless of shape
    if n_act < MIN_ACTIVE:
        return "insufficient_data", None
    if at[-1] - at[0] < MIN_SPAN_DAYS:
        return "insufficient_data", None
    lv = [math.log(x) for x in av]
    # Two operating levels FIRST: the glitch/burst detectors would eat
    # the alternating level readings, so a two-mode series skips them
    # and is analysed on its low-mode trace.
    two_thr = is_two_mode(at, lv)
    if two_thr is not None:
        ci = list(range(n_act))
    else:
        gl = detect_glitches(lv) | detect_bursts(lv)
        ci = [i for i in range(n_act) if i not in gl]
        if len(ci) < 10:  # glitch detector over-fired; fall back to all active
            ci = list(range(n_act))
    ct = [at[i] for i in ci]
    cl = [lv[i] for i in ci]
    span = at[-1] - at[0]
    t0, t1 = at[0], at[-1]
    early = [x for tt, x in zip(ct, cl) if tt <= t0 + 0.15 * span]
    late = [x for tt, x in zip(ct, cl) if tt >= t1 - 0.15 * span]
    if len(early) < 3:
        early = cl[:max(3, len(cl) // 5)]
    if len(late) < 3:
        late = cl[-max(3, len(cl) // 5):]
    l_pre = median(early)
    l_end = median(late)
    total = l_end - l_pre

    # --- spike first (it needs elevation + recovery) ---
    spike_onset = detect_spike(ct, cl, l_pre)
    if spike_onset is not None:
        return "spike_recovery", spike_onset

    m = smooth5(cl)
    # Two operating levels make the median jump with the mix, not the
    # baseline: analyse the low-mode trace instead.
    if two_thr is not None:
        qt, qv = low_mode_trace(ct, cl, two_thr)
        if len(qt) < 5:  # too few low-mode windows; fall back to q10
            qt, qv = q10_trace(ct, cl)
        series_t, series = qt, qv
        q_early = [x for tt, x in zip(qt, qv) if tt <= t0 + 0.15 * span]
        q_late = [x for tt, x in zip(qt, qv) if tt >= t1 - 0.15 * span]
        if len(q_early) >= 2 and len(q_late) >= 2:
            l_pre = median(q_early)
            l_end = median(q_late)
        total = l_end - l_pre
    else:
        series_t, series = ct, m

    # --- tail departure (rule C) before any total-based decision: a
    # 2-5 reading tail never moves the end median, so the total check
    # below cannot see it ---
    tail = tail_departure(ct, cl, at, l_pre)
    if tail is not None:
        return tail

    if total < NO_CHANGE_TOTAL:
        return "no_change", None

    # --- step test: the first SUSTAINED crossing of the midpoint reaches
    # the final level within a few readings (an abrupt jump or short
    # ramp). A gradual rise takes much longer to reach its final level,
    # so the following-window median at its first midpoint crossing is
    # still far below the final level. The onset is the crossing itself
    # (a walk-back would wander on pre-step noise when the step is
    # small). ---
    mid_level = l_pre + 0.50 * total
    first50 = None
    for i in range(len(series)):
        if series[i] > mid_level:
            nxt5 = series[i:i + 5]
            if len(nxt5) >= 3 and median(nxt5) > mid_level:
                first50 = i
                break
    if first50 is not None:
        nxt10 = series[first50:first50 + 10]
        # within a quarter of the total rise of the final level: a step
        # is already at its plateau, a gradual rise is still climbing
        if len(nxt10) >= 3 and median(nxt10) > l_end - 0.25 * total:
            label = "step_stable"
            onset = series_t[first50]
            return label, onset

    # --- otherwise, anchor on the final sustained 50% crossing and
    # walk back to where the rise began ---
    t50_i = last_crossing(series, mid_level, dip=4)
    if t50_i is None:
        return "no_change", None
    t_start_i = walk_back(series, t50_i, l_pre + RISE_FRAC * total)
    t_start = series_t[t_start_i]
    transition_readings = t50_i - t_start_i
    post_readings = len(series) - t_start_i
    transition_days = series_t[t50_i] - t_start
    post_span = t1 - t_start
    # A step's post-transition level is FLAT; a slowing rise looks fast
    # at first but keeps climbing, so the final level sits clearly above
    # the level just after the transition.
    pw = series[t50_i:t50_i + max(3, int(0.2 * (len(series) - t50_i)))]
    fw = series[-max(3, int(0.15 * len(series))):]
    flat = median(fw) - median(pw) < 0.25
    short = (transition_readings < 0.50 * post_readings
             or transition_days < 0.50 * post_span)
    if short and flat:
        label = "step_stable"
        onset = series_t[t50_i]
        return label, onset
    # gradual: only a large total rise counts as a sustained rise;
    # a slow drift is no change
    if total < SUSTAINED_MIN_TOTAL:
        return "no_change", None
    label = "sustained_rise"
    # onset: the walk-back start is the most robust anchor; for a rise
    # whose early phase is slow (accelerating, or a slow first stage)
    # it runs late, so when both the guarded slope onset and the
    # segmented breakpoint agree the rise began earlier, take the
    # earlier of the two -- but only when the local slope at the
    # walk-back start is already at least the average slope, which
    # means the rise was already well under way there. When the local
    # slope is still low, the walk-back start IS the onset (a wandering
    # baseline before it must not pull the onset earlier).
    onset = t_start
    sg = slope_onset_guarded(series_t, series, l_pre, total, t_start)
    seg = segmented_onset(series_t, series)
    if sg is not None and seg is not None:
        # pre-slope: was the series already rising before the
        # walk-back start? If yes the walk-back start is late and the
        # correction applies; if the series was flat before it, the
        # walk-back start IS the onset (a wandering baseline before it
        # must not pull the onset earlier).
        lo = max(0, t_start_i - 15)
        xs = series_t[lo:t_start_i + 1]
        ys = series[lo:t_start_i + 1]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        pre_slope = num / den if den > 0 else 0.0
        avg_slope = total / max(1.0, t1 - t_start)
        if (sg < t_start - 3.0 and seg < t_start + 2.0
                and pre_slope > 0.5 * avg_slope):
            onset = min(sg, seg)
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        t = data["timestamps"]
        v = data["values"]
        try:
            label, onset = classify(t, v)
        except Exception:
            label, onset = "no_change", None
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if onset is None:
                onset = t[0]
            onset = min(max(onset, t[0]), t[-1])
        else:
            onset = None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
