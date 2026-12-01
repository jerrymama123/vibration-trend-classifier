#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
  {"timestamps": [...elapsed days...], "values": [...amplitudes...]}
Writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output),
same stem, exactly {"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure standard library, deterministic, no network.

Method, in outline:
  1. Separate inactive "floor" readings (very low values logged while the
     machine is idle) from active readings with a largest-gap split of the
     log values, confirmed by interleaving / spread / bottom-heaviness
     tests, so a genuine low early phase of a rise is never mistaken for
     a floor.  Isolated anomalous readings during active periods count as
     active timestamps (glitches) but their values are left out of fits.
  2. Apply the insufficient-data rules on the active set: fewer than 15
     active readings, or an active span under 14 days.
  3. Fit competing shapes to log values with prefix sums (flat, one step,
     flat-then-line for a sustained rise, flat-high-flat for a spike),
     gate each by a relative level change, and pick by BIC.  A rise is
     told from a step by fit quality and by how long the transition takes
     relative to the post-onset span.
  4. Confirm a found change (enough readings and span on both sides of
     onset); an unconfirmed change, and a clear upward departure confined
     to the very tail, are insufficient_data instead.
"""

import json
import math
import os
import sys
from bisect import bisect_left, bisect_right

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- tunables (relative changes are log ratios) ---------------------------
GAP_MIN = math.log(1.35)        # smallest log gap that can split floor/active
FLOOR_RATIO_MIN = 2.0          # median(active) / median(floor) to call floor
STEP_RATIO = math.log(1.18)    # a step must lift the level by >= 18%
RISE_END = math.log(1.25)      # a rise must lift end-of-line >= 25% over flat
SPIKE_PEAK = math.log(1.35)     # a spike must peak >= 35% over baseline
SPIKE_RECOVER = math.log(1.25)  # spike must recover to within 25% of baseline
SPIKE_MIN_DAYS = 2.0           # spike elevation must span >= 2 days
SPIKE_MIN_N = 4                # ... and >= 4 readings
TAIL_RATIO = math.log(1.35)    # a tail-only departure must clear 35%
BIC_MARGIN = 10.0              # a change must beat flat by this BIC margin


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _quantile(sorted_xs, q):
    n = len(sorted_xs)
    if n == 0:
        return 0.0
    i = min(n - 1, max(0, int(q * n)))
    return sorted_xs[i]


# --- floor / active separation -------------------------------------------

def split_floor(t, v):
    """Return a boolean list: True where the reading is an inactive floor
    reading.  Everything else is active (glitches included).

    The low population is found by the largest gap in sorted log values.
    Whether it is floor (rather than a genuine low active level, e.g. a
    step's pre-level) is decided by its time structure: floor readings
    are interleaved with active ones, or sit after them (an inactive
    stretch at the end), while a genuine low level is a clean prefix --
    which is only called floor when it is tiny in absolute terms (the
    inactive floor is a low absolute level, ~0.01-0.2).  Repeats, so a
    glitch population and a floor population can both be split off.
    """
    n = len(v)
    is_floor = [False] * n
    if n < 4:
        return is_floor
    remaining = [i for i in range(n)]
    for _round in range(3):
        if len(remaining) < 4:
            break
        logs = [math.log(v[i]) for i in remaining]
        order = sorted(range(len(remaining)), key=lambda j: logs[j])
        svals = [logs[j] for j in order]
        # candidate gaps, largest first: a gap that isolates <= 2
        # readings is a glitch, not a floor -- try the next gap
        gaps = sorted(((svals[k + 1] - svals[k], k)
                       for k in range(len(svals) - 1)),
                      reverse=True)
        split_done = False
        for g, k in gaps:
            if g < GAP_MIN:
                break
            low_idx = [remaining[order[j]] for j in range(k + 1)]
            high_idx = [remaining[order[j]] for j in range(k + 1,
                                                           len(remaining))]
            if len(low_idx) <= 2 or len(high_idx) <= 2:
                continue
            low_v = [v[i] for i in low_idx]
            high_v = [v[i] for i in high_idx]
            med_l = median(low_v)
            med_h = median(high_v)
            if med_l <= 0.0 or med_h / med_l < FLOOR_RATIO_MIN:
                continue
            low_t = sorted(t[i] for i in low_idx)
            high_t = sorted(t[i] for i in high_idx)
            overlap = low_t[0] < high_t[-1] and high_t[0] < low_t[-1]
            suffix = low_t[0] > high_t[-1]
            prefix = low_t[-1] < high_t[0]
            is_fl = False
            if overlap or suffix:
                # the inactive floor is a low absolute level (dev cases:
                # 0.01-0.12 whatever the baseline); a split whose low
                # side is most of the series at a high level is a
                # glitch on the high side, not a floor
                if max(low_v) <= 0.3 or len(low_idx) < len(remaining) / 2:
                    is_fl = True
            elif prefix and max(low_v) <= 0.2 and med_h / med_l >= 2.0:
                is_fl = True
            if not is_fl:
                continue
            for i in low_idx:
                is_floor[i] = True
            remaining = high_idx
            split_done = True
            break
        if not split_done:
            break
    return is_floor


# --- glitches --------------------------------------------------------------

def detect_glitches(t, y):
    """Indices whose value is far from the local level and isolated.

    Local level = median of readings within a few days (time-based, so a
    gap or a burst cannot contaminate it the way an index window does).
    A deviating reading is a glitch only if no nearby reading sits near
    its level -- a genuine level change always has such supporters, and
    two adjacent glitches do not support each other (supporters must
    themselves be non-candidates).
    """
    m = len(y)
    bad = [False] * m
    if m < 5:
        return bad
    span = t[-1] - t[0]
    med_win = max(3.0, span / 25.0)
    sup_win = 21.0
    hi = math.log(2.8)
    lo = math.log(0.35)
    cand = set()
    for i in range(m):
        # neighbours within med_win: bisect the sorted times, then take
        # up to 8 on each side (a full scan is O(n^2) at n=30000)
        a = bisect_left(t, t[i] - med_win)
        b = bisect_right(t, t[i] + med_win)
        neigh = [y[j] for j in range(max(a, i - 8), i)]
        neigh += [y[j] for j in range(i + 1, min(b, i + 9))]
        if len(neigh) < 2:
            continue
        med = median(neigh)
        if y[i] < med + lo or y[i] > med + hi:
            cand.add(i)
    for i in cand:
        a = bisect_left(t, t[i] - sup_win)
        b = bisect_right(t, t[i] + sup_win)
        supported = False
        for j in range(a, b):
            if j != i and j not in cand and \
                    abs(y[j] - y[i]) <= math.log(2.0):
                supported = True
                break
        if not supported:
            bad[i] = True
    return bad


def robust_sigma(y):
    """Noise scale from residuals to a rolling median (window 7)."""
    m = len(y)
    if m < 5:
        return 0.05
    res = []
    for i in range(m):
        lo = max(0, i - 3)
        hi = min(m, i + 4)
        med = median(y[lo:hi])
        res.append(abs(y[i] - med))
    sig = 1.4826 * median(res)
    return max(0.02, min(sig, 0.6))


# --- prefix-sum segment fits (log values) ----------------------------------

class Prefix:
    def __init__(self, t, y):
        n = len(t)
        self.n = n
        self.st = [0.0] * (n + 1)
        self.stt = [0.0] * (n + 1)
        self.sy = [0.0] * (n + 1)
        self.sty = [0.0] * (n + 1)
        self.syy = [0.0] * (n + 1)
        for i in range(n):
            ti, yi = t[i], y[i]
            self.st[i + 1] = self.st[i] + ti
            self.stt[i + 1] = self.stt[i] + ti * ti
            self.sy[i + 1] = self.sy[i] + yi
            self.sty[i + 1] = self.sty[i] + ti * yi
            self.syy[i + 1] = self.syy[i] + yi * yi

    def _sums(self, a, b):
        n = b - a
        st = self.st[b] - self.st[a]
        stt = self.stt[b] - self.stt[a]
        sy = self.sy[b] - self.sy[a]
        sty = self.sty[b] - self.sty[a]
        syy = self.syy[b] - self.syy[a]
        return n, st, stt, sy, sty, syy

    def sse_flat(self, a, b):
        n, _st, _stt, sy, _sty, syy = self._sums(a, b)
        if n <= 0:
            return 0.0
        return max(0.0, syy - sy * sy / n)

    def mean(self, a, b):
        n, _st, _stt, sy, _sty, _syy = self._sums(a, b)
        return sy / n if n else 0.0

    def sse_line(self, a, b):
        """Least-squares line fit SSE on [a, b)."""
        n, st, stt, sy, sty, syy = self._sums(a, b)
        if n < 2:
            return 0.0
        den = n * stt - st * st
        if abs(den) < 1e-12:
            return self.sse_flat(a, b)
        slope = (n * sty - st * sy) / den
        icept = (sy - slope * st) / n
        sse = syy - 2.0 * icept * sy - 2.0 * slope * sty \
            + n * icept * icept + 2.0 * icept * slope * st \
            + slope * slope * stt
        return max(0.0, sse)

    def line_params(self, a, b):
        n, st, stt, sy, sty, _syy = self._sums(a, b)
        if n < 2:
            return (sy / n if n else 0.0, 0.0)
        den = n * stt - st * st
        if abs(den) < 1e-12:
            return (sy / n, 0.0)
        slope = (n * sty - st * sy) / den
        icept = (sy - slope * st) / n
        return (icept, slope)


def bic(sse, n, p):
    if n <= 0:
        return float("inf")
    sse = max(sse, 1e-12)
    return n * math.log(sse / n) + p * math.log(max(n, 2))


def fit_step(t, y, ps):
    """Best two-flat split. Returns (sse, k, c1, c2) or None."""
    m = len(t)
    best = None
    for k in range(5, m - 4):
        sse = ps.sse_flat(0, k) + ps.sse_flat(k, m)
        if best is None or sse < best[0]:
            best = (sse, k)
    if best is None:
        return None
    sse, k = best
    return (sse, k, ps.mean(0, k), ps.mean(k, m))


def fit_rise(t, y, ps):
    """Best flat-then-line split. Returns (sse, k, c, slope) or None."""
    m = len(t)
    best = None
    for k in range(6, m - 6):
        sse = ps.sse_flat(0, k) + ps.sse_line(k, m)
        if best is None or sse < best[0]:
            best = (sse, k)
    if best is None:
        return None
    sse, k = best
    c = ps.mean(0, k)
    _icept, slope = ps.line_params(k, m)
    return (sse, k, c, slope)


def fit_rise_linear(t, v, ps):
    """Best flat-then-line split on RAW values (linear space).

    A sustained rise is usually linear in amplitude, hence concave in log
    space; a log-space line fit then puts the knee too early.  The
    linear-space fit locates the knee.  Returns (sse, k, c, slope)."""
    m = len(t)
    best = None
    for k in range(6, m - 6):
        sse = ps.sse_flat(0, k) + ps.sse_line(k, m)
        if best is None or sse < best[0]:
            best = (sse, k)
    if best is None:
        return None
    sse, k = best
    c = ps.mean(0, k)
    _icept, slope = ps.line_params(k, m)
    return (sse, k, c, slope)


def fit_rise_2seg(t, v, ps):
    """Flat + line + line split on RAW values (linear space), searched on
    binned medians then refined on raw readings.

    A rise may accelerate, slow, or come in two stages, so one line
    misplaces the knee; two lines pin the first knee (the onset).
    Returns (sse, k1, k2, c, s1, s2) or None."""
    m = len(t)
    if m < 20:
        return None
    nb = min(100, m // 5)
    if nb < 8:
        return None
    bsize = m / nb
    bt, by, bounds = [], [], []
    for b in range(nb):
        a = int(round(b * bsize))
        c = int(round((b + 1) * bsize))
        if c <= a:
            continue
        bounds.append((a, c))
        bt.append(median(t[a:c]))
        by.append(median(v[a:c]))
    nb = len(bounds)
    if nb < 8:
        return None
    bps = Prefix(bt, by)
    best = None
    for k1 in range(2, nb - 3):
        s0 = bps.sse_flat(0, k1)
        for k2 in range(k1 + 1, nb - 1):
            sse = s0 + bps.sse_line(k1, k2) + bps.sse_line(k2, nb)
            if best is None or sse < best[0]:
                best = (sse, k1, k2)
    if best is None:
        return None
    _sse, k1, k2 = best
    a1 = bounds[k1][0]
    a2 = bounds[k2][0]
    best_raw = None
    for r1 in range(max(6, a1 - 6), min(m - 12, a1 + 6) + 1):
        s0 = ps.sse_flat(0, r1)
        for r2 in range(max(r1 + 4, a2 - 6), min(m - 4, a2 + 6) + 1):
            sse = s0 + ps.sse_line(r1, r2) + ps.sse_line(r2, m)
            if best_raw is None or sse < best_raw[0]:
                best_raw = (sse, r1, r2)
    if best_raw is None:
        return None
    sse, r1, r2 = best_raw
    c = ps.mean(0, r1)
    _i1, s1 = ps.line_params(r1, r2)
    _i2, s2 = ps.line_params(r2, m)
    return (sse, r1, r2, c, s1, s2)


def refine_rise_knee(t, y):
    """Onset of a sustained rise from the smoothed curve's knee.

    A single flat+line fit misplaces the knee when operating levels make
    the early baseline wander: the line absorbs the last pre-rise plateau
    as part of the rise.  Instead, scan for the earliest time whose
    preceding 10 days are flat on the smoothed curve (range < 0.10 in
    log) while the curve rises promptly (7 days: >= 0.15) and
    substantially (20 days: >= 0.25).  Returns the onset, or None.
    """
    m = len(t)
    if m < 20:
        return None
    sm = []
    for i in range(m):
        lo = max(0, i - 3)
        hi = min(m, i + 4)
        sm.append(median(y[lo:hi]))

    def sm_at(x):
        j = bisect_left(t, x)
        return sm[j] if j < m else sm[-1]

    for k in range(6, m - 6):
        T = t[k]
        if T - 10.0 < t[0]:
            continue
        a = bisect_left(t, T - 10.0)
        b = bisect_right(t, T)
        pre_idx = list(range(a, b))
        pre = [sm[i] for i in pre_idx]
        if len(pre) < 4:
            continue
        if max(pre) - min(pre) >= 0.10:
            continue
        # the pre-window must be flat in slope, not just in range: a
        # slowly rising window (e.g. a mid-rise plateau of a two-stage
        # rise) can pass a range-only test while still rising
        pt = [t[i] for i in pre_idx]
        n = len(pre)
        mt = sum(pt) / n
        my = sum(pre) / n
        den = sum((x - mt) ** 2 for x in pt)
        slope = (sum((pt[q] - mt) * (pre[q] - my) for q in range(n)) / den
                 if den > 0 else 0.0)
        if abs(slope) >= 0.005:
            continue
        mT = sm[k]
        # prompt / net rise over span-aware windows: a long slow rise
        # shows little in 7 days, so the windows scale with the span
        span_t = t[-1] - t[0]
        pw = max(7.0, 0.07 * span_t)
        nw = max(20.0, 0.20 * span_t)
        if sm_at(T + pw) - mT < 0.18:
            continue
        if sm_at(T + nw) - mT < 0.25:
            continue
        return 0.5 * (t[k - 1] + t[k])
    return None


def refine_rise_departure(t, y, tau, c, slope):
    """Onset from the first sustained departure above the pre-rise level.

    The flat+line fit lands late on accelerating rises (the line fits
    the steep part) and early when operating levels lift the early
    baseline.  Instead, take the pre-rise level from the fit, find the
    earliest time the smoothed curve sits >= 8% above it, stays there,
    and keeps rising (>= 25% by 20 days out), then step back by
    delta/slope (the time the rise needed to reach that 8%).  The
    baseline is then re-estimated from the 10 days before that
    departure and the search repeated once: an operating-level block
    sitting above the fit level (a plateau before the true rise) pushes
    the baseline up and the departure later, to the real rise.
    Returns the onset, or None.
    """
    m = len(t)
    if m < 20 or slope <= 0:
        return None
    sm = []
    for i in range(m):
        lo = max(0, i - 3)
        hi = min(m, i + 4)
        sm.append(median(y[lo:hi]))
    delta = 0.08
    span = t[-1] - t[0]
    nw = max(20.0, 0.20 * span)

    def sm_at(x):
        j = bisect_left(t, x)
        return sm[j] if j < m else sm[-1]

    def find_dep(level):
        for i in range(3, m - 5):
            if sm[i] < level + delta:
                continue
            if median(sm[i:i + 5]) < level + delta:
                continue
            if sm_at(t[i] + nw) - sm[i] < 0.25:
                continue
            t_cross = 0.5 * (t[i - 1] + t[i])
            # a step up (an operating-level block edge) is not a rise:
            # the smoothed slope over +-2 days of a jump is steep,
            # while a genuine rise climbs gradually even when fast
            lo2 = max(0, i - 2)
            hi2 = min(m, i + 3)
            if hi2 - lo2 >= 3 and t[hi2 - 1] > t[lo2]:
                step_slope = (sm[hi2 - 1] - sm[lo2]) / (t[hi2 - 1] - t[lo2])
                if step_slope > 0.10:
                    continue
            # the curve must not fall back to the baseline in the next
            # two weeks (an operating block ends and the level returns,
            # a rise does not)
            ret = [sm[j] for j in range(bisect_left(t, t_cross + 10.0),
                                        bisect_right(t, t_cross + 15.0))]
            if len(ret) >= 2 and median(ret) < level + 0.02:
                continue
            # step back by delta over the LOCAL slope at the crossing
            # (the rise's speed there, not its average -- accelerating
            # rises are much slower near the onset than on average)
            lo7 = max(0, i - 7)
            hi7 = min(m, i + 8)
            if hi7 - lo7 >= 3 and t[hi7 - 1] > t[lo7]:
                lslope = (sm[hi7 - 1] - sm[lo7]) / (t[hi7 - 1] - t[lo7])
            else:
                lslope = slope
            lslope = max(0.004, min(lslope, 0.12))
            back = min(delta / lslope, 0.15 * span)
            onset = t_cross - back
            return max(onset, t[0]), t_cross
        return None

    got = find_dep(c)
    if got is None:
        return None
    onset, t_cross = got
    # one baseline re-estimation from just before the departure
    pre = [sm[i] for i in range(bisect_left(t, t_cross - 12.0),
                                bisect_right(t, t_cross - 2.0))]
    if len(pre) >= 4:
        level2 = median(pre)
        if level2 > c + 0.02:
            got2 = find_dep(level2)
            if got2 is not None:
                onset, t_cross = got2
    # if the departure is followed at once by a long flat stretch, it
    # is an operating-level plateau, not the rise (dev-1: a 12-day
    # plateau at 11.1 sits just above the early baseline, then the rise
    # starts); the knee, which keys on a flat pre-window, is the right
    # estimator there, so report no departure
    for d0 in (0.0, 1.0, 2.0, 3.0):
        w = [(t[i], sm[i]) for i in range(bisect_left(t, t_cross + d0),
                                          bisect_right(t, t_cross + d0 + 10.0))]
        # a genuinely flat stretch must span most of the 10-day window;
        # a slow rise looks flat over the few days a sparse window holds
        if len(w) >= 4 and w[-1][0] - w[0][0] >= 8.0 and \
                max(x[1] for x in w) - min(x[1] for x in w) < 0.05:
            return None
    if abs(onset - tau) > 0.35 * span:
        return None
    return onset


def fit_spike(t, y, ps):
    """Best flat-high-flat split, searched on a binned series then mapped
    back to raw indices. Returns (sse_raw, k1, k2, c1, c2, c3) or None."""
    m = len(t)
    if m < 15:
        return None
    # bin to <= 120 bins by count for the 2-D search
    nb = min(120, max(9, m // 4))
    if m // nb < 2:
        nb = max(6, m // 2)
    if nb < 6:
        return None
    bsize = m / nb
    bt, by = [], []
    bounds = []
    for b in range(nb):
        a = int(round(b * bsize))
        c = int(round((b + 1) * bsize))
        if c <= a:
            continue
        bounds.append((a, c))
        bt.append(median(t[a:c]))
        by.append(median(y[a:c]))
    nb = len(bounds)
    if nb < 6:
        return None
    bps = Prefix(bt, by)
    best = None
    for k1 in range(3, nb - 3):
        s1 = bps.sse_flat(0, k1)
        for k2 in range(k1 + 1, nb - 2):
            sse = s1 + bps.sse_flat(k1, k2) + bps.sse_flat(k2, nb)
            if best is None or sse < best[0]:
                best = (sse, k1, k2)
    if best is None:
        return None
    _sse, k1, k2 = best
    a1 = bounds[k1][0]
    a2 = bounds[k2][0]
    # refine the segment edges on raw indices: a count-based bin can
    # straddle the true edges and cut the plateau (or the onset) short
    def sse3(x1, x2):
        return (ps.sse_flat(0, x1) + ps.sse_flat(x1, x2)
                + ps.sse_flat(x2, m))
    best_raw = (sse3(a1, a2), a1, a2)
    # keep the middle from collapsing onto a single high reading (a
    # glitch fits perfectly as a 1-reading flat segment)
    min_mid = max(3, (a2 - a1) // 2)
    for x1 in range(max(3, a1 - 6), min(a1 + 7, a2 - 1)):
        for x2 in range(max(x1 + min_mid, a2 - 6), min(a2 + 7, m - 2)):
            s = sse3(x1, x2)
            if s < best_raw[0]:
                best_raw = (s, x1, x2)
    _s, a1, a2 = best_raw
    sse_raw = ps.sse_flat(0, a1) + ps.sse_flat(a1, a2) + ps.sse_flat(a2, m)
    return (sse_raw, a1, a2,
            ps.mean(0, a1), ps.mean(a1, a2), ps.mean(a2, m))


# --- tail departure (rule C and unconfirmed tails) -------------------------

def tail_departure(active_t, fit_y, fit_t, is_fit):
    """A clear upward departure confined to the very tail, or None.

    active_t: active timestamps including glitches. fit_y/fit_t: values
    used for fitting (glitches removed). Returns the index (into the
    active series) where the tail departure starts, or None.
    """
    n = len(active_t)
    if n < 8:
        return None
    # scan possible tail starts: tail = last K readings, K = 2..8
    for k in range(2, min(8, n - 5) + 1):
        j = n - k  # tail starts at active index j
        tail_vals = [fit_y[i] for i in range(len(fit_t))
                     if fit_t[i] >= active_t[j]]
        pre_vals = [fit_y[i] for i in range(len(fit_t))
                    if fit_t[i] < active_t[j]][-10:]
        if len(tail_vals) < 2 or len(pre_vals) < 5:
            continue
        pre_med = median(pre_vals)
        tail_med = median(tail_vals)
        if tail_med - pre_med < TAIL_RATIO:
            continue
        if min(tail_vals) < pre_med + math.log(1.1):
            continue
        # non-decaying tail: a restart transient decays back to the
        # baseline, so its LAST reading sits near the pre level; a
        # sustained departure stays well above it even when noisy
        # (comparing last to first is noise-dominated for short tails)
        if tail_vals[-1] < pre_med + math.log(1.25):
            continue
        # the tail must not be the decaying end of a higher excursion:
        # if the readings just before it sit well above the tail level,
        # the series is falling, not departing (a transient's tail)
        before = [fit_y[i] for i in range(len(fit_t))
                  if fit_t[i] < active_t[j]][-3:]
        if len(before) >= 2 and median(before) > tail_med + math.log(1.15):
            continue
        # not a return to an earlier high regime: the tail level must
        # exceed every earlier sustained level, not just the last one
        early = [fit_y[i] for i in range(len(fit_t))
                 if fit_t[i] < active_t[j]]
        if early:
            # highest sustained earlier level (rolling 5-median)
            best_early = None
            for i in range(len(early)):
                lo = max(0, i - 2)
                hi = min(len(early), i + 3)
                mm = median(early[lo:hi])
                if best_early is None or mm > best_early:
                    best_early = mm
            if best_early is not None and \
                    tail_med <= best_early + math.log(1.08):
                continue
        return j
    return None


# --- main classification ----------------------------------------------------

def classify(t_all, v_all):
    n = len(t_all)
    if n == 0:
        return ("insufficient_data", None)
    is_floor = split_floor(t_all, v_all)
    act_t = [t_all[i] for i in range(n) if not is_floor[i]]
    act_v = [v_all[i] for i in range(n) if not is_floor[i]]
    # Rule A: fewer than 15 active readings (glitches count as active).
    if len(act_t) < 15:
        return ("insufficient_data", None)
    # Rule B: active span under 14 days.
    if act_t[-1] - act_t[0] < 14.0:
        return ("insufficient_data", None)

    # Glitches: values far from the local level, isolated.
    act_y = [math.log(x) for x in act_v]
    bad = detect_glitches(act_t, act_y)
    fit_t = [act_t[i] for i in range(len(act_t)) if not bad[i]]
    fit_y = [act_y[i] for i in range(len(act_t)) if not bad[i]]
    fit_v = [act_v[i] for i in range(len(act_t)) if not bad[i]]
    if len(fit_t) < 10:
        return ("no_change", None)

    ps = Prefix(fit_t, fit_y)
    m = len(fit_t)
    sse0 = ps.sse_flat(0, m)
    if sse0 <= 1e-12:
        return ("no_change", None)
    bic0 = bic(sse0, m, 1)

    step = fit_step(fit_t, fit_y, ps)
    rise = fit_rise(fit_t, fit_y, ps)
    spike = fit_spike(fit_t, fit_y, ps)

    step_ok = False
    step_bic = None
    if step is not None:
        sse1, k1, c1, c2 = step
        if c2 - c1 >= STEP_RATIO:
            step_ok = True
            step_bic = bic(sse1, m, 3)

    rise_ok = False
    rise_bic = None
    rise_end = 0.0
    if rise is not None:
        sse2, k2, c, slope = rise
        if slope > 0:
            _icept, _s = ps.line_params(k2, m)
            end_val = _icept + _s * fit_t[-1]
            rise_end = end_val - c
            if rise_end >= RISE_END:
                rise_ok = True
                rise_bic = bic(sse2, m, 3)

    spike_ok = False
    spike_bic = None
    over_ok = False
    if spike is not None:
        sse3, a1, a2, d1, d2, d3 = spike
        # Trim the binned middle segment to its elevated core: readings
        # clearly above the pre baseline.  (A count-based bin can straddle
        # a long gap, so the raw segment span overstates the elevation.)
        thr = d1 + 0.4 * (d2 - d1)
        core = [i for i in range(a1, a2) if fit_y[i] > thr]
        if core:
            mid_span = fit_t[core[-1]] - fit_t[core[0]]
            mid_n = len(core)
        else:
            mid_span, mid_n = 0.0, 0
        # peak over the PRE baseline; recovery measured as the fraction
        # of the elevation given back by the post level
        peak = d2 - d1
        if peak > 1e-9:
            recovered = (d2 - d3) / peak
        else:
            recovered = 0.0
        if peak >= SPIKE_PEAK and mid_span >= SPIKE_MIN_DAYS \
                and mid_n >= SPIKE_MIN_N:
            # small cores must look like a bump, not a decay: a restart
            # transient is highest at its first reading and only falls,
            # while a spike rises to a peak before it falls
            shape_ok = True
            if mid_n <= 5 and core:
                core_vals = [fit_y[i] for i in core]
                if max(core_vals) <= core_vals[0]:
                    shape_ok = False
            if shape_ok and recovered >= 0.5 and d3 - d1 <= math.log(1.5):
                spike_ok = True
                spike_bic = bic(sse3, m, 5)
            elif shape_ok and d3 - d1 >= STEP_RATIO:
                over_ok = True

    def confirmed(onset):
        pre = [tt for tt in act_t if tt < onset]
        post = [tt for tt in act_t if tt >= onset]
        if len(pre) < 5 or len(post) < 6:
            return False
        if pre[-1] - pre[0] < 8.0:
            return False
        if post[-1] - post[0] < 12.0:
            return False
        return True

    def onset_at(k):
        if k <= 0:
            return fit_t[0]
        if k >= m:
            return fit_t[-1]
        return 0.5 * (fit_t[k - 1] + fit_t[k])

    def transition_ratio(onset, c1, c2):
        """Time to reach near the final level, over the post-onset span."""
        target = c2 - 0.1 * (c2 - c1)
        post_span = fit_t[-1] - onset
        if post_span <= 0:
            return 0.0
        # rolling median (window 5) of the post-onset values
        for i in range(m):
            if fit_t[i] < onset:
                continue
            lo = max(0, i - 2)
            hi = min(m, i + 3)
            if median(fit_y[lo:hi]) >= target:
                return (fit_t[i] - onset) / post_span
        return 1.0

    choice = None  # (label, onset)
    cands = []
    if step_ok and step_bic < bic0 - BIC_MARGIN:
        cands.append(("step", step_bic))
    if rise_ok and rise_bic < bic0 - BIC_MARGIN:
        cands.append(("rise", rise_bic))
    if spike_ok and spike_bic < bic0 - BIC_MARGIN:
        cands.append(("spike", spike_bic))

    if spike_ok and spike_bic is not None and spike_bic < bic0 - BIC_MARGIN:
        # a spike's middle sits strictly above both sides, so it cannot
        # be confused with a step or a rise; it wins when it fits best
        others = [b for (k, b) in cands if k != "spike"]
        if not others or spike_bic <= min(others):
            _s, a1, _a2, _d1, _d2, _d3 = spike
            choice = ("spike_recovery", onset_at(a1))

    if choice is None and ("rise" in [k for k, _ in cands] or
                           "step" in [k for k, _ in cands]):
        if rise_ok and step_ok:
            if rise_bic < step_bic * 1.0 and \
                    step[0] > 0 and rise[0] < step[0] * 0.92:
                choice = ("sustained_rise", onset_at(rise[1]))
            else:
                # step-shaped, but a slow transition means a rise
                tr = transition_ratio(onset_at(step[1]), step[2], step[3])
                if tr > 0.40 and rise_end >= RISE_END:
                    choice = ("sustained_rise", onset_at(rise[1]))
                else:
                    choice = ("step_stable", onset_at(step[1]))
        elif rise_ok:
            choice = ("sustained_rise", onset_at(rise[1]))
        elif step_ok:
            choice = ("step_stable", onset_at(step[1]))
    if choice is None and over_ok and step_ok:
        choice = ("step_stable", onset_at(step[1]))

    if choice is not None:
        label, onset = choice
        if label == "sustained_rise":
            # Refine the knee.  The departure estimator (first sustained
            # move above the pre-rise level, stepped back by delta/slope)
            # is the most accurate on accelerating rises, where the
            # flat+line fit lands late; the smoothed knee is best when
            # a flat plateau precedes the rise; the two-line fit is the
            # fallback.  Trust the departure when it agrees with the
            # knee or with the log fit (a departure fooled by an
            # operating level agrees with neither).
            ps_lin = Prefix(fit_t, fit_v)
            span = fit_t[-1] - fit_t[0]
            tol = max(7.0, 0.12 * span)
            refined = None
            lin_onset = None
            r2 = fit_rise_2seg(fit_t, fit_v, ps_lin)
            if r2 is not None:
                _sse, k1, _k2, c2s, s1, _s2 = r2
                if s1 > 0 and c2s > 0:
                    _i, _sl = ps_lin.line_params(_k2, m)
                    end_lin = _i + _sl * fit_t[-1]
                    if end_lin / c2s >= 1.25:
                        lin_onset = onset_at(k1)
            if lin_onset is None:
                rl = fit_rise_linear(fit_t, fit_v, ps_lin)
                if rl is not None:
                    _sse, kl, cl, sl = rl
                    if sl > 0 and cl > 0:
                        _ic, _sl2 = ps_lin.line_params(kl, m)
                        end_lin = _ic + _sl2 * fit_t[-1]
                        if end_lin / cl >= 1.25:
                            lin_onset = onset_at(kl)
            knee = refine_rise_knee(fit_t, fit_y)
            dep = None
            if rise is not None and rise[3] > 0:
                dep = refine_rise_departure(fit_t, fit_y, onset,
                                            rise[2], rise[3])
            if dep is not None and ((knee is not None and
                                     abs(dep - knee) <= tol) or
                                    abs(dep - onset) <= tol):
                refined = dep
            elif knee is not None and lin_onset is not None and \
                    abs(knee - lin_onset) <= tol:
                refined = knee
            elif lin_onset is not None:
                refined = lin_onset
            elif dep is not None:
                refined = dep
            if refined is not None and abs(refined - onset) <= 0.35 * span:
                onset = refined
        onset = min(max(onset, t_all[0]), t_all[-1])
        if confirmed(onset):
            return (label, round(float(onset), 4))
        # Not confirmed: fall through to the tail check.  A change the
        # fits found but cannot confirm is often a transient (a brief
        # end elevation that decays back) -- that is no_change, not
        # insufficient -- while a sustained tail departure is rule C.

    # No confirmed change: a clear departure confined to the tail is
    # insufficient_data (rule C); otherwise the baseline is unchanged.
    if tail_departure(act_t, fit_y, fit_t, None) is not None:
        return ("insufficient_data", None)
    return ("no_change", None)


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out, separators=(",", ":")) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
