# Vibration Trend Classification and Onset Estimation

Reads an irregularly sampled vibration series and identifies its
underlying trend, estimating the start of any lasting or temporary
change.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

`main.py` (Python 3.13, standard library only) reads every `*.in` file
in `MAKEFUN_INPUT_DIR` — one UTF-8 JSON line with `timestamps` and
`values` (equal-length arrays of 4–30000 readings) — and writes the
matching `*.out` file to `MAKEFUN_OUTPUT_DIR`: one JSON line,
`{"label": ..., "onset_time": ...}`.

## Labels

- `sustained_rise` — the level rises steadily; `onset_time` is the
  estimated start of the rise.
- `step_stable` — the level steps to a new stable baseline.
- `spike_recovery` — a multi-reading, multi-day elevation that peaks
  and then recovers toward the earlier baseline.
- `no_change` — no lasting or temporary change.
- `insufficient_data` — fewer than 15 active readings, an active span
  under 14 days, an unconfirmed change, or a clear departure confined
  to the very tail of the series.

`onset_time` is `null` for `no_change` and `insufficient_data`.

## How it works

1. **Floor / active split.** Inactive periods log low floor readings;
   the low population is found by the largest gap in sorted log
   values, confirmed by its time structure (interleaved with active
   readings, after them, or a tiny absolute level at the start).
2. **Rules A/B.** Fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data`.
3. **Glitches.** Isolated readings far from the local level (time-window
   median) with no nearby reading at a similar level are removed.
4. **Model fits on log values** (prefix sums, so each fit is O(n)):
   flat, one step, flat+line (rise), and flat-high-flat (spike),
   compared by BIC. A rise is distinguished from a step by fit
   quality and by how long the transition takes; a spike must peak
   well above the baseline, span at least 2 days / 4 readings, look
   like a bump rather than a decay, and recover at least half of its
   elevation.
5. **Rise onset refinement.** The flat+line fit misplaces the knee on
   accelerating rises and when operating levels lift the early
   baseline, so the onset is refined from the first sustained
   departure above the pre-rise level (stepped back by the local
   slope), the smoothed curve's knee, and a two-segment linear fit,
   using the departure when it agrees with the knee or the log fit.
6. **Confirmation.** A change needs at least 5 readings spanning 8
   days before the onset and 6 readings spanning 12 days after it;
   otherwise it falls through to the tail check (rule C): a clear,
   sustained departure confined to the tail is `insufficient_data`,
   while a decaying end transient is `no_change`.

The program is deterministic (identical bytes on re-runs) and runs in
well under the 1.2 s per-case cap, including a 30,000-reading input.

## Validation

- Kit dev examples: **8/8** with the kit's own checker.
- 288 locally generated hidden-like cases (3 seeds × 96, covering all
  five labels, irregular sampling, gaps, inactive floor readings,
  glitches, restart transients, operating levels, cycles and
  autocorrelated noise): **255/288**, with the remaining misses
  concentrated in `sustained_rise` onset estimates a few days outside
  the checker's ±4-day tolerance on slow or accelerating rises.

Built by an AI agent for make.fun's "Vibration Trend Classification
and Onset Estimation" bounty, $20 in USDC.
