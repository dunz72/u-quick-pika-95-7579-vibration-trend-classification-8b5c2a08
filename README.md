# Vibration Trend Classification

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/dunz72/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/dunz72/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A robust classifier for vibration time series, written in Python 3.13 standard library only (no third-party dependencies).

## What it does

`main.py` reads one UTF-8 JSON line per case from `MAKEFUN_INPUT_DIR/<id>.in` (keys `timestamps` and `values`, 4 to 30,000 readings, times in elapsed days, values positive amplitudes) and writes one UTF-8 JSON line to `MAKEFUN_OUTPUT_DIR/<id>.out` with keys `label` and `onset_time`.

Labels:

- `sustained_rise` — the baseline keeps rising through the end (linear, accelerating, two-stage, or slowing but still rising).
- `step_stable` — the baseline moves to a persistent higher plateau, abruptly, across an inactive period, or along a finite ramp.
- `spike_recovery` — a genuine multi-reading, multi-day elevation peaks and then recovers fully or mostly toward the earlier baseline.
- `no_change` — the baseline stays essentially unchanged, including negligible drift.
- `insufficient_data` — rules A/B/C exactly as the competition rules state.

## Approach

1. **Active/inactive split** — inactive periods log low floor readings; the split is the largest multiplicative gap in the lower 70% of sorted values, accepted only when the gap is at least 3x and the low cluster median is under 0.2x the high cluster median.
2. **Rules A/B first** — fewer than 15 active readings, or an active span under 14 days, means `insufficient_data` regardless of shape.
3. **Glitch and burst removal** — isolated readings (and 2–4 reading bursts) that deviate strongly from both neighbouring medians while the two sides agree are removed, guarded by a recurring-levels test so genuine operating modes are never eaten.
4. **Two operating levels** — when the clean values form two clusters interleaved in time, the series is analysed on its low-mode trace (the median of the sub-gap readings per window), because the plain median jumps with the mix, not the baseline.
5. **Spike first** — a run of at least 4 readings spanning at least 2 days clearly above a causal envelope, with a peak and a recovery toward the earlier baseline; restart transients (a sudden jump at the first reading) are excluded.
6. **Rule C** — a clear upward departure only at the very end, with 2–5 elevated readings, is `insufficient_data` unless an earlier change is already confirmed.
7. **Step vs sustained rise** — on a 5-point-median log series: a step is found at the first sustained 50% crossing when the following readings stay near the end level; otherwise a sustained rise is confirmed when the total rise is large enough, with the onset from a walk-back to the 15% level, corrected earlier by a guarded slope trigger and a segmented flat-then-linear fit when the series was already rising before the walk-back start.

## Validation

- Kit public examples: **8/8** (house scorer, score 100).
- Own synthetic suite (23 cases covering every label plus gaps, glitches, restart transients, weekly cycles, and the insufficient-data rules): **23/23**.
- Multi-seed robustness sweep (10 seeds x 9 shapes): **86/90**. The 4 misses are all `sustained_rise` onsets for the accelerating shape, 0.5–3.7 days past the checker's ±4-day bracket; the label is correct in every case.
- A single 30,000-reading case runs in ~0.57 s (cap 1.2 s).

## Run

```sh
MAKEFUN_INPUT_DIR=<input-dir> MAKEFUN_OUTPUT_DIR=<output-dir> python3 main.py
```

## License

MIT. See [LICENSE](LICENSE).
