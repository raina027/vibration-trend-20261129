# Vibration Trend Classification and Onset Estimation

Classifies a vibration time series into one of five labels
(`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`) and estimates the change onset time when applicable.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads each `.in` file (one JSON line: `{"timestamps": [...], "values": [...]}`)
and writes the same-stem `.out` file (one JSON line:
`{"label": ..., "onset_time": ...}`).

## Method

- Inactive (floor) readings are separated from active ones by the largest
  log-gap that splits off a low absolute cluster; isolated glitches are
  excluded from level estimates but still count as active timestamps.
- Rules A/B/C of the brief are applied first (`<15` active readings,
  active span `<14` days, or a tail-only departure of 2-5 elevated
  readings with too little time to confirm).
- Change detection uses median end-to-end and CUSUM best-split shifts in
  log space, with a separation test to reject two-level oscillation.
- Spikes require a clear peak, a multi-reading multi-day elevated group,
  and a recovery after it. Step vs. sustained rise is decided by the
  transition duration and the late Theil-Sen slope.
- Onsets are fitted by least squares: a step fit for `step_stable`, a
  log-linear envelope fit for `sustained_rise`, and a grid fit over
  onset x duration for `spike_recovery`.

Python 3.13, standard library only. Deterministic; under 1.2 s per case.
