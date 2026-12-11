# Dense history-conditioned transition protocol

Follow-up authorized after the shared-history comparison. Freeze before viewing results: parent and four pilots; centered Aeroplane/Dinosaur FW,SW,TR1 references; noise seeds2026–2028; shared parent call6 Neutral/55%/85% histories plus independent4-second autoregressive rollouts. No training/default changes.

Grid:40–90% Dinosaur in2.5-percentage-point increments, plus0/100% endpoints. Reuse hash-verified common weights from the prior probe; exactly regenerate60% in every model/reference/noise/mode stream before accepting cached samples. All inference on CPU, two threads/worker. Same source and conventions as previous probe.

Compute each noise seed separately: endpoint-normalized mean-pose projection; all upward10/50/90% crossing brackets; linearly interpolated estimates only inside sampled dense intervals;10–90% width with conservative bracket bounds; maximum sampled slope and total negative variation. Flag multiple crossings or crossings outside40–90% as ambiguous/censored; never infer resolved widths across sparse endpoint gaps. Width and threshold are diagnostic proxies, not perceptual style quality or statistical significance. Inspect full-joint adjacent changes and endpoint preservation too. Compare30% with same-continuation-seed15%, never select checkpoints by averaging away seed reversals.

A transition narrower than2.5 percentage points may remain unresolved. Fixed-prediction and autoregressive summaries have different time horizons. No new training or promotion gate is being introduced. Outputs: `runs/history_mask_pilot_v1_20261110/dense_history/`.
