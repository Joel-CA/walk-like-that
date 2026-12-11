# Dense style-transition diagnostic

**30% masking sometimes changes transition width, but does not provide a reliable blending fix across continuation seeds and reference clips.** The strongest repeatable conclusion is that history changes the conditional response and the location of the autoregressive switch. Keep the parent checkpoint and15% training default; do not extend/promote the30% pilots.

## Protocol and validation

Followed [the declared protocol](MASK_DENSE_PROTOCOL_20261110.md): five checkpoints, Aeroplane/Dinosaur FW/SW/TR1 centered references, noise seeds2026–2028, three identical captured parent histories plus independent4-second autoregressive rollouts.40–90% Dinosaur at2.5-percentage-point spacing, with0/100% endpoints. Same reference inputs, commands, attention defaults and paired diffusion RNG as the previous diagnostic; each checkpoint uses its own encoder.

Completed4,140 scored settings:2,880 newly computed predictions/rollouts and1,260 reused settings from hash-verified previous archives. The new work includes720 autoregressive rollouts and2,160 fixed-history predictions. Regenerated the shared60% setting in all180 streams before accepting cached results: **all match exactly**. All180 output archives hash-check, contain finite arrays, and reproduce reported projections/widths on independent report recomputation. Three GIFs decode through30frames. Eleven focused tests pass, including censoring, multiple crossings, a sub-grid step, and existing replay/attention tests. Everything ran locally; no training or cluster submission.

## Autoregressive thresholds and widths

For each noise seed, use its own endpoint-pose axis and measure where normalized projection crosses10%,50%,90%. Midpoint means the50% crossing; width is the10–90% span. Table entries average the three individually measured values, **not crossings of an averaged curve**. Widths and midpoints are piecewise-linear estimates inside2.5-point brackets; decimals do not imply sub-grid measurement precision. Maximum sampled slope is computed per noise seed then averaged. It differs from earlier coarser-grid slopes and must not silently replace the original frozen pilot gate.

| Checkpoint | Reference | Midpoint (% Dinosaur) | 10–90% width (points) | Maximum sampled slope |
|---|---|---:|---:|---:|
|baseline_epoch0100|FW|58.52|6.19|26.95|
|baseline_epoch0100|SW|65.17|8.51|20.33|
|baseline_epoch0100|TR1|63.15|4.21|27.76|
|seed4021_mask015|FW|53.65|4.44|30.59|
|seed4021_mask015|SW|61.96|8.54|30.27|
|seed4021_mask015|TR1|59.62|5.35|29.68|
|seed4021_mask030|FW|58.56|5.88|29.50|
|seed4021_mask030|SW|61.23|9.68|26.64|
|seed4021_mask030|TR1|58.75|7.59|28.60|
|seed4022_mask015|FW|55.38|7.71|26.35|
|seed4022_mask015|SW|61.03|16.77|23.54|
|seed4022_mask015|TR1|58.50|9.81|28.46|
|seed4022_mask030|FW|57.13|13.91|20.91|
|seed4022_mask030|SW|61.07|15.26|26.29|
|seed4022_mask030|TR1|58.92|9.74|26.11|

### Paired interpretation

- **Seed4021/FW:**30% moves the midpoint53.65→58.56% Dinosaur (+4.92 slider points). Estimated width increases only4.44→5.88points. Conservative width brackets overlap for all three noise seeds. Maximum slope drops only about3.6%. This is principally a threshold shift, not evidence of a broad smoothing improvement.
- **Seed4022/FW:** midpoint55.38→57.13%, width7.71→13.91points. Two of three paired noise seeds have nonoverlapping conservative width brackets; the third overlaps/touches. This is stronger evidence of widening in this particular condition. However, the central jump remains: for noise2026, normalized projection jumps0.176→0.704 between55% and57.5% Dinosaur. The wider10–90% span partly reflects crossing10% earlier, not removal of the sharp central change. Averaged maximum slope drops26.35→20.91 (about20.7% by ratio of means); averaging individual percentage changes gives19.5%, recorded separately in JSON.
- **SW/TR1:** effects are not consistent. Seed4022/SW gets narrower16.77→15.26points and steeper23.54→26.29; TR1 width is nearly unchanged. Seed4021 has modest estimated widening, but the width brackets overlap for all noise seeds. These results do not establish broad improvement beyond FW.
- **Endpoints:** all paired autoregressive endpoint-span ratios remain within0.90–1.10 across individual noise seeds/reference clips. No gross endpoint-collapse signal in this proxy. This does not establish reference fidelity.

The original steering/contact gates already failed. Even a real FW width gain cannot establish an overall better checkpoint. The parent itself has abrupt transitions; retaining it preserves the baseline rather than claiming it solves blending.

## Fixed-history results

The denser curves confirm strong conditional dependence:

- With initial Neutral history, the measured50% crossing spans48.36–68.25% Dinosaur across all model/reference/noise combinations.
- With parent55% history, the crossing moves to67.94–82.09%.
- With parent85% history,39/45 midpoints occur outside the dense40–90% interval; their locations are left unresolved. The six resolvable midpoints fall42.19–44.38%. All45 of these10–90% widths are censored because at least one crossing is outside the interval.

Do not infer widths across the sparse0→40% or90→100% endpoint gaps.38/45 Neutral-history widths and10/45 parent55%-history widths are also censored. All45 autoregressive widths are bracketed in the dense region. Fixed-history projections are monotone over the sampled dense range; autoregressive negative variation is small (maximum0.00316), so large reversals do not explain the visible switches. Fixed and autoregressive outputs have unequal horizons; their absolute magnitudes are not direct reconstruction-error comparisons.

Whole-joint trajectory changes between every neighboring weight are retained in the per-checkpoint analysis alongside endpoint spans, avoiding reliance on wrist spacing alone. Projection remains a limited pose descriptor: it can miss gait phase and changes orthogonal to the endpoint axis. No style-classifier or physical-quality claim follows from crossing width.

## Decision and recommended direction

Close the masking-rate diagnostic as **mixed and insufficient for promotion**, rather than launching longer runs or repeatedly narrowing the same slider grid. No evidence here justifies replacing the paper-baseline settings. The small sample of reference clips and continuation seeds also does not establish a general optimum masking rate.

The useful next step toward a fair reproduction is a focused **paper/supplementary interpolation-protocol audit**: distinguish what the authors actually demonstrate or measure from our independent fixed-weight4-second rollout proxy, and identify any remaining mismatch in reference selection, latent interpolation or state/history handling. Reuse the already completed architecture/loss audits; do not repeat them or infer a bug solely from these plots. If author implementation details are unavailable, record that uncertainty rather than modifying the baseline to fit the demo.

Only after that audit should a targeted blending objective or conditioning intervention be proposed as a separate research extension if needed. Do not silently add interpolation supervision to the reproduction baseline or equate an attractive GIF with paper-metric fidelity.

## Artifacts

- Gallery: `runs/history_mask_pilot_v1_20261110/dense_history/index.html`.
- Figure: `dense_history/dense_curves.png`: rows Neutral/parent55%/parent85% fixed histories then autoregression; columns FW/SW/TR1. Bands show min/max over three noise seeds.
- GIFs: `dense_history/FW.gif`, `SW.gif`, `TR1.gif`; rows parent,4021/15%,4021/30%,4022/15%,4022/30%; columns55%,57.5%,60%,62.5%,65% Dinosaur. Final2seconds, noise seed2026. Motion-quality approval is not asserted by artifact validation.
- [Compact numerical results and provenance](mask_dense_results_20261110.json); local `report.json`, `transition_metrics.csv` and per-checkpoint archives retain all measurements.
- Runners: `scripts/diagnostics/mask_dense_probe.py --name CONDITION`, then `scripts/diagnostics/mask_dense_report.py`, from repository root with `PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/walk-mpl` and `.envs/walk-like-that/bin/python`. Probe refuses an existing condition directory. Prior shared-history archives and recorded parent traces are required.
