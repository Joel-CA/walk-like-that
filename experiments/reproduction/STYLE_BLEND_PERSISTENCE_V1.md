# Long-hold style blend diagnostics — 2026-10-29

**The 50/50 Aeroplane–Dinosaur history effect persists through 20 seconds across all three tested seeds and reference pairs.** The checks do not establish memorization or persistence beyond the tested duration. No weights or evaluation settings were changed.

## Protocol

Frozen epoch100 checkpoint (SHA256 9622fa9d384afa8fed817fcc1db06e24816be6b001b346759fc034230cdce245); baseline attention +2/-1; forward command 0.8 m/s. FW/SW/TR1 conditioning windows match the prior sweep. Weights are 40%,50%,60% Dinosaur. Noise seeds 2026–2028 are matched across histories and weights. Eight-second endpoint warmups prepare Aeroplane/Dinosaur histories, then directly switch to the blend for 20 seconds; a third branch starts from the same Neutral history. This is not the earlier gradual slider sweep.

Early/middle/late windows are seconds 1–4, 7–10 and 17–20. History gap is mean per-joint distance between A-history and B-history time-averaged heading-local poses; it is not trajectory error or a style probability. Ranges below span three noise seeds, not confidence intervals.

## Late history gap (seconds 17–20)

| Reference clips | 40% Dinosaur | 50% Dinosaur | 60% Dinosaur |
| --- | ---: | ---: | ---: |
| FW | 13.30–13.39 cm | 12.54–12.89 cm | 0.11–0.44 cm |
| SW | 0.00–0.00 cm | 11.25–11.47 cm | 0.00–1.01 cm |
| TR1 | 0.00–2.64 cm | 12.73–13.19 cm | 0.00–0.06 cm |

## 50/50 wrist separation at the end of the hold

| Reference clips | Neutral history | Aeroplane history | Dinosaur history |
| --- | ---: | ---: | ---: |
| FW | 0.323–0.324 m | 1.316–1.321 m | 0.323–0.324 m |
| SW | 1.262–1.272 m | 1.262–1.272 m | 0.406–0.407 m |
| TR1 | 0.354–0.356 m | 1.291–1.324 m | 0.354–0.356 m |

## Interpretation and next recommendation

The large 50/50 gap survives longer holds and multiple seeds: it is not explained by the live viewer buffer or one random draw. Some 40/60% conditions converge, so history dependence is localized and reference-dependent rather than uniform over all mixtures. The Neutral-history branch can produce an early intermediate pose that settles toward an endpoint; a short preview can therefore overstate sustained interpolation. These observations support persistent history dependence within the tested 20-second horizon, not a mathematical claim of permanent attractors or discontinuity.

The highest-value next experiment is an inference-only paired comparison at 50/50 of the baseline past-attention setting against one prespecified weaker-history setting, with the same checkpoint, references, seeds and initial histories. Quantify both reduced history gap and any loss of continuity/foot behavior. Inspect the implemented attention mask semantics before choosing that setting. Do not retrain or weaken history in the default demo merely to make interpolation look better. This follow-up is a recommendation, not a run performed here.

These checks do not compare generated motion against training sequences and cannot establish memorization. They cover one style pair, three reference clip types, three seeds, one command and one checkpoint. Distinct clip movement types are a reference-conditioning confound. Post-hoc diagnostics must remain separate from the frozen benchmark.

## Artifacts and validation

Local gallery: `runs/style_blend_persistence_20261029/index.html`. Six GIFs show early/late 50/50 runs: rows are seeds and columns are Neutral/Aeroplane/Dinosaur starting histories. Three diagnostic plots show gap evolution and wrist span. The directory includes full 81 rollout NPZs, framewise CSVs, 243 summary-window records, 81 gap records, protocol manifest and verification.json.

All 81 rollouts have finite 600-frame features and unit mixed latents. All six GIFs decode through 45 frames (three seconds at 15 FPS); source hash and coverage verified. Eight targeted posture, window-selection, steering and SLERP tests passed. No cluster jobs, training or remote modifications.

Reproduce with `python -m walk_like_that.evaluation.style_blend_persistence --checkpoint runs/carc/reproduction_all100_v1/demo/epoch100.pt --data data/100style.pkl --output runs/new_persistence_check`. See README for environment/thread settings; output directory must be new.
