# Implementation notes

The supplied PDF is the method specification; the uploaded plan describes prior
intent and is not executable instructions. The starting repository had CAMDM as
a submodule and an unfinished BVH pipeline, but no neural models or trainer.
Existing staged submodule additions and unrelated deletions were preserved.

| Component | Implemented behavior |
|---|---|
| Representation, Eq. 6 | root xyz + 6D root orientation + parent-local joint rotations + heading-frame link xyz/6D orientations; D=15J+3 for J bodies including root |
| Frames | metres, z up, x forward; one shared ground-projected heading frame anchored at last past frame; style frame anchored at its first frame |
| Style encoder | four-layer transformer, learned register, padding mask, unit output; independent 1–5 s sample from same clip |
| Denoiser | four-layer transformer; learned diffusion timestep table; individual style, trajectory, past, past-difference and future token projections |
| Defaults | d=256, FF=1024, 4 heads, dropout=.2, GELU; 10 past, 20 future, 30 FPS; 8 cosine DDPM steps; Adam 1e-4, 100 epochs |
| Training | x0 reconstruction plus velocity, FK position/orientation consistency and reference-contact foot losses; joint encoder/denoiser gradients; .15 past masking |
| Attention, Eq. 3 | additive bias to style key column (+2) and past/difference key columns (-1) in every layer at inference |
| Velocity, Eq. 4–5 | heading-local position feedback; wrapped past-averaged yaw error; gain F-duration inverse; desired state bounded to .5 m/rad |
| Autoregression | model's own generated state; recompute heading frame per call; 3-frame overlap, linear position/spherical rotation blend; early calls on command changes |
| RL data | randomized command segments and cached style windows; offline NPZ references |
| RL baseline | MuJoCo procedural ball-joint character and clipped PPO; details and omissions in README |
| Evaluation | classifier training, per-style FID/accuracy, foot sliding, trajectory errors; Matplotlib/keyboard and physics viewers |

Loss weights, exact geometric reductions, trajectory yaw encoding (sin/cos),
classifier design, command sampling ranges and embodiment are reproduction
choices where author code/assets or complete parameters are unavailable. No
claim of matching the paper's numerical results is made. The sin/cos pair
encodes only yaw and avoids wrap discontinuities; it cannot constrain root
roll/pitch. Biasing includes difference tokens as part of the past context.

Motion scaling is a checkpointed scalar (default 1). Positions use SI units and
rotations use row-based 6D consistently; there are no test-style normalization
statistics leaking into training. Motion derivatives store translation deltas
and relative rotations; the first past-difference token is zero. FK is fully
differentiable. The actual root frame conversion is tested against arbitrary
world translations/yaw rotations.

Checkpoint resume is at epoch boundaries (including checkpoints written after
an early `--max-steps` exit); exact mid-epoch replay is not provided. RNG and
optimizer states are stored. Configuration and skeleton compatibility are checked.

## Validation

Validation: **25 tests passed** on CPU, and the environment dependency check
reports no broken dependencies.

`tests/test_pipeline.py` exercises parsing the bundled CAMDM example, channel
order/units, rotation round trips, shared-frame invariance, differentiable FK,
held-out split isolation, style padding invariance, joint style/diffusion
backpropagation, cosine noising, reverse sampling, bias columns, antipodal latent
interpolation, bounded/wrapped feedback, FID identity, GAE episode boundaries,
checkpoint loading, multi-window autoregression, MuJoCo versus FK agreement, a
physics step, and a PPO update. These are functional checks with an untrained
small model; they do not establish motion quality, real-time speed or convergence.

`tests/test_preprocess.py` covers the native ZIP directory layout, macOS metadata
exclusion, native and custom cut CSVs, source-frame trimming before resampling,
path-case diagnostics, missing/invalid cut ranges, and explicit untrimmed mode.

`tests/test_experiment.py` checks optional W&B logging in all three trainers,
checkpoint metadata and online resume selection, metric step continuity,
artifact registration, disabled mode without SDK imports, and run finalization
on errors. A separate smoke check using W&B SDK 0.30.0 and an 80-frame slice of
the downloaded 100STYLE data completed four real offline runs: diffusion,
diffusion resume, classifier and PPO. Records and checkpoint artifacts are
under `runs/wandb-smoke/`. Cloud authentication/upload was not exercised.

The downloaded full 100STYLE archive has now been preprocessed successfully using
its supplied `Frame_Cuts.csv`. `data/100style.pkl` contains 810 clips from 100
styles, 2,028,184 frames at 30 FPS, and 23 articulated joints. With Aeroplane and
Dinosaur held out, the split is 794 training clips (98 styles) and 16 held-out
clips (2 styles). All output arrays were checked for finite values, style names
were checked against `Dataset_List.csv`, and the training dataset produced the
expected `(B,10,348)` past and `(B,20,348)` future tensors.

Full model training and published-score replication remain experimental work
requiring suitable compute. Pretrained kinematic weights from the subsequent
joint 100STYLE + AMASS epoch-100 run are distributed separately via the
`v0.1.0-preliminary` GitHub Release (`scripts/download_checkpoint.py`), not
committed directly in Git; see `../README.md` and `../LIMITATIONS.md`.
