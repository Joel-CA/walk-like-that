# Candidate objective sanity result — 2026-10-23

The fresh full-size `camdm_adapted_v1` model passed its predeclared bounded learning check. This is a diagnostic on known training targets, not evidence of style generalization or paper-score reproduction.

- 30 training-only windows across 15 styles, disjoint target/reference windows; fixed evaluation noise seeds 101/202 at diffusion timesteps 0/7.
- Full candidate architecture, Adam 1e-4, dropout/masking enabled; diagnostic batch size 8, 500 optimizer updates, CPU, 170.55 seconds.
- Fixed-target evaluation MSE: **0.691735 → 0.043295**, a 93.74% reduction. Gate: final MSE at most 80% of initial.
- Reference velocity contacts selected **49.82%** of ankle/frame pairs. Component losses and gradients were finite and nonzero.
- Initial gradient norms: reconstruction 1.672, rotation velocity 0.399, FK velocity 1.820, geometry 7.627, consistency 19.448, foot 1.980. Geometry/consistency dominate initially; the unit coefficients remain explicit assumptions, not tuned after this measurement.

Artifacts are under `runs/reproduction/20261023/candidate_v1_sanity/`: protocol, exact contact audit, training/evaluation histories, gradient measurements, result and diagnostic checkpoint. Checkpoint metadata prevents its use as a resumed reproduction training run.

Objective SHA-256: `087bbdbc20fa59df731b45d2d1cbb3399f8c5ddedf1f53bcd556e60b55bafdb5`.
Protocol SHA-256: `976f72e663114fac81d171cf8606f7c1e2c4bfa06e1a0b661f370afb4754dbb8`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m walk_like_that.evaluation.reproduction_sanity \
  --data data/100style.pkl --windows runs/carc/inference_review/loss_audit/audit.json \
  --config experiments/reproduction/candidate_v1.yaml \
  --output /new/path/candidate_v1_sanity --updates 500 --device cpu
```

Next: measure the clip-disjoint classifier's validation/test performance and freeze the separate diffusion data/evaluation protocols before full-schedule training. Actual heel geometry, final unseen-style identities, transition evaluation and physics reproduction remain unresolved.
