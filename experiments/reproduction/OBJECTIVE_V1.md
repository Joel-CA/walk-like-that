# Candidate objective: camdm_adapted_v1

Defined 2026-10-23, before measuring its learning performance. This is a **documented adaptation**, not a claim to possess the authors' objective. It is the first candidate for the reproduction sanity run. Historical checkpoints keep `legacy_v1`; the default config remains legacy so old experiments are not silently reinterpreted.

## Equations and sources

The paper (§4.1) names reconstruction, velocity, joint consistency and foot sliding, referring to CAMDM. Its Eq. 6 adds explicit link positions/orientations absent from CAMDM's rotation/root representation. Our [source audit](LOSS_AUDIT.md) explains why a literal port is insufficient.

For each batch's future window, `Delta` means adjacent-frame difference, without multiplication by FPS. All MSEs independently average **every batch, future-frame, joint and coordinate entry** in that term. There is no past/future boundary derivative. Positions are metres. Rotation features use the implementation's row-based 6D encoding; consistency reconstructs 3x3 matrices.

| Reported component | Definition | Source / interpretation |
| --- | --- | --- |
| `reconstruction` | MSE of all predicted versus target Eq. 6 features | Paper's clean-state reconstruction; equal feature averaging is an assumption |
| `rotation_velocity` | MSE of Delta root/local-joint 6D rotations | Adapts CAMDM rotation-feature velocity to this representation |
| `fk_velocity` | MSE of Delta predicted FK link positions versus Delta target FK positions | CAMDM FK-position velocity, per frame |
| `velocity` | rotation_velocity + fk_velocity | Components logged separately; sum receives velocity_weight |
| `geometry` | MSE of predicted FK link positions versus target explicit link positions | CAMDM FK-position supervision, adapted to Eq. 6 |
| `consistency` | MSE(predicted FK positions, predicted explicit positions) + MSE(predicted FK matrices, predicted explicit matrices) | Explicit assumption interpreting joint consistency for redundant Eq. 6 fields; not a verified author formula |
| `foot` | mean(contact * Delta predicted FK contact-point xyz squared) | CAMDM-style xyz displacement and denominator including noncontacts |

The total is `reconstruction + velocity_weight*velocity + geometry_weight*geometry + consistency_weight*consistency + foot_weight*foot`. Candidate coefficients are **all 1**, following CAMDM's unit sums for its terms and explicitly assuming unit weight for the added redundant-field consistency. They are not fitted to held-out-style performance. The sanity run measures gradients to catch numerical failures and reports imbalance, rather than silently tuning these coefficients.

## Contact geometry and limitations

The candidate names `RightAnkle` and `LeftAnkle` explicitly in raw 100STYLE. It uses their FK centres; no heel offsets are invented. A target foot/frame transition is selected when its full xyz FK displacement is at most **0.01 m/frame**, from the pinned CAMDM contact criterion. The mask is reference-derived. Predicted foot error uses all xyz components and averages over both contact and noncontact entries, not only detected contacts. A no-contact training window contributes zero; epoch-wide inactivity is reported.

This detects low-speed joint centres, including potentially stationary airborne feet. It is **training supervision**, not the paper's heel-height evaluation. Evaluation retains an explicit joint-centre proxy until validated heel/retargeting geometry is available. Contact audit and videos must accompany results. The intended candidate FPS is 30; changing FPS changes this per-frame criterion's speed threshold and requires a separately documented protocol.

## Versioning and compatibility

- `loss_version`, exact foot names and coefficients are serialized in configuration.
- Checkpoints/W&B include an objective specification and its canonical JSON SHA-256. Revised checkpoints without matching objective metadata are rejected.
- Revised training records the dataset file checksum and refuses resume/fork on a different dataset checksum. A legacy-to-revised objective fork is rejected; the candidate starts from fresh initialization.
- Existing legacy checkpoints without objective metadata still load. New legacy checkpoints also receive provenance.
- Small diagnostics may use reduced model sizes; these are not full paper training. The full-size candidate configuration is [candidate_v1.yaml](candidate_v1.yaml).

## Remaining assumptions outside the objective

| Choice | Candidate / status |
| --- | --- |
| Architecture, window lengths, diffusion steps, masking, dropout, optimizer/LR | Published humanoid defaults; full candidate YAML records them |
| Motion normalization | Scale=1, SI positions, 6D rotations; paper does not fully specify feature scaling |
| Batch size | 32, implementation choice pending author clarification |
| Sampling | Existing stride-5 windows shuffled per epoch; longer clips contribute more windows; record exact counts |
| Trajectory encoding | xy + sin/cos yaw, interpretation of yaw-only condition |
| Attention bias | (+2,-1) baseline; both history and difference tokens biased, an explicit interpretation |
| Skeleton | Raw 100STYLE 23 articulated joints; author embodiment/retargeting not verified |
| Classifier | Existing two-convolution 128-feature model is a reproduction choice; new validation manifest measures its limitations |
| Final train/test styles | Not frozen; candidate sanity uses training-only clips from the historical split |

Before a full baseline launch: pass analytical/provenance tests, inspect training-only contact coverage, complete a bounded fresh-model learning check, and freeze evaluator/data protocol. Publish any unresolved assumptions alongside comparisons.
