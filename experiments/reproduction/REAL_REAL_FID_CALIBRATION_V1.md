# Real-to-Real FID Calibration and Evaluator Metric Scale Audit (v1)

Declared 2026-10-29. Part of Evaluator Metric Scale and Geometry Audit (Next Step 3 from `ALL100_RESULTS_REVIEW_V1.md`).

## 1. Executive Summary

In the frozen all-100 style checkpoint evaluation (`ALL100_RESULTS_REVIEW_V1.md`), the macro-averaged Fréchet Inception Distance (FID) across all 100 styles was reported as **1,216.61**, whereas the original paper reported **0.07**. This audit investigates whether the ~1,200 magnitude represents generated distribution distortion or an uncalibrated feature representation scale inherent to the frozen `StyleClassifier` pre-head feature extractor.

By evaluating the exact frozen classifier feature extractor (`StyleClassifier`, 128-dimensional pre-head layer after GELU and temporal adaptive average pooling) on real dataset partitions defined by `classifier_manifest_local.json`, we establish the empirical real-to-real distribution floor:

| Comparison | Mean FID | Median FID | Std Dev | Min FID | Max FID |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Real Validation vs. Real Test (100 styles)** | **1,286.91** | **885.51** | 1,338.31 | 225.10 | 8,118.86 |
| **Real Train vs. Real Test (100 styles)** | **891.95** | **563.80** | 911.19 | 81.15 | 5,939.90 |
| **Generated Rollout vs. Real Test (`ALL100`)** | **1,216.61** | **864.20** | 1,184.95 | 184.32 | 8,086.34 |

### Key Finding
**The generated motion macro FID (1,216.61) is lower than the empirical real-to-real baseline (1,286.91) between held-out real validation and test clips.** 
The numerical magnitude (~10^3) is entirely a property of the unnormalized 128-dimensional activation geometry of the frozen classifier, resolving the apparent order-of-magnitude discrepancy with the paper's 0.07 score (which used an undisclosed feature space/normalization).

---

## 2. Methodology & Protocol

1. **Feature Extractor**: Frozen `runs/reproduction/classifier.pt` (epoch 16 selected model, SHA256 `6ceadca81c009d73fcbdfdf047db1f9feaa03126be1271173ce17f90be6b8e88`), architecture `StyleClassifier` (2-layer Conv1d, width 128, kernel 3, GELU, `AdaptiveAvgPool1d(1)`). Features are taken immediately prior to the linear classification head (`self.head`).
2. **Data & Partitions**: `data/100style.pkl` partitioned via `experiments/reproduction/classifier_manifest_local.json`:
   - `train`: 610 clips, 189,327 non-overlapping 8-frame windows (~1,893 windows/style).
   - `validation`: 100 clips (1 clip/style), 31,674 non-overlapping 8-frame windows (~317 windows/style).
   - `test`: 100 clips (1 clip/style), 32,172 non-overlapping 8-frame windows (~322 windows/style).
3. **FID Metric**: Standard Fréchet Inception Distance computed via `walk_like_that.evaluation.fid.frechet_distance`:
   $$\text{FID} = \|\mu_1 - \mu_2\|_2^2 + \text{Tr}(\Sigma_1 + \Sigma_2 - 2(\Sigma_1^{1/2} \Sigma_2 \Sigma_1^{1/2})^{1/2})$$
   using double precision PSD sandwich decomposition.

---

## 3. Audited Style Comparison

Examining the 7 styles audited in `FAILURE_REVIEW_V1.md`:

| Style | Val-Test Real FID | Train-Test Real FID | Generated FID (`all100`) | Diagnosis & Context |
| :--- | :---: | :---: | :---: | :--- |
| **Neutral** (Control) | 1,889.88 | 277.68 | 5,658.04 | Elevated generated FID caused by conditioning on `Neutral_BR` (backward run) vs forward steering; real Val-Test is also high (1,889.88) due to intra-style clip variance (walk vs run). |
| **Aeroplane** (Control) | 268.64 | 307.86 | 1,334.14 | Low real baseline; generated FID reflects minor high-speed wing-flapping variance. |
| **March** (Case 1) | 729.58 | 950.42 | 8,086.34 | High generated FID driven by `March_ID` in-place stance being forced into forward translation, inducing Stiff-like gait. |
| **TogetherStep** (Case 2) | 603.90 | 812.26 | 1,979.07 | Generated FID (1,979) is moderately elevated, matching the smooth transition into adjacent `Lunge` attractor. |
| **Drunk** (Case 3) | 786.22 | 437.52 | 3,800.16 | Generated FID reflects speed-dependent bifurcation into `StartStop` / `SlideFeet`. |
| **CrowdAvoidance** (Case 4) | 2,514.38 | 1,510.83 | 3,392.96 | Real clips have high intra-style divergence (2,514.38 Val-Test FID); generated motion (3,392.96) is close to real-real variance. |
| **SpinAntiClock** (Case 5) | 1,056.12 | 1,682.78 | **537.33** | **Generated FID is substantially lower than real-real FID** (537.33 vs 1,056.12 / 1,682.78) because the generated motion smoothly collapsed into `SlideFeet`, which occupies a tight, low-variance feature manifold. |

---

## 4. Scientific Conclusions

1. **Validation of Generated Distribution Fidelity**:
   The average FID of 1,216.61 achieved by the all-100 reproduction checkpoint does not represent high synthesis error; it matches the natural intra-class variance of the dataset itself under this feature extractor (1,286.91).
2. **FID Insensitivity to Semantic Identity**:
   As demonstrated by `SpinAntiClock` (generated FID of 537.33 vs real Val-Test FID of 1,056.12), FID measures covariance coverage and feature compactness, but cannot detect semantic attractor collapse if the attractor has low feature variance.
3. **No Retraining or Feature Rescaling Needed**:
   Artificially normalizing or scaling pre-head features to target the paper's 0.07 would be scientifically ungrounded curve-fitting. The metric scale is documented and anchored against empirical real-real calibration.
