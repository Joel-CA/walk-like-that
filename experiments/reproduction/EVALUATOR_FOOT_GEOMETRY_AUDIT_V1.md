# Evaluator Foot Contact and Sliding Geometry Audit (v1)

Declared 2026-10-29. Part of Evaluator Metric Scale and Geometry Audit (Next Step 3 from `ALL100_RESULTS_REVIEW_V1.md`).

## 1. Executive Summary

This audit investigates the foot contact definition and sliding metric used in evaluation across the 100STYLE dataset and generated rollouts, resolving why earlier evaluations reported no defined foot sliding (`foot_sliding_cm = None` across all styles).

1. **Protocol Specification vs Dataset Skeleton**:
   - The paper (*Walk Like This*, CoRL 2024, Appendix A.3) defines foot sliding as: *"We compute foot sliding by measuring foot movement under estimated contact where a foot is classified as in contact if its heel height is less than 1 cm."*
   - In the raw 100STYLE BVH hierarchy and processed dataset (`data/100style.pkl`), there is **no explicit heel joint**. The skeleton contains 23 joints: lower extremity joints are `RightHip`, `RightKnee`, `RightAnkle`, `RightToe`, `LeftHip`, `LeftKnee`, `LeftAnkle`, `LeftToe`.
2. **Evaluator Joint Selection & Threshold Mismatch**:
   - `walk_like_that/evaluation/evaluate.py` identified feet via substring matching `('ankle', 'foot')`, selecting only `RightAnkle` (17) and `LeftAnkle` (21), while omitting `RightToe` (18) and `LeftToe` (22).
   - In real mocap data across 216,642 joint-frames, the **minimum ankle height is +9.94 cm** (1st percentile 11.34 cm, 50th percentile 14.13 cm). Ankle centres **never fall below 1 cm** (0.00% contact at threshold <= 9.9 cm).
   - Consequently, evaluating ankle centres with a 1-cm threshold yielded exactly 0 contacts across all frames, causing `foot_sliding_stats` to return `None` (undefined) rather than a numerical score.
3. **Toe Joint & Calibrated Ground Boundaries**:
   - Real motion toe heights rest naturally on the ground plane: min -2.34 cm, 1st percentile 0.62 cm, 5th percentile 1.47 cm, 25th percentile 1.96 cm, 50th percentile 2.29 cm.
   - At a 2.0 cm threshold on toe joints, contact fraction in real data is **30.27%** with an empirical horizontal sliding speed of **0.57 cm/frame**. At 2.5 cm, contact fraction is **56.49%** with sliding speed **0.55 cm/frame**. This closely matches the magnitude of paper Table 2 reported values (0.66–0.71 cm/frame).
   - In generated rollouts (`single_000.npz`), toe contact at 2.0 cm is 61.13% with sliding speed 1.98 cm/frame.

---

## 2. Paper Specification & Published Reference Values

- **Reference**: *Walk Like This*, CoRL 2024, Section 4.1, Table 2, and Appendix A.3.
- **Quoted Definition**:
  > *"We compute foot sliding by measuring foot movement under estimated contact where a foot is classified as in contact if its heel height is less than 1 cm."* (Appendix A.3, p. 19)
- **Table 2 Reported Values**:
  | Model / Condition | Foot Sliding (cm/frame) | Style Accuracy (%) | FID |
  | :--- | :---: | :---: | :---: |
  | CAMDM [6] | 0.71 | 86.0 | 0.27 |
  | Ours (Walk Like This) | 0.66 | 88.1 | 0.22 |
  | CAMDM + Bias | 0.90 | 93.5 | 0.14 |
  | Ours + CFG | 0.98 | 91.5 | 0.17 |
  | Ours + Bias | 0.93 | 96.3 | 0.07 |

---

## 3. Dataset Anatomy & Geometry in 100STYLE

Inspection of `data/100style.pkl`:
- **Joint Names (23 total)**: `Hips`, `Chest`, `Chest2`, `Chest3`, `Chest4`, `Neck`, `Head`, `RightCollar`, `RightShoulder`, `RightElbow`, `RightWrist`, `LeftCollar`, `LeftShoulder`, `LeftElbow`, `LeftWrist`, `RightHip`, `RightKnee`, `RightAnkle`, `RightToe`, `LeftHip`, `LeftKnee`, `LeftAnkle`, `LeftToe`.
- **Lower Body Kinematic Chain**:
  - `Hips` (0) -> `RightHip` (15) -> `RightKnee` (16) -> `RightAnkle` (17) -> `RightToe` (18)
  - `Hips` (0) -> `LeftHip` (19) -> `LeftKnee` (20) -> `LeftAnkle` (21) -> `LeftToe` (22)
- **Segment Offsets**:
  - `RightToe` relative to `RightAnkle`: `[+0.1915, 0.0, -0.0970]` m (+19.15 cm forward along foot length, -9.70 cm downward from ankle to toe).
  - The anatomical ankle center sits approximately 9.7 cm vertically above the sole/toe ground contact plane when the foot is planted flat.

---

## 4. Empirical Height and Velocity Distributions

Evaluated across 51 representative clips (216,642 joint-frames) from `data/100style.pkl` and 71,998 joint-frames from single rollout `single_000.npz` (`runs/carc/reproduction_budget_pilot_v1/payload_validation/outputs/single/single_000.npz`).

### 4.1 Height Percentiles (z in metres)

| Point | Dataset | Min | 1% | 5% | 10% | 25% | 50% (Median) | Mean |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ankle** | Real 100STYLE | +0.0994 | +0.1134 | +0.1159 | +0.1171 | +0.1214 | +0.1413 | +0.1585 |
| **Ankle** | Generated (`single_000`) | +0.1059 | +0.1100 | +0.1112 | +0.1125 | +0.1155 | +0.1204 | +0.1283 |
| **Toe** | Real 100STYLE | -0.0234 | +0.0062 | +0.0147 | +0.0172 | +0.0196 | +0.0229 | +0.0414 |
| **Toe** | Generated (`single_000`) | -0.0015 | +0.0034 | +0.0082 | +0.0113 | +0.0159 | +0.0190 | +0.0193 |

### 4.2 Height Threshold Sweep: Contact Fraction & Horizontal Sliding Velocity

| Threshold $z$ | Real Ankle Contact (%) | Real Ankle $v_{xy}$ (cm/f) | Real Toe Contact (%) | Real Toe $v_{xy}$ (cm/f) | Gen Toe Contact (%) | Gen Toe $v_{xy}$ (cm/f) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0 cm** (evaluator default) | **0.00%** | NaN | **2.04%** | 1.46 | 7.54% | 2.25 |
| **2.0 cm** | 0.00% | NaN | **30.27%** | **0.57** | 61.13% | 1.98 |
| **2.5 cm** | 0.00% | NaN | **56.49%** | **0.55** | 88.07% | 1.96 |
| **3.0 cm** | 0.00% | NaN | 63.13% | 0.76 | 94.00% | 2.05 |
| **4.0 cm** | 0.00% | NaN | 71.90% | 1.25 | 97.87% | 2.15 |
| **5.0 cm** | 0.00% | NaN | 79.37% | 1.68 | 99.38% | 2.20 |
| **12.0 cm** | 20.27% | 0.15 | 95.65% | 2.47 | 100.00% | 2.22 |
| **13.0 cm** | 39.68% | 0.25 | 96.22% | 2.49 | 100.00% | 2.22 |

---

## 5. Mechanistic Findings & Scientific Assessment

1. **Why `foot_sliding_cm` Was Undefined**:
   - The evaluator queried ankle joint centers at $z < 1\text{ cm}$. Because ankle centers in this mocap dataset never drop below ~10 cm, no contacts were ever registered ($N_\text{contact} = 0$).
   - The evaluator strictly serialized this absence as `None` (JSON `null`) per the reproduction protocol, avoiding false zero-sliding reporting.
2. **Missing Author Geometry**:
   - The authors did not release a modified BVH skeleton containing an explicit heel marker. In 100STYLE BVH files, only the ankle and toe exist.
   - When the paper mentions *"if its heel height is less than 1 cm"*, the authors either:
     a) Subtracted a static heel-to-sole offset (~9.7–10 cm) from the ankle height,
     b) Used a synthesized heel marker projected backwards/downwards from the ankle, or
     c) Used the toe marker (which naturally sits at $z \approx 0\text{–}2\text{ cm}$) and casually referred to it as heel/foot contact.
3. **Contact Velocity & Physics Proxy Comparison**:
   - On real motions, using `RightToe`/`LeftToe` with a 2.0–2.5 cm ground clearance yields realistic stance contact fractions (30%–56%) and low stance drift speeds (0.55–0.57 cm/frame).
   - On generated rollouts (`single_000.npz`), the toe is consistently close to the floor (median 1.90 cm, 88% < 2.5 cm) but experiences elevated horizontal drift during stance (~1.96 cm/frame), reflecting known diffusion sliding artifacts discussed in paper Section 5.1 and Section 6.
4. **Preservation of Protocol Baseline**:
   - In accordance with reproduction operating policy, the original evaluator baseline scores remain frozen and unmodified.
   - Any proposed updated metric (e.g. `toe_sliding_2cm` or `synthesized_heel_sliding_1cm`) must be established as an explicit, separately versioned protocol (`evaluation_v2`) and submitted for scientific review before adoption.
