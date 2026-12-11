# Shared-history masking comparison

Authorized follow-up to the negative history-mask pilot. No training, default change, or checkpoint promotion.

Fixed before reading results: parent plus four diagnostic continuations; Aeroplane/Dinosaur centered FW, SW, TR1 windows; seeds2026–2028; weights0,.5,.55,.6,.65,.7,1. Replay call6 from the preserved parent60% rollout (3.4s), with its trajectory and complete CPU RNG. Supply the same initial Neutral, parent55%, and parent85% histories to every checkpoint. Each checkpoint independently encodes the identical raw reference windows: this tests the complete encoder/decoder system, not decoder-only response at a numerically identical latent.

Check exact parent replay at its original history/latent for each reference/seed, preserve caller RNG, assert identical random draw consumption, finite results and unit latents. Independently regenerate4-second autoregressive rollouts from the same initial Neutral history, commands and seeds. Default attention: style+2, pose−1, differences−1. Store full predicted features and checkpoint/input/source hashes.

Report own-endpoint mean-pose projections, maximum sampled slope, endpoint spans, whole-joint trajectory response to50→70% latent change, and posture measurements. Fixed replay compares20 predicted frames at one late call; autoregressive curves summarize the final60frames. Their absolute magnitudes are not directly comparable because horizons and phases differ. Shared donor histories may be atypical for a continuation checkpoint; this is a controlled intervention, not deployment or a reconstruction test. The sparse grid cannot locate or resolve every switching threshold. Seed averages must not hide sign reversals.

Primary question: does30% vs matched15% consistently increase fixed-input style response, and does the apparent benefit persist in autoregression? The existing pilot's no-go remains in effect regardless of this exploratory diagnosis. No new pass threshold or post-hoc baseline selection.

Runner: `scripts/diagnostics/mask_shared_history_probe.py`. Output: `runs/history_mask_pilot_v1_20261110/shared_history/`.
