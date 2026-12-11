"""Review the fixed epoch-29 endpoint; retain earlier epochs as diagnostics.

Run from the repository root:
  python experiments/loss_ablation/analyze.py \
    --review runs/carc/loss_ablation/review
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from walk_like_that.evaluation.benchmark import macro_mean
from walk_like_that.evaluation.select_checkpoint import paired_interval


ARMS = ("control", "velocity_003", "contact_001")
EPOCHS = (27, 28, 29)
PRIMARY = "validation/heldout/weighted_mse"
PREFIX = "rollout_eval/heldout/common/"
MEASURES = (
    "pose_mean_error_m", "ankle_sliding_proxy_mps", "ankle_contact_fraction",
    "position_drift_m", "yaw_error_rad", "bone_length_error_m",
    "wrist_separation_m", "reference_wrist_separation_m",
    "wrist_separation_error_m", "pose_mean_error_at_1s_m",
    "pose_mean_error_at_3s_m", "pose_mean_error_at_10s_m",
)


def grouped(report, field):
    rows = [r for r in report["rollouts"] if r["history"] == "common"]
    return {
        str(value): {k: macro_mean([r for r in rows if r[field] == value], k)
                     for k in MEASURES}
        for value in sorted({r[field] for r in rows})
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    root = args.review
    reports, hashes, denoising_seeds = {}, {}, {}
    for arm in ARMS:
        reports[arm] = {}
        for epoch in EPOCHS:
            directory = root / "results" / arm / "evaluation" / f"epoch_{epoch:04d}"
            path = directory / "report.json"
            report = json.loads(path.read_text())
            assert report["denoising_predictions"] == 24576
            assert report["rollout_count"] == len(report["rollouts"]) == 96
            assert len(report["clip_scores"]) == 48
            assert all(np.isfinite(v) for v in report["metrics"].values())
            assert (report["style_weight"], report["past_weight"]) == (2., -1.)
            raw = json.loads((directory / "denoising.json").read_text())
            assert len(raw) == report["denoising_predictions"]
            assert all(np.isfinite(r["mse"]) for r in raw)
            if epoch == 29:
                denoising_seeds[arm] = {
                    str(seed): sum(weight * macro_mean(
                        [r for r in raw if r["split"] == "heldout" and r["seed"] == seed
                         and r["history"] == history and r["condition"] == "matched"], "mse")
                        for history, weight in report["manifest"]["primary_history_weights"].items())
                    for seed in report["manifest"]["seeds"]
                }
            for row in report["rollouts"]:
                assert all(np.isfinite(row[k]) for k in row["kinematic_metrics"])
            reports[arm][epoch] = report
            hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    baseline = reports["control"][29]
    for values in reports.values():
        for report in values.values():
            assert report["manifest"] == baseline["manifest"]
            expected = {(r["filename"], r["reference_index"], r["seed"], r["command"], r["history"])
                        for r in baseline["rollouts"]}
            actual = {(r["filename"], r["reference_index"], r["seed"], r["command"], r["history"])
                      for r in report["rollouts"]}
            assert expected == actual and len(actual) == 96
    summary = dict(endpoint_epoch=29, report_sha256=hashes, comparisons={},
                   epoch_metrics={}, per_style={}, heldout_per_seed={},
                   heldout_denoising_per_seed=denoising_seeds,
                   heldout_by_command={}, heldout_by_reference={})
    control = baseline["metrics"]
    for arm in ARMS:
        report = reports[arm][29]
        metrics = report["metrics"]
        delta = {k: 100 * (metrics[k] / control[k] - 1) for k in metrics if control[k] != 0}
        summary["per_style"][arm] = grouped(report, "style")
        heldout = {**report, "rollouts": [r for r in report["rollouts"] if r["split"] == "heldout"]}
        summary["heldout_per_seed"][arm] = grouped(heldout, "seed")
        summary["heldout_by_command"][arm] = grouped(heldout, "command")
        summary["heldout_by_reference"][arm] = grouped(heldout, "reference_index")
        summary["epoch_metrics"][arm] = {str(e): r["metrics"] for e, r in reports[arm].items()}
        clip_styles = sorted({r["style"] for r in report["clip_scores"] if r["split"] == "heldout"})
        style_mse = {
            s: float(np.mean([r["mse"] for r in report["clip_scores"] if r["style"] == s]))
            for s in clip_styles
        }
        gates = {
            "denoising_within_5pct": delta[PRIMARY] <= 5,
            **{k + "_within_10pct": delta[PREFIX + k] <= 10 for k in
               ("position_drift_m", "yaw_error_rad", "bone_length_error_m")},
        }
        if arm == "velocity_003":
            gates.update(
                pose_improves_10pct=delta[PREFIX + "pose_mean_error_m"] <= -10,
                neither_style_pose_worsens_5pct=all(
                    summary["per_style"][arm][s]["pose_mean_error_m"] <=
                    1.05 * summary["per_style"]["control"][s]["pose_mean_error_m"]
                    for s in clip_styles),
                sliding_within_10pct=delta[PREFIX + "ankle_sliding_proxy_mps"] <= 10,
            )
        elif arm == "contact_001":
            gates.update(
                sliding_improves_15pct=delta[PREFIX + "ankle_sliding_proxy_mps"] <= -15,
                contact_drop_within_5pp=metrics[PREFIX + "ankle_contact_fraction"] >=
                control[PREFIX + "ankle_contact_fraction"] - .05,
                pose_within_5pct=delta[PREFIX + "pose_mean_error_m"] <= 5,
            )
        summary["comparisons"][arm] = dict(
            metrics=metrics, change_percent=delta,
            paired_denoising_delta_ci95=paired_interval(baseline, report),
            heldout_style_mse=style_mse, gates=gates,
            eligible=arm != "control" and all(gates.values()),
        )
    summary["decision"] = "Neither alternative passes all predeclared endpoint gates; retain baseline."
    summary["limitations"] = (
        "Single training fork/seed and two repeatedly used development styles. "
        "Clip bootstrap measures evaluation-clip uncertainty, not training-seed variability. "
        "Pose and ankle sliding are proxies; earlier-epoch selection is exploratory."
    )
    (root / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    # Raw, common metrics are comparable across objectives; total loss is not.
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    plot_keys = (PRIMARY, PREFIX+"pose_mean_error_m", PREFIX+"ankle_sliding_proxy_mps",
                 PREFIX+"position_drift_m", PREFIX+"bone_length_error_m",
                 PREFIX+"wrist_separation_error_m")
    titles = ("Held-out denoising MSE", "Pose mean error (m)", "Ankle sliding proxy (m/s)",
              "Position error (m)", "Bone length error (m)", "Wrist span error (m)")
    for ax, key, title in zip(axes.flat, plot_keys, titles):
        for arm in ARMS:
            ax.plot(EPOCHS, [reports[arm][e]["metrics"][key] for e in EPOCHS],
                    marker="o", label=arm)
        ax.set(title=title, xlabel="Completed epoch", xticks=EPOCHS)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Paired loss ablation | held-out common-history rollouts | lower is better")
    fig.tight_layout()
    fig.savefig(root / "epoch_curves.png", dpi=160)
    plt.close(fig)
    # Inspect several real frames per ten-second video; these are not new renders.
    for arm in ARMS:
        path = root / "results" / arm / "evaluation" / "epoch_0029" / "rollouts.gif"
        with Image.open(path) as gif:
            duration = sum(gif.seek(i) or gif.info.get("duration", 0) for i in range(gif.n_frames))
            assert gif.n_frames == 150
            sheet = Image.new("RGB", (gif.width, 3*(gif.height+28)), "white")
            draw = ImageDraw.Draw(sheet)
            for row, seconds in enumerate((1, 5, 9)):
                gif.seek(round(seconds*15))
                draw.text((10, row*(gif.height+28)+7), f"{arm}, epoch 29, approximately {seconds}s", fill="black")
                sheet.paste(gif.convert("RGB"), (0, row*(gif.height+28)+28))
            sheet.save(root / f"{arm}_frames.png")
            print(arm, "video frames", gif.n_frames, "encoded duration seconds", duration/1000)
        result = summary["comparisons"][arm]
        print(arm, "MSE", result["metrics"][PRIMARY],
              "delta CI95", result["paired_denoising_delta_ci95"],
              "failed gates", [k for k, ok in result["gates"].items() if not ok])


if __name__ == "__main__":
    main()
