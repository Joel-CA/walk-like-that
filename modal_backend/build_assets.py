"""Build the minimal asset bundle for Modal Volume (modal_backend/.staged_assets)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import pickle
import shutil

import numpy as np
import torch

from walk_like_that.data.external_reference import load_reference, retarget
from walk_like_that.demo import motion_features
from walk_like_that.evaluation.source_roundtrip import canonical_name
from walk_like_that.train_diffusion import load_checkpoint

GVHMR_ASSET_FILES = [
    "body_models/smplx/SMPLX_NEUTRAL.npz",
    "body_models/smpl/SMPL_NEUTRAL.pkl",
    "gvhmr/gvhmr_siga24_release.ckpt",
    "hmr2/epoch=10-step=25000.ckpt",
    "vitpose/vitpose-h-multi-coco.pth",
    "yolo/yolov8x.pt",
]


def export_neutral_seed(data_pkl: Path, checkpoint_path: Path, dst_pt: Path) -> Path:
    """Extract the 10-frame Neutral/Neutral_SR.bvh initial history tensor."""
    _, model_diff, saved = load_checkpoint(checkpoint_path, "cpu")
    with data_pkl.open("rb") as f:
        dataset = pickle.load(f)
    neutral = next(
        m for m in dataset["motions"] if canonical_name(m["filename"]) == "Neutral/Neutral_SR.bvh"
    )
    past = saved["config"]["past_frames"]
    seed = motion_features(neutral, saved["parents"], length=past, anchor=past - 1).to(torch.float32)
    dst_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"seed": seed, "source": "Neutral/Neutral_SR.bvh", "fps": saved["config"]["fps"]}, dst_pt)
    return dst_pt


def export_chicken_reference(smpl_world_npz: Path, checkpoint_path: Path, dst_npz: Path) -> Path:
    """Convert smpl_world_v1 (0..4s) to a validated wlt_reference_v1 NPZ for chicken_default."""
    _, _, saved = load_checkpoint(checkpoint_path, "cpu")
    with np.load(smpl_world_npz, allow_pickle=False) as d:
        frames = round(4.0 * float(d["fps"]))
        features, _ = retarget(
            d["global_rotations"][:frames],
            d["rest_joints"],
            d["root_positions"][:frames],
            float(d["fps"]),
            saved["joint_names"],
            saved["parents"],
            saved["offsets"],
            saved["config"]["fps"],
        )
    dst_npz.parent.mkdir(parents=True, exist_ok=True)
    with dst_npz.open("wb") as f:
        np.savez_compressed(
            f,
            format="wlt_reference_v1",
            features=features.numpy(),
            fps=saved["config"]["fps"],
            joint_names=saved["joint_names"],
            parents=saved["parents"],
            offsets=saved["offsets"],
        )
    load_reference(dst_npz, saved)
    return dst_npz


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_bundle(repo_root: Path, stage_dir: Path, include_gvhmr: bool = True) -> None:
    """Populate modal_backend/.staged_assets with all files required inside the Modal Volume."""
    ckpt = repo_root / "checkpoints/epoch_0100.pt"
    data_pkl = repo_root / "data/100style.pkl"
    chicken_smpl = repo_root / "runs/chicken_walk_20261030_v1/smpl_world.npz"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "ref_cache").mkdir(parents=True, exist_ok=True)
    _link_or_copy(ckpt, stage_dir / "checkpoints/epoch_0100.pt")
    if data_pkl.is_file():
        export_neutral_seed(data_pkl, ckpt, stage_dir / "neutral_seed.pt")
    if chicken_smpl.is_file():
        export_chicken_reference(chicken_smpl, ckpt, stage_dir / "chicken_reference.npz")

    if include_gvhmr:
        gvhmr_ckpts = repo_root / "external/GVHMR/inputs/checkpoints"
        for rel in GVHMR_ASSET_FILES:
            src = gvhmr_ckpts / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing GVHMR/SMPL-X asset: {src}")
            _link_or_copy(src.resolve(), stage_dir / "gvhmr_checkpoints" / rel)
    print(f"Staged Modal Volume assets at {stage_dir}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage-dir", default=str(repo_root / "modal_backend/.staged_assets"))
    p.add_argument("--skip-gvhmr", action="store_true")
    args = p.parse_args()
    stage_bundle(repo_root, Path(args.stage_dir), include_gvhmr=not args.skip_gvhmr)


if __name__ == "__main__":
    main()
