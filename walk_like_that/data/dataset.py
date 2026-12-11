"""Independent reference/content sampling, AMASS integration, and masked variable-length collation."""
from __future__ import annotations

from pathlib import Path
import pickle
import json
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence

from .motion_repr import MotionLayout, encode_motion, heading
from ..utils.rotation import quat_to_rotmat
from .preprocess_amass import CANONICAL_NAMES, CANONICAL_OFFSETS, CANONICAL_PARENTS


class MotionDataset(Dataset):
    """100STYLE motion dataset with independent content and reference window sampling."""
    def __init__(self, path, config, split='train', manifest=None, style_drop_prob: float = 0.0):
        with open(path, 'rb') as handle:
            self.data = pickle.load(handle)
        if self.data.get('version') != 2:
            raise ValueError('Reprocess data with the version 2 pipeline')
        if self.data['fps'] != config.fps:
            raise ValueError('Dataset FPS does not match model FPS')
        if manifest is not None:
            from .reproduction_protocol import apply_manifest
            self.data = apply_manifest(self.data, config, manifest, path)
        self.config = config
        self.style_drop_prob = float(style_drop_prob)
        self.parents = self.data['parent_indices']
        self.layout = MotionLayout(len(self.parents))
        self.motions = []
        self.indices = []
        for motion in self.data[f'{split}_motions']:
            n = len(motion['global_root_positions'])
            if n < max(config.past_frames + config.future_frames, config.style_min):
                continue
            i = len(self.motions)
            self.motions.append(motion)
            self.indices.extend((i, start) for start in range(0, n-config.past_frames-config.future_frames+1, 5))
        if not self.indices:
            raise ValueError(f'No usable {split} windows')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        mi, start = self.indices[index]
        m, c = self.motions[mi], self.config
        n = len(m['global_root_positions'])
        size = np.random.randint(c.style_min, min(n, c.style_max)+1)
        choices = np.arange(n-size+1)
        # Independently draw another window. Non-overlap is preferred where possible.
        disjoint = choices[(choices+size <= start) | (choices >= start+c.past_frames+c.future_frames)]
        if len(disjoint):
            choices = disjoint
        elif len(choices) > 1:
            choices = choices[choices != start]
        ref = int(np.random.choice(choices))
        quaternions = m['local_joint_rotations']
        root = torch.from_numpy(m['global_root_positions'])
        offsets = torch.from_numpy(m['offsets'])
        end = start+c.past_frames+c.future_frames
        content = encode_motion(quat_to_rotmat(torch.from_numpy(quaternions[start:end])), root[start:end], offsets, self.parents, c.past_frames-1)
        style = encode_motion(quat_to_rotmat(torch.from_numpy(quaternions[ref:ref+size])), root[ref:ref+size], offsets, self.parents, 0)
        past, future = content[:c.past_frames], content[c.past_frames:]
        yaw = heading(self.layout.split(future)[1])
        trajectory = torch.cat((future[:, :2], yaw.sin()[:, None], yaw.cos()[:, None]), -1)
        style_conditioned = bool(torch.rand(1).item() >= self.style_drop_prob) if self.style_drop_prob > 0 else True
        return dict(
            past=past,
            future=future,
            style=style,
            trajectory=trajectory,
            offsets=offsets,
            label=torch.tensor(m['style'], dtype=torch.long),
            dataset_id=torch.tensor(0, dtype=torch.long),
            is_styled=torch.tensor(True, dtype=torch.bool),
            has_style_label=torch.tensor(True, dtype=torch.bool),
            style_conditioned=torch.tensor(style_conditioned, dtype=torch.bool),
        )


class AMASSDataset(Dataset):
    """Dataset for preprocessed AMASS trials in canonical 23-joint representation.

    Can be initialized from:
      1. A directory path containing preprocessed `.npz` files (matching `preprocess_amass.py`).
      2. A single `.npz` file path.
      3. A list of file paths.
      4. An in-memory list of trial dictionaries.
    """
    def __init__(
        self,
        path: Optional[Union[str, Path]] = None,
        config: Any = None,
        file_list: Optional[List[Union[str, Path]]] = None,
        motions: Optional[List[Dict[str, Any]]] = None,
        stride: int = 5,
        cache_in_memory: bool = False,
        style_drop_prob: float = 0.0,
        offsets: Optional[np.ndarray] = None,
        parents: Optional[List[int]] = None,
        partition=None,
        split="train",
    ):
        if config is None:
            raise ValueError('config is required for AMASSDataset')
        self.config = config
        if stride < 1: raise ValueError("stride must be positive")
        self.manifest_sha256 = None
        self.stride = stride
        self.cache_in_memory = cache_in_memory
        self.style_drop_prob = float(style_drop_prob)
        self.parents = list(parents if parents is not None else CANONICAL_PARENTS)
        self.offsets = np.array(offsets if offsets is not None else CANONICAL_OFFSETS, dtype=np.float32)
        self.layout = MotionLayout(len(self.parents))

        self.in_memory_motions: Optional[List[Dict[str, Any]]] = None
        self.trials: List[Dict[str, Any]] = []
        self.indices: List[Tuple[int, int]] = []

        min_window = max(config.past_frames + config.future_frames, config.style_min)

        if motions is not None:
            self.in_memory_motions = []
            for m in motions:
                n = len(m['global_root_positions'])
                if n < min_window:
                    continue
                ti = len(self.in_memory_motions)
                m_copy = dict(m)
                if 'offsets' not in m_copy:
                    m_copy['offsets'] = self.offsets
                if 'local_joint_rotations' not in m_copy and 'local_quaternions' in m_copy:
                    m_copy['local_joint_rotations'] = m_copy['local_quaternions']
                self.in_memory_motions.append(m_copy)
                self.indices.extend((ti, start) for start in range(0, n - config.past_frames - config.future_frames + 1, stride))
        else:
            from .preprocess_amass import FORMAT, ADAPTER, file_hash
            if file_list is not None or path is None:
                raise ValueError('File-backed AMASS requires a completed v2 manifest')
            manifest_path = Path(path)
            if manifest_path.is_dir(): manifest_path /= 'manifest.json'
            if not manifest_path.is_file() or manifest_path.suffix != '.json':
                raise ValueError('AMASS requires manifest.json from the v2 converter; rebuild old caches')
            manifest = json.loads(manifest_path.read_text())
            if manifest.get('format') != FORMAT or manifest.get('status') != 'complete':
                raise ValueError('AMASS cache must have a complete v2 manifest')
            if manifest.get('fps') != config.fps:
                raise ValueError('AMASS manifest FPS differs from training')
            self.manifest_sha256 = file_hash(manifest_path)
            entries=manifest['entries']
            if partition is not None:
                from .amass_protocol import validate_protocol
                validate_protocol(partition,manifest,self.manifest_sha256)
                selected=set(partition['splits'][split])
                entries=[e for e in entries if e['path'] in selected]
            elif manifest.get('errors'):
                raise ValueError('AMASS errors require a reviewed exclusion and partition protocol')
            files = []
            seen = set()
            for entry in entries:
                fp = (manifest_path.parent / entry['path']).resolve()
                if not fp.is_relative_to(manifest_path.parent.resolve()):
                    raise ValueError('AMASS manifest path escapes cache')
                if fp in seen: raise ValueError('Duplicate AMASS cache entry')
                seen.add(fp)
                if file_hash(fp) != entry['sha256']: raise ValueError(f'AMASS checksum mismatch: {fp}')
                with np.load(fp, allow_pickle=False) as d:
                    if str(d['format']) != FORMAT or str(d['adapter']) != ADAPTER:
                        raise ValueError('Unsupported AMASS cache version/adapter')
                    if float(d['fps']) != config.fps: raise ValueError('AMASS cache FPS differs')
                    if list(d['joint_names']) != CANONICAL_NAMES or list(d['parents']) != self.parents:
                        raise ValueError('AMASS skeleton differs')
                    if not np.allclose(d['offsets'], self.offsets, atol=1e-6, rtol=0):
                        raise ValueError('AMASS offsets differ')
                    q, root = d['local_quaternions'], d['global_root_positions']
                    if q.shape != (entry['frames'], len(self.parents), 4) or root.shape != (len(q),3):
                        raise ValueError('AMASS cache shape differs')
                    if not np.isfinite(q).all() or not np.isfinite(root).all() or not np.allclose(np.linalg.norm(q,axis=-1),1,atol=1e-4):
                        raise ValueError('Invalid AMASS geometry/quaternions')
                files.append(fp)

            if cache_in_memory:
                self.in_memory_motions = []
                for fp in files:
                    with np.load(fp) as npz:
                        n = len(npz['global_root_positions'])
                        if n < min_window:
                            continue
                        ti = len(self.in_memory_motions)
                        self.in_memory_motions.append({
                            'local_joint_rotations': npz['local_quaternions'],
                            'global_root_positions': npz['global_root_positions'],
                            'offsets': self.offsets,
                            'style': -1,
                            'path': str(fp),
                        })
                        self.indices.extend((ti, start) for start in range(0, n - config.past_frames - config.future_frames + 1, stride))
            else:
                for fp in files:
                    with np.load(fp, mmap_mode='r') as npz:
                        if 'target_frames' in npz:
                            n = int(npz['target_frames'])
                        else:
                            n = int(npz['global_root_positions'].shape[0])
                    if n < min_window:
                        continue
                    ti = len(self.trials)
                    self.trials.append({'path': str(fp), 'num_frames': n})
                    self.indices.extend((ti, start) for start in range(0, n - config.past_frames - config.future_frames + 1, stride))

        if not self.indices:
            raise ValueError('No usable AMASS windows found matching duration criteria')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        ti, start = self.indices[index]
        c = self.config
        if self.in_memory_motions is not None:
            m = self.in_memory_motions[ti]
            quaternions = m['local_joint_rotations']
            root_positions = m['global_root_positions']
            offsets = m.get('offsets', self.offsets)
        else:
            trial = self.trials[ti]
            with np.load(trial['path']) as npz:
                quaternions = npz['local_quaternions']
                root_positions = npz['global_root_positions']
            offsets = self.offsets

        n = len(root_positions)
        size = np.random.randint(c.style_min, min(n, c.style_max) + 1)
        choices = np.arange(n - size + 1)
        disjoint = choices[(choices + size <= start) | (choices >= start + c.past_frames + c.future_frames)]
        if len(disjoint):
            choices = disjoint
        elif len(choices) > 1:
            choices = choices[choices != start]
        ref = int(np.random.choice(choices))

        root = torch.as_tensor(root_positions, dtype=torch.float32)
        offsets_tensor = torch.as_tensor(offsets, dtype=torch.float32)
        quaternions_tensor = torch.as_tensor(quaternions, dtype=torch.float32)
        end = start + c.past_frames + c.future_frames
        content = encode_motion(
            quat_to_rotmat(quaternions_tensor[start:end]),
            root[start:end],
            offsets_tensor,
            self.parents,
            c.past_frames - 1,
        )
        style = encode_motion(
            quat_to_rotmat(quaternions_tensor[ref:ref+size]),
            root[ref:ref+size],
            offsets_tensor,
            self.parents,
            0,
        )
        past, future = content[:c.past_frames], content[c.past_frames:]
        yaw = heading(self.layout.split(future)[1])
        trajectory = torch.cat((future[:, :2], yaw.sin()[:, None], yaw.cos()[:, None]), -1)
        style_conditioned = bool(torch.rand(1).item() >= self.style_drop_prob) if self.style_drop_prob > 0 else True
        return dict(
            past=past,
            future=future,
            style=style,
            trajectory=trajectory,
            offsets=offsets_tensor,
            label=torch.tensor(-1, dtype=torch.long),
            dataset_id=torch.tensor(1, dtype=torch.long),
            is_styled=torch.tensor(False, dtype=torch.bool),
            has_style_label=torch.tensor(False, dtype=torch.bool),
            style_conditioned=torch.tensor(style_conditioned, dtype=torch.bool),
        )


class CrossMotionDataset(Dataset):
    """Joint dataset combining 100STYLE and AMASS canonical representations."""
    def __init__(
        self,
        style_dataset: MotionDataset,
        amass_dataset: AMASSDataset,
        sampling_mode: str = 'concat',
        amass_ratio: float = 0.5,
    ):
        self.style_dataset = style_dataset
        self.amass_dataset = amass_dataset
        self.sampling_mode = sampling_mode
        self.amass_ratio = float(amass_ratio)

        if sampling_mode not in ('concat', 'balanced', 'ratio'):
            raise ValueError(f"Unknown sampling mode: {sampling_mode}")
        if not (0.0 <= self.amass_ratio <= 1.0):
            raise ValueError("amass_ratio must be in [0, 1]")

        self.parents = style_dataset.parents
        self.layout = style_dataset.layout
        self.config = style_dataset.config
        self.data = style_dataset.data
        self.motions = style_dataset.motions

        if self.parents != amass_dataset.parents or self.config.fps != amass_dataset.config.fps:
            raise ValueError('Cross-dataset topology/FPS mismatch')
        if self.data['joint_names'] != CANONICAL_NAMES:
            raise ValueError('Cross-dataset joint names mismatch')
        if not np.allclose(self.motions[0]['offsets'], amass_dataset.offsets, atol=1e-6, rtol=0):
            raise ValueError('Cross-dataset offsets mismatch')
        self.set_epoch(0)

    def set_epoch(self, epoch):
        """Full style pass, independently shuffled AMASS cycles; reproducible on resume."""
        n, m = len(self.style_dataset), len(self.amass_dataset)
        rng = np.random.default_rng(np.random.SeedSequence([self.config.seed, epoch]))
        ratio = .5 if self.sampling_mode == 'balanced' else self.amass_ratio
        count = m if self.sampling_mode == 'concat' or ratio == 1 else round(n*ratio/(1-ratio))
        styled = np.arange(n) if self.sampling_mode == 'concat' or ratio < 1 else np.empty(0,dtype=int)
        if self.sampling_mode == 'concat': other = np.arange(m)
        else:
            chunks=[];remaining=count
            while remaining:
                chunk=rng.permutation(m)[:remaining];chunks.append(chunk);remaining-=len(chunk)
            other=np.concatenate(chunks) if chunks else np.empty(0,dtype=int)
        # Interleave balanced sources for bounded diagnostic batches. Randomize within AMASS,
        # and let DataLoader shuffle the resulting full schedule for optimization.
        if self.sampling_mode == 'balanced':
            self.schedule=np.column_stack((styled,other+n)).reshape(-1)
        else: self.schedule=np.concatenate((styled,other+n))

    def __len__(self):
        return len(self.schedule)

    def __getitem__(self, index):
        selected=int(self.schedule[index]);n=len(self.style_dataset)
        return self.style_dataset[selected] if selected<n else self.amass_dataset[selected-n]


def create_cross_loader(
    dataset: Union[MotionDataset, AMASSDataset, CrossMotionDataset],
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    drop_last: bool = True,
    **kwargs: Any,
) -> DataLoader:
    """Create a standard DataLoader with collate_motion."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_motion,
        drop_last=drop_last,
        **kwargs,
    )


def collate_motion(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    result = {}
    for k in batch[0]:
        if k == 'style':
            continue
        v0 = batch[0][k]
        if isinstance(v0, torch.Tensor):
            result[k] = torch.stack([sample[k] for sample in batch])
        else:
            result[k] = [sample[k] for sample in batch]
    lengths = torch.tensor([len(sample['style']) for sample in batch])
    result['style'] = pad_sequence([s['style'] for s in batch], batch_first=True)
    result['style_mask'] = torch.arange(result['style'].shape[1])[None] >= lengths[:, None]
    return result
