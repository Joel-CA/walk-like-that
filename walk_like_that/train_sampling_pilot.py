"""Bounded sampling ablation; parent protocol remains immutable and separate."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data.dataset import MotionDataset, AMASSDataset, CrossMotionDataset, collate_motion
from .data.preprocess_amass import file_hash
from .models.losses import motion_loss, resolve_foot_indices
from .train_mask_pilot import require, validate_parent, restore, state_digest
from .utils.experiment import ExperimentLogger, WandbOptions

RATIO = 626859 / (626859 + 300053)
PARENT = '3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47'


def arms():
    return [dict(name=f'seed{seed}_{name}', seed=seed, amass_stride=stride, amass_probability=ratio)
            for seed in (5021, 5022)
            for name, stride, ratio in [('A', 10, .5), ('B', 5, .5), ('C', 10, RATIO), ('D', 5, RATIO)]]


def validate_plan(p):
    require(set(p) == {'version', 'checkpoint', 'parent', 'style_data', 'style_protocol',
        'amass_data', 'amass_protocol', 'output_root', 'updates', 'arms', 'wandb'}, 'Unexpected plan fields')
    require(p['version'] == 'sampling_ablation_v1' and p['updates'] == 10000, 'Unapproved budget/version')
    require(p['arms'] == arms(), 'Unapproved sampling delta')
    require(p['parent']['sha256'] == PARENT and p['parent']['epoch'] == 99 and
            p['parent']['step'] == 1875400, 'Unapproved parent')


def cycles(size, count, rng):
    require(size > 0 and count >= 0, 'Invalid source population')
    chunks = []
    while count:
        chunk = rng.permutation(size)[:count]; chunks.append(chunk); count -= len(chunk)
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)


class SamplingDataset(Dataset):
    """Exact source quotas; independent per-source ordering and per-draw references."""
    def __init__(self, style, amass, samples, probability, seed):
        require(samples > 0 and 0 <= probability <= 1, 'Invalid sampling budget/probability')
        self.sources = (style, amass); self.seed = seed
        ranks = np.random.default_rng(np.random.SeedSequence([seed, 0])).permutation(samples)
        self.source_ids = np.zeros(samples, dtype=np.int64)
        self.source_ids[ranks[:round(samples * probability)]] = 1
        self.quotas = [int((self.source_ids == k).sum()) for k in (0, 1)]
        self.draws = np.empty(samples, dtype=np.int64); self.indices = np.empty(samples, dtype=np.int64)
        for source in (0, 1):
            slots = np.flatnonzero(self.source_ids == source)
            self.draws[slots] = np.arange(len(slots))
            self.indices[slots] = cycles(len(self.sources[source]), len(slots),
                np.random.default_rng(np.random.SeedSequence([seed, 1, source])))

    def __len__(self):
        return len(self.source_ids)

    def __getitem__(self, index):
        source, draw, selected = map(int, (self.source_ids[index], self.draws[index], self.indices[index]))
        dataset = self.sources[source]
        sample_seed = int(np.random.SeedSequence([self.seed, 2, source, draw]).generate_state(1)[0])
        state = np.random.get_state()
        try:
            np.random.seed(sample_seed)
            # Production datasets use NumPy for reference selection; isolate torch as well.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(sample_seed)
                item = dataset[selected]
        finally:
            np.random.set_state(state)
        require(int(item['dataset_id']) == source, 'Source label mismatch')
        motion, start = dataset.indices[selected]
        if source == 0:
            clip = dataset.motions[motion]['filename']
            n = len(dataset.motions[motion]['global_root_positions'])
        else:
            clip = dataset.trials[motion]['path']; n = dataset.trials[motion]['num_frames']
        # Reproduce reference draws for an auditable identity, without touching RNG state.
        rng = np.random.RandomState(sample_seed); c = dataset.config
        size = int(rng.randint(c.style_min, min(n, c.style_max) + 1))
        choices = np.arange(n - size + 1)
        disjoint = choices[(choices + size <= start) | (choices >= start + c.past_frames + c.future_frames)]
        if len(disjoint): choices = disjoint
        elif len(choices) > 1: choices = choices[choices != start]
        ref = int(rng.choice(choices))
        metadata = dict(source=source, draw=draw, window=selected, clip=str(clip), start=start,
                        reference_start=ref, reference_frames=size, sample_seed=sample_seed)
        require(len(item['style']) == size, 'Reference sampling implementation changed')
        return item, metadata


def collate(rows):
    return collate_motion([r[0] for r in rows]), [r[1] for r in rows]


def checkpoint(saved, model, optimizer, provenance, update, config):
    require(1 <= update <= 10000, 'Invalid checkpoint update')
    require(all(int(s['step']) == saved['step'] + update for s in optimizer.state.values()), 'Adam step differs')
    cp = {k: copy.deepcopy(saved[k]) for k in ('parents', 'joint_names', 'offsets', 'styles', 'holdout_styles',
          'objective', 'dataset_sha256', 'data_protocol_sha256')}
    # No stale joint_protocol that could masquerade as the unchanged training distribution.
    cp.update(model=model.state_dict(), optimizer=optimizer.state_dict(), config=config.to_dict(),
              epoch=saved['epoch'], step=saved['step'] + update, diagnostic_only=True,
              parent_joint_protocol=copy.deepcopy(saved['joint_protocol']),
              sampling_pilot={**provenance, 'updates_completed': update})
    return cp


def train(model, optimizer, diffusion, dataset, parents, budget, seed, device, output,
          parent_step, logger=None, callback=None):
    require(1 <= budget <= 10000 and budget * model.config.batch_size <= len(dataset), 'Invalid update budget')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    noise_rng = torch.Generator(device=device).manual_seed(seed + 100000)
    loader = DataLoader(dataset, batch_size=model.config.batch_size, shuffle=False, num_workers=0,
                        collate_fn=collate, generator=torch.Generator().manual_seed(seed + 200000))
    counts = [0, 0]; unique = [set(), set()]; masked = 0; mask = {}; start = time.monotonic()
    def observe(module, args): mask['bits'] = (args[0] == 0).flatten(1).all(1).detach()
    hook = model.past.register_forward_pre_hook(observe)
    model.train()
    try:
        with (output / 'samples.jsonl').open('x') as samples, (output / 'metrics.jsonl').open('x') as metrics:
            for update, (batch, metadata) in enumerate(loader, 1):
                b = {k: v.to(device) for k, v in batch.items()}
                t = torch.randint(model.config.diffusion_steps, (len(b['future']),), device=device, generator=noise_rng)
                noise = torch.randn(b['future'].shape, dtype=b['future'].dtype, device=device, generator=noise_rng)
                noisy = diffusion.q_sample(b['future'] / model.scale, t, noise=noise)
                pred = model(noisy, t, b['past'], b['trajectory'], b['style'], b['style_mask']) * model.scale
                losses = motion_loss(pred, b['future'], model.layout, b['offsets'], parents, model.config)
                require(all(torch.isfinite(v).all() for v in losses.values()), 'Nonfinite loss')
                optimizer.zero_grad(); losses['loss'].backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step(); masked += int(mask['bits'].sum())
                for row in metadata:
                    counts[row['source']] += 1; unique[row['source']].add(row['window'])
                row = dict(update=update, global_step=parent_step + update, gradient_norm=float(norm),
                    clipped=bool(norm > 1), counts=counts.copy(), masked=masked,
                    **{k: float(v.detach()) for k, v in losses.items()})
                # Source-specific loss evaluated on the same predictions, not another stochastic forward.
                if update % 100 == 0 or update == budget:
                    with torch.no_grad():
                        for source, name in enumerate(('100style', 'amass')):
                            keep = b['dataset_id'] == source
                            if keep.any():
                                terms = motion_loss(pred[keep].detach(), b['future'][keep], model.layout,
                                                    b['offsets'][keep], parents, model.config)
                                row[name] = {k: float(v) for k, v in terms.items()}
                samples.write(json.dumps(dict(update=update, samples=metadata, batch_sha256=state_digest(batch),
                    noise_sha256=state_digest((t, noise)))) + '\n')
                metrics.write(json.dumps(row) + '\n')
                if logger and logger.should_log(update):
                    logs = {'train/' + k: v for k, v in row.items() if isinstance(v, (int, float))}
                    for name in ('100style', 'amass'):
                        logs.update({f'train/{name}/{k}': v for k, v in row.get(name, {}).items()})
                    logs.update({'sampling/amass_fraction': counts[1] / sum(counts),
                                 'sampling/mask_fraction': masked / sum(counts)})
                    logger.log(logs, parent_step + update)
                if update % 100 == 0 or update == budget:
                    samples.flush(); metrics.flush()
                    print(json.dumps(dict(update=update, counts=counts, elapsed_seconds=time.monotonic()-start)), flush=True)
                if callback and (update in (2000, 5000, 10000) or update == budget): callback(update)
                if update == budget: break
    finally:
        hook.remove()
    require(sum(counts) == budget * model.config.batch_size, 'Short training run')
    require(all(int(s['step']) == parent_step + budget for s in optimizer.state.values()), 'Adam budget mismatch')
    if budget * model.config.batch_size == len(dataset): require(counts == dataset.quotas, 'Source quota mismatch')
    return dict(updates=budget, final_step=parent_step + budget, counts=counts,
        unique_windows=list(map(len, unique)), repeated_draws=[counts[i] - len(unique[i]) for i in (0,1)],
        mask_fraction=masked / sum(counts), elapsed_seconds=time.monotonic()-start,
        samples_sha256=file_hash(output/'samples.jsonl'))


def evaluate(model, diffusion, styled, protocol, p, partition, out, update, logger, saved):
    from .evaluation.benchmark import evaluation_state
    from .evaluation.reproduction_validation import evaluate_development
    from .evaluation.amass_development import evaluate_amass_development
    from .evaluation.training_preview import training_preview, render_comparison
    directory = out / f'diagnostics_{update:05d}'; directory.mkdir()
    with evaluation_state(model):
        sr = evaluate_development(model, diffusion, styled.data, protocol)
        ar = evaluate_amass_development(model, diffusion, p['amass_data'], partition)
        (directory/'development.json').write_text(json.dumps(dict(style=sr, amass=ar), indent=2)+'\n')
        logger.log({'development/style_mse': sr['macro_mse'], 'development/amass_mse': ar['macro_mse'],
            **{'development/amass/'+k: v for k,v in ar['per_subset_mse'].items()}}, saved['step']+update)
        names = ['Neutral', 'Zombie', 'Aeroplane', 'Dinosaur']
        training_preview(model, diffusion, dict(styled.data, motions=styled.data['development_motions']),
                         directory, 1, styles=names, seconds=3, seed=2026)
        with np.load(directory/'epoch_0001.npz') as archive:
            positions = [[archive[f'{r}_{c}'].copy() for c in range(4)] for r in range(3)]
        render_comparison(positions, [[f'{n}: {kind}' for n in names] for kind in
            ('reference', 'matched history', 'common history')], saved['parents'], directory/'styles.gif',
            model.config.fps, f'Sampling pilot | {out.name} | +{update} updates')
        (directory/'epoch_0001.gif').unlink()  # Never present the legacy epoch label as this run's epoch.
        logger.video('preview/styles', directory/'styles.gif', saved['step']+update)


def run(plan_path, arm_index, expected_hash, device='cuda', smoke=False, preflight=False):
    require(file_hash(plan_path) == expected_hash, 'Plan changed')
    p = json.loads(plan_path.read_text()); validate_plan(p)
    source = plan_path.parent.resolve()
    for name, h in json.loads((source/'source_hashes.json').read_text()).items():
        path = (source/name).resolve()
        require(path.is_relative_to(source) and file_hash(path) == h, 'Source changed: '+name)
    require(0 <= arm_index < len(p['arms']), 'Invalid arm')
    arm = p['arms'][arm_index]
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    if device.startswith('cuda'):
        require(torch.cuda.is_available(), 'CUDA unavailable')
        torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True)
    protocol = json.loads(Path(p['style_protocol']).read_text()); partition = json.loads(Path(p['amass_protocol']).read_text())
    saved = torch.load(p['checkpoint'], map_location='cpu', weights_only=False)
    c = validate_parent(saved, protocol, partition, file_hash(Path(p['amass_data'])/'manifest.json'),
                        file_hash(p['style_data']), file_hash(p['checkpoint']), p['parent'])
    if preflight:
        require(device == 'cpu', 'Preflight must use CPU')
        model, optimizer, _ = restore(saved, c, device)
        print(json.dumps(dict(status='preflight_passed', parent_sha256=PARENT,
            restored_model=state_digest(model.state_dict()), restored_adam=state_digest(optimizer.state_dict()))), flush=True)
        return
    root = Path(p['output_root']).resolve(); out = root / (('smoke_' if smoke else '') + arm['name'])
    require(not out.exists(), 'Output exists; refusing duplicate/restart')
    require(not Path(p['checkpoint']).resolve().is_relative_to(root), 'Parent inside output root')
    print('Validating frozen training files and source partitions', flush=True)
    styled = MotionDataset(p['style_data'], c, manifest=protocol)
    require(saved['parents'] == styled.parents and saved['joint_names'] == styled.data['joint_names'], 'Skeleton mismatch')
    require(np.allclose(saved['offsets'], styled.motions[0]['offsets'], atol=1e-6, rtol=0), 'Offsets mismatch')
    amass = AMASSDataset(p['amass_data'], c, stride=arm['amass_stride'], partition=partition,
                        offsets=styled.motions[0]['offsets'], parents=styled.parents)
    CrossMotionDataset(styled, amass)  # Existing topology/FPS/offset guards.
    require(len(styled) == 300053 and len(amass) == {5:626859, 10:316088}[arm['amass_stride']], 'Population differs')
    dataset = SamplingDataset(styled, amass, p['updates']*c.batch_size, arm['amass_probability'], arm['seed'])
    c.foot_indices = resolve_foot_indices(c, saved['joint_names'])
    model, optimizer, diffusion = restore(saved, c, device)
    provenance = dict(version=p['version'], plan_sha256=expected_hash, parent_sha256=PARENT,
        source_hashes_sha256=file_hash(source/'source_hashes.json'), runtime_sampling=arm, quotas=dataset.quotas,
        parent_joint_protocol=saved['joint_protocol'], diagnostic_only=True, smoke=smoke,
        restored=dict(model=state_digest(model.state_dict()), optimizer=state_digest(optimizer.state_dict())),
        source_populations=[len(styled),len(amass)], slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        torch_version=torch.__version__, device=torch.cuda.get_device_name() if device.startswith('cuda') else device)
    out.mkdir(parents=True, exist_ok=False)
    (out/'started.json').write_text(json.dumps(provenance, indent=2)+'\n')
    options = dict(p['wandb']); options['mode'] = 'disabled' if smoke else options['mode']
    with ExperimentLogger(WandbOptions(**options, name='sampling-v1-'+arm['name'], group='sampling-ablation-v1'), out,
                          'sampling-ablation-v1', provenance) as logger:
        (out/'wandb.json').write_text(json.dumps(logger.metadata, indent=2)+'\n')
        def save(update):
            path = out/f'update_{update:05d}.pt'
            torch.save(checkpoint(saved, model, optimizer, provenance, update, c), str(path)+'.tmp')
            Path(str(path)+'.tmp').replace(path)
            (out/f'checkpoint_{update:05d}.json').write_text(json.dumps(dict(update=update, sha256=file_hash(path)))+'\n')
            evaluate(model, diffusion, styled, protocol, p, partition, out, update, logger, saved)
        result = train(model, optimizer, diffusion, dataset, saved['parents'], 16 if smoke else p['updates'],
                       arm['seed'], device, out, saved['step'], logger, save)
    require(file_hash(p['checkpoint']) == PARENT, 'Parent changed')
    (out/'completed.json').write_text(json.dumps({**provenance, **result, 'status':'complete'}, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True); parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--arm', type=int, required=True); parser.add_argument('--device', default='cuda')
    mode=parser.add_mutually_exclusive_group(); mode.add_argument('--smoke', action='store_true'); mode.add_argument('--preflight', action='store_true')
    a = parser.parse_args(); run(a.plan, a.arm, a.plan_sha256, a.device, a.smoke, a.preflight)
