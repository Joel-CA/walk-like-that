"""Joint training of the style register encoder and x0 diffusion denoiser."""
import argparse
import json
from pathlib import Path
import random
import time
import warnings
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from .config.default import Config
from .data.dataset import (
    AMASSDataset,
    CrossMotionDataset,
    MotionDataset,
    collate_motion,
    create_cross_loader,
)
from .models.diffusion_model import MotionModel
from .models.gaussian_diffusion import GaussianDiffusion
from .models.losses import motion_loss, resolve_foot_indices, objective_provenance, validate_objective_checkpoint
from .utils.experiment import ExperimentLogger, add_wandb_arguments, pop_wandb_options


def load_checkpoint(path, device='cpu'):
    saved = torch.load(path, map_location=device, weights_only=False)
    config = Config(**saved['config'])
    validate_objective_checkpoint(saved, config)
    model = MotionModel(len(saved['parents']), config).to(device)
    model.load_state_dict(saved['model'])
    return model.eval(), GaussianDiffusion(config.diffusion_steps).to(device), saved


def train(data, output, config=None, device='cpu', resume=None, max_steps=None, wandb_options=None,
          fork_from=None, preview_every=1, preview_styles=None, preview_seconds=3.,
          keep_epoch_checkpoints=False, eval_manifest=None, eval_video=False, fork_seed=None,
          data_manifest=None, epochs_per_invocation=None,
          amass_data_path=None, amass_data=None, dataset_sampling_mode='balanced',
          amass_ratio=0.5, amass_stride=10, amass_cache_in_memory=False, amass_protocol=None):
    if resume and fork_from:
        raise ValueError('Choose resume or fork_from, not both')
    if fork_seed is not None and (not fork_from or not isinstance(fork_seed, int) or not 0 <= fork_seed < 2**32):
        raise ValueError('fork_seed requires fork_from and an integer in [0, 2**32)')
    if preview_every < 0 or preview_seconds <= 0:
        raise ValueError('Invalid preview cadence or duration')
    if epochs_per_invocation is not None and epochs_per_invocation < 1:
        raise ValueError('epochs_per_invocation must be positive')
    c = config or Config()
    random.seed(c.seed)
    np.random.seed(c.seed)
    torch.manual_seed(c.seed)
    protocol = json.loads(Path(data_manifest).read_text()) if data_manifest else None
    protocol_sha256 = None
    if protocol:
        from .data.reproduction_protocol import json_hash
        protocol_sha256 = json_hash(protocol)
        if eval_manifest:
            raise ValueError('Reproduction data manifests use development-only validation, not legacy eval manifests')
    dataset = MotionDataset(data, c, manifest=protocol)
    validation_manifest = None
    if eval_manifest:
        from .evaluation.benchmark import digest, validate_manifest
        validation_manifest = json.loads(Path(eval_manifest).read_text())
        if digest(data) != validation_manifest['data_sha256']:
            raise ValueError('Dataset checksum differs from evaluation manifest')
        validate_manifest(dataset.data, c, validation_manifest)
    c.foot_indices = resolve_foot_indices(c, dataset.data['joint_names'])
    objective = objective_provenance(c)
    data_sha256 = None
    if c.loss_version != 'legacy_v1':
        from .evaluation.benchmark import digest
        data_sha256 = digest(data)
    amass_path = amass_data_path or amass_data
    amass_dataset = None
    joint_protocol = None
    amass_partition = json.loads(Path(amass_protocol).read_text()) if amass_protocol else None
    if amass_partition is not None and amass_path is None:
        raise ValueError('AMASS protocol requires AMASS data')
    if amass_path is not None:
        if c.loss_version != 'legacy_v1' and protocol is None:
            raise ValueError('Joint reproduction training requires an explicit 100STYLE data manifest')
        if c.loss_version != 'legacy_v1' and amass_partition is None:
            raise ValueError('Joint reproduction training requires an AMASS partition protocol')
        amass_dataset = AMASSDataset(
            path=amass_path,
            config=c,
            stride=amass_stride, partition=amass_partition,
            offsets=dataset.motions[0]['offsets'], parents=dataset.parents,
            cache_in_memory=amass_cache_in_memory,
        )
        dataset = CrossMotionDataset(
            style_dataset=dataset,
            amass_dataset=amass_dataset,
            sampling_mode=dataset_sampling_mode,
            amass_ratio=amass_ratio,
        )
    if amass_dataset is not None:
        joint_protocol = dict(version='cross_v2', amass_manifest_sha256=amass_dataset.manifest_sha256,
            stride=amass_stride, sampling_mode=dataset_sampling_mode, amass_ratio=amass_ratio,
            sampler='epoch_random_cycles_v2', seed=c.seed)
        if amass_partition is not None:
            from .data.preprocess_amass import identity
            joint_protocol['partition_sha256']=identity(amass_partition)
    model = MotionModel(len(dataset.parents), c).to(device)
    diffusion = GaussianDiffusion(c.diffusion_steps).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=c.learning_rate)
    start, step = 0, 0
    previous_run = None
    rng_fork_seed = fork_seed
    if resume or fork_from:
        saved = torch.load(resume or fork_from, map_location=device, weights_only=False)
        if saved.get('joint_protocol') != joint_protocol:
            raise ValueError('Resume checkpoint joint-data provenance differs; use fresh training for repaired data')
        previous_config = Config(**saved['config']).to_dict()
        if saved.get('data_protocol_sha256') != protocol_sha256:
            raise ValueError('Resume checkpoint diffusion data protocol differs')
        validate_objective_checkpoint(saved, Config(**saved['config']))
        if c.loss_version != 'legacy_v1' and saved.get('diagnostic_only'):
            raise ValueError('A diagnostic-only checkpoint cannot initialize reproduction training')
        if c.loss_version != 'legacy_v1' and saved.get('dataset_sha256') != data_sha256:
            raise ValueError('Versioned-objective training requires the identical dataset checksum')
        changed = {key for key in previous_config if previous_config[key] != c.to_dict()[key]}
        allowed = {'epochs', 'past_mask_prob', 'learning_rate', 'velocity_weight',
                   'consistency_weight', 'foot_weight', 'foot_contact_mode'} if fork_from else set()
        if changed - allowed or saved['parents'] != dataset.parents or saved['joint_names'] != dataset.data['joint_names']:
            raise ValueError('Resume checkpoint configuration or skeleton differs')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        start, step = saved['epoch']+1, saved['step']
        if fork_from:
            for group in optimizer.param_groups:
                group['lr'] = c.learning_rate
        else:
            previous_run = saved.get('wandb')
            rng_fork_seed = saved.get('fork_seed')
        torch.set_rng_state(saved['torch_rng'].cpu())
        np.random.set_state(saved['numpy_rng'])
        random.setstate(saved['python_rng'])
        if device.startswith('cuda') and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])
        if start >= c.epochs:
            raise ValueError('Checkpoint already reached the requested epoch count')
    loader = create_cross_loader(dataset, batch_size=c.batch_size, shuffle=True, drop_last=False)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if amass_partition is not None:
        (output/'amass_protocol.json').write_text(json.dumps(amass_partition,indent=2)+'\n')
    tracking_config = {**c.to_dict(), 'data': str(data), 'device': device,
                       'objective': objective, 'dataset_sha256': data_sha256,
                       'data_protocol_sha256': protocol_sha256,
                       'training_windows': len(dataset), 'training_clips': len(dataset.motions),
                       'joint_names': dataset.data['joint_names'], 'holdout_styles': dataset.data['holdout_styles'],
                       'feature_dim': dataset.layout.dim, 'resume_checkpoint': str(resume) if resume else None,
                       'fork_checkpoint': str(fork_from) if fork_from else None,
                       'fork_seed': rng_fork_seed,
                       'preview_every': preview_every, 'preview_styles': preview_styles,
                       'preview_seconds': preview_seconds, 'attention_bias_implementation': 'additive_unfused_layer'}
    if amass_path is not None:
        if c.loss_version != 'legacy_v1' and protocol is None:
            raise ValueError('Joint reproduction training requires an explicit 100STYLE data manifest')
        tracking_config['joint_protocol'] = joint_protocol
        tracking_config['amass_data_path'] = str(amass_path)
        tracking_config['dataset_sampling_mode'] = dataset_sampling_mode
        tracking_config['amass_ratio'] = amass_ratio
        tracking_config['amass_windows'] = len(amass_dataset)
    if eval_manifest:
        tracking_config['eval_manifest_sha256'] = digest(eval_manifest)
    if protocol:
        (output/'data_protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
        tracking_config['sampling'] = protocol['sampling']
        preview_data = dict(dataset.data, motions=dataset.data['development_motions'])
        available = {m['style_name'] for m in preview_data['motions']}
        if preview_styles and not set(preview_styles) <= available:
            raise ValueError('Reproduction previews must use training-style development clips')
        if preview_styles is None:
            preview_styles = [s for s in ('Neutral','Zombie','Aeroplane','Dinosaur') if s in available]
    else:
        preview_data = dataset.data
    with ExperimentLogger(wandb_options, output, 'diffusion', tracking_config, previous_run) as experiment:
        # Override only the continuation RNG, after restoring model/Adam and
        # initializing logging. Resume always restores the saved live RNG state.
        if fork_seed is not None:
            random.seed(fork_seed)
            np.random.seed(fork_seed)
            torch.manual_seed(fork_seed)
            if device.startswith('cuda'):
                torch.cuda.manual_seed_all(fork_seed)
        stop = min(c.epochs, start+epochs_per_invocation) if epochs_per_invocation else c.epochs
        for epoch in range(start, stop):
            if isinstance(dataset, CrossMotionDataset): dataset.set_epoch(epoch)
            model.train()
            epoch_totals, epoch_samples = {}, 0
            source_totals, source_counts = {}, {}
            epoch_start = time.perf_counter()
            progress = tqdm(loader, desc=f'Epoch {epoch+1}/{c.epochs}')
            for batch in progress:
                b = {k: v.to(device) for k, v in batch.items()}
                t = torch.randint(c.diffusion_steps, (b['future'].shape[0],), device=device)
                clean = b['future']/model.scale
                noisy = diffusion.q_sample(clean, t)
                prediction = model(noisy, t, b['past'], b['trajectory'], b['style'], b['style_mask']) * model.scale
                losses = motion_loss(prediction, b['future'], dataset.layout, b['offsets'], dataset.parents, c)
                if not torch.isfinite(losses['loss']):
                    raise FloatingPointError('Non-finite diffusion loss')
                optimizer.zero_grad()
                losses['loss'].backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                step += 1
                samples = b['future'].shape[0]
                epoch_samples += samples
                for name, value in losses.items():
                    epoch_totals[name] = epoch_totals.get(name, 0.) + value.detach()*samples
                if amass_dataset is not None:
                    per_item = (prediction.detach()-b['future']).square().flatten(1).mean(1)
                    for source_id, source_name in ((0,'100style'),(1,'amass')):
                        mask=b['dataset_id']==source_id
                        source_totals[source_name]=source_totals.get(source_name,0.)+per_item[mask].sum()
                        source_counts[source_name]=source_counts.get(source_name,0)+int(mask.sum())
                if experiment.should_log(step):
                    experiment.log({**{f'train/{name}': float(value.detach()) for name, value in losses.items()},
                                    'train/epoch': epoch+1, 'train/gradient_norm': float(gradient_norm),
                                    'train/style_gradient_norm_clipped': float(torch.stack([
                                        p.grad.detach().norm() for p in model.style_encoder.parameters()
                                        if p.grad is not None]).norm()),
                                    'train/learning_rate': optimizer.param_groups[0]['lr']}, step)
                progress.set_postfix(loss=float(losses['loss'].detach()))
                if max_steps and step >= max_steps:
                    break
            saved = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=c.to_dict(),
                         objective=objective, dataset_sha256=data_sha256, joint_protocol=joint_protocol,
                         data_protocol_sha256=protocol_sha256,
                         diagnostic_only=bool((protocol or joint_protocol) and epoch_samples < len(dataset)),
                         parents=dataset.parents, joint_names=dataset.data['joint_names'],
                         offsets=dataset.motions[0]['offsets'], styles=dataset.data['styles'],
                         holdout_styles=dataset.data['holdout_styles'], epoch=epoch, step=step, fork_seed=rng_fork_seed,
                         wandb=experiment.metadata, torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                         python_rng=random.getstate(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
            torch.save(saved, output/'latest.pt.tmp')
            (output/'latest.pt.tmp').replace(output/'latest.pt')
            if keep_epoch_checkpoints:
                import shutil
                shutil.copyfile(output/'latest.pt', output/f'epoch_{epoch+1:04d}.pt')
            experiment.checkpoint(output/'latest.pt', step)
            elapsed = time.perf_counter()-epoch_start
            if source_counts:
                (output/f'source_metrics_epoch_{epoch+1:04d}.json').write_text(json.dumps({
                    name: dict(samples=count,mse=float(source_totals[name]/count))
                    for name,count in source_counts.items() if count},indent=2)+'\n')
                experiment.log({f'epoch/{name}/mse': float(source_totals[name]/count) for name,count in source_counts.items() if count},step)
                experiment.log({f'epoch/{name}/samples': count for name,count in source_counts.items()},step)
            foot_inactive = c.foot_weight > 0 and float(epoch_totals['contact_fraction']) == 0.
            if foot_inactive:
                warnings.warn(
                    f'Epoch {epoch+1}: foot loss is enabled but no reference contacts were detected '
                    f'(mode={c.foot_contact_mode}, selected joints={len(c.foot_indices)}). '
                    'The foot loss supplied no training signal; check contact geometry and definition.',
                    RuntimeWarning,
                )
            experiment.log({**{f'epoch/{name}': float(value/epoch_samples) for name, value in epoch_totals.items()},
                            'epoch/index': epoch+1, 'epoch/samples': epoch_samples,
                            'epoch/foot_loss_inactive': int(foot_inactive),
                            'epoch/seconds': elapsed, 'epoch/samples_per_second': epoch_samples/max(elapsed, 1e-9)}, step)
            if preview_every and (epoch+1) % preview_every == 0:
                from .evaluation.training_preview import training_preview
                metrics, video = training_preview(model, diffusion, preview_data, output/'previews',
                                                  epoch+1, preview_styles, preview_seconds)
                experiment.log(metrics, step)
                experiment.video('preview/styles', video, step)
                tqdm.write(f'Epoch {epoch+1} preview: {video}')
            if protocol:
                from .evaluation.reproduction_validation import evaluate_development
                report = evaluate_development(model, diffusion, dataset.data, protocol)
                target = output/'development'
                target.mkdir(exist_ok=True)
                (target/f'epoch_{epoch+1:04d}.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
                experiment.log({'development/mse': report['macro_mse']}, step)
            if amass_partition is not None:
                from .evaluation.amass_development import evaluate_amass_development
                report=evaluate_amass_development(model,diffusion,amass_path,amass_partition)
                target=output/'amass_development';target.mkdir(exist_ok=True)
                (target/f'epoch_{epoch+1:04d}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
                experiment.log({'development/amass/mse':report['macro_mse'],
                    **{f'development/amass/{k}/mse':v for k,v in report['per_subset_mse'].items()}},step)
            if validation_manifest is not None:
                from .evaluation.benchmark import evaluate
                report = evaluate(model, diffusion, dataset.data, validation_manifest,
                                  output/'evaluation'/f'epoch_{epoch+1:04d}', video=eval_video)
                experiment.log(report['metrics'], step)
                if eval_video:
                    experiment.video('evaluation/long_rollouts', output/'evaluation'/f'epoch_{epoch+1:04d}'/'rollouts.gif', step)
                tqdm.write(f'Epoch {epoch+1} held-out MSE: {report["metrics"]["validation/heldout/weighted_mse"]:.6f}')
            if max_steps and step >= max_steps:
                break
    return output/'latest.pt'


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', default='runs/diffusion')
    parser.add_argument('--config')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume')
    parser.add_argument('--fork-from', help='Continue weights/optimizer in a new W&B run; allow optimization ablations')
    parser.add_argument('--fork-seed', type=int, help='Fork only: reseed continuation randomness after restoring weights/Adam')
    parser.add_argument('--preview-every', type=int, default=1, help='Write/log a fixed style comparison every N epochs; 0 disables')
    parser.add_argument('--preview-styles', nargs='+')
    parser.add_argument('--preview-seconds', type=float, default=3.)
    parser.add_argument('--keep-epoch-checkpoints', action='store_true')
    parser.add_argument('--eval-manifest', help='Run fixed denoising/rollout validation after each epoch')
    parser.add_argument('--data-manifest', help='Frozen reproduction clip/style partitions and training budget')
    parser.add_argument('--eval-video', action='store_true', help='Render and log full-length validation rollout videos each epoch')
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--epochs-per-invocation', type=int, help='Stop after complete epochs without changing the frozen total schedule')
    parser.add_argument('--amass-data-path', '--amass_data_path', default=None, help='Path to preprocessed AMASS canonical npz files or directory')
    parser.add_argument('--dataset-sampling-mode', '--dataset_sampling_mode', choices=['concat', 'balanced', 'ratio'], default='balanced', help='Cross-dataset sampling mode')
    parser.add_argument('--amass-ratio', '--amass_ratio', type=float, default=0.5, help='AMASS sample ratio for ratio sampling mode')
    parser.add_argument('--amass-protocol', help='Frozen AMASS source-folder partitions and reviewed exclusions')
    parser.add_argument('--amass-stride', '--amass_stride', type=int, default=10, help='Window stride for AMASS motion extraction')
    parser.add_argument('--amass-cache-in-memory', '--amass_cache_in_memory', action='store_true', default=False, help='Cache AMASS trials in memory')
    add_wandb_arguments(parser)
    return parser


def main():
    parser = build_parser()
    args = vars(parser.parse_args())
    args['wandb_options'] = pop_wandb_options(args)
    args['config'] = Config.load(args['config'])
    train(**args)


if __name__ == '__main__':
    main()
