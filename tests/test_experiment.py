"""Training integration checks without a W&B account or network access."""
import argparse
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from walk_like_that.config import Config
from walk_like_that.utils.experiment import (
    ExperimentLogger, WandbOptions, add_wandb_arguments, pop_wandb_options,
)


@pytest.fixture
def sdk(monkeypatch):
    class Run:
        def __init__(self, settings):
            self.settings = settings
            self.id = settings.get('id') or f'run-{len(runs)}'
            self.project, self.entity = settings['project'], settings['entity'] or 'test-team'
            self.summary, self.history, self.artifacts, self.finished = {}, [], [], []

        def define_metric(self, *args, **kwargs):
            pass

        def log(self, metrics):
            self.history.append(metrics)

        def log_artifact(self, artifact, **kwargs):
            self.artifacts.append(artifact)

        def finish(self, exit_code=0):
            self.finished.append(exit_code)

    class Artifact:
        def __init__(self, name, **kwargs):
            self.name, self.files = name, []

        def add_file(self, path):
            self.files.append(path)

    runs = []

    def init(**kwargs):
        run = Run(kwargs)
        runs.append(run)
        return run

    monkeypatch.setitem(sys.modules, 'wandb', SimpleNamespace(
        init=init, Artifact=Artifact, Video=lambda path, **kwargs: {'video': path}))
    return runs


@pytest.fixture
def training_data(tmp_path):
    frames = 60
    quaternions = np.zeros((frames, 3, 4), dtype=np.float32)
    quaternions[..., 0] = 1
    root = np.zeros((frames, 3), dtype=np.float32)
    root[:, 0], root[:, 2] = np.arange(frames)/60, 1.
    motion = dict(local_joint_rotations=quaternions, global_root_positions=root,
                  offsets=np.array([[0, 0, 0], [0, 0, .2], [0, 0, -1]], dtype=np.float32),
                  style=0, style_name='Normal')
    dataset = dict(version=2, motions=[motion], train_motions=[motion], test_motions=[],
                   parent_indices=[-1, 0, 0], joint_names=['Hips', 'Chest', 'RightAnkle'],
                   styles=['Normal'], holdout_styles=[], fps=30)
    path = tmp_path/'motions.pkl'
    with path.open('wb') as handle:
        pickle.dump(dataset, handle)
    return path, dataset


def test_disabled_does_not_import_wandb(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, 'wandb', None)
    with ExperimentLogger(None, tmp_path, 'test', {}) as logger:
        assert logger.metadata is None
        logger.log({'loss': 1.}, 1)
        logger.checkpoint(tmp_path/'unused.pt', 1)


def test_cli_environment_and_override(monkeypatch):
    monkeypatch.setenv('WANDB_MODE', 'offline')
    parser = argparse.ArgumentParser()
    add_wandb_arguments(parser)
    arguments = vars(parser.parse_args(['--wandb-project', 'locomotion']))
    options = pop_wandb_options(arguments)
    assert options.mode == 'offline' and options.project == 'locomotion'
    assert not arguments
    arguments = vars(parser.parse_args(['--wandb-mode', 'disabled']))
    assert pop_wandb_options(arguments).mode == 'disabled'
    with pytest.raises(ValueError, match='positive'):
        WandbOptions(log_every=0)


def test_failure_finishes_run_and_skips_artifact(sdk, tmp_path):
    with pytest.raises(FloatingPointError):
        with ExperimentLogger(WandbOptions(mode='offline', log_checkpoints=True), tmp_path, 'test', {}) as logger:
            logger.checkpoint(tmp_path/'model.pt', 3)
            raise FloatingPointError('training failed')
    assert sdk[0].finished == [1]
    assert not sdk[0].artifacts


def test_diffusion_logs_and_resumes_online_run(sdk, training_data, tmp_path):
    from walk_like_that.train_diffusion import train
    path, _ = training_data
    config = Config(latent_dim=32, ff_size=64, num_layers=1, dropout=0.,
                    past_frames=3, future_frames=6, overlap=1, style_min=6,
                    style_max=12, diffusion_steps=3, batch_size=2, epochs=2)
    options = WandbOptions(mode='online', project='test-project', name='test-run', log_checkpoints=True)
    checkpoint = train(path, tmp_path/'diffusion', config, max_steps=1, wandb_options=options, preview_every=0)
    saved = torch.load(checkpoint, weights_only=False)
    assert saved['wandb']['id'] == sdk[0].id
    assert 'train/reconstruction' in sdk[0].history[0]
    assert 'train/gradient_norm' in sdk[0].history[0]
    assert sdk[0].history[-1]['epoch/index'] == 1
    assert sdk[0].summary['checkpoint/step'] == 1
    assert sdk[0].finished == [0]
    assert sdk[0].artifacts[0].files == [str(checkpoint)]
    train(path, tmp_path/'diffusion', config, max_steps=2, resume=checkpoint, wandb_options=options, preview_every=0)
    assert sdk[1].settings['id'] == sdk[0].id
    assert sdk[1].settings['resume'] == 'allow'
    assert sdk[1].history[-1]['global_step'] == 2
    assert sdk[1].finished == [0]


def test_classifier_and_tracker_logging(sdk, training_data, tmp_path):
    from walk_like_that.evaluation.style_accuracy import train as train_classifier
    from walk_like_that.rl.train_tracker import train as train_tracker
    from walk_like_that.demo import motion_features, save_rollout
    path, dataset = training_data
    options = WandbOptions(mode='offline')
    train_classifier(path, tmp_path/'classifier.pt', epochs=1, wandb_options=options)
    assert sdk[0].settings['job_type'] == 'classifier'
    assert sdk[0].history[-1]['epoch/training_accuracy'] == 1.
    feature = motion_features(dataset['motions'][0], dataset['parent_indices'])
    metadata = dict(parents=dataset['parent_indices'], joint_names=dataset['joint_names'],
                    offsets=dataset['motions'][0]['offsets'], config={'fps': 30})
    save_rollout(tmp_path/'refs/a.npz', dict(features=feature, commands=torch.zeros(60, 3),
                                          desired=torch.zeros(60, 3)), metadata, 'Normal')
    train_tracker(tmp_path/'refs', tmp_path/'tracker.pt', iterations=1, num_envs=2, steps=4,
                  wandb_options=options)
    assert sdk[1].history[0]['global_step'] == 8
    assert 'ppo/kl' in sdk[1].history[0]
    assert 'reward/root_position' in sdk[1].history[0]
    assert sdk[1].summary['checkpoint/step'] == 8
    assert all(run.finished == [0] for run in sdk)


def test_offline_resume_starts_a_new_session(sdk, tmp_path):
    previous = dict(id='old-online', project='test-project', entity='test-team', mode='online')
    with ExperimentLogger(WandbOptions(mode='offline'), tmp_path, 'test', {}, previous):
        pass
    assert sdk[0].settings['id'] is None
    assert sdk[0].settings['resume'] is None


def test_epoch_preview_preserves_rng_and_logs_video(sdk, training_data, tmp_path, monkeypatch):
    from walk_like_that.train_diffusion import train, load_checkpoint
    from walk_like_that.evaluation import training_preview as previews
    path, data = training_data
    c = Config(latent_dim=32, ff_size=64, num_layers=1, dropout=0.,
               past_frames=3, future_frames=6, overlap=1, style_min=6,
               style_max=12, diffusion_steps=3, batch_size=2, epochs=2)
    def render(positions, titles, parents, path, fps, heading_text):
        assert len(positions) == 3
        assert all(np.isfinite(p).all() for row in positions for p in row)
        path.write_bytes(b'test-video')
    monkeypatch.setattr(previews, 'render_comparison', render)
    checkpoint = train(path, tmp_path/'preview', c, max_steps=1,
                       wandb_options=WandbOptions(mode='online'), preview_seconds=.2)
    assert (tmp_path/'preview/previews/epoch_0001.json').exists()
    assert any('preview/styles' in h for h in sdk[0].history)
    model, diffusion, _ = load_checkpoint(checkpoint)
    model.train()
    rng = torch.get_rng_state().clone()
    previews.training_preview(model, diffusion, data, tmp_path/'again', 1, seconds=.2)
    assert model.training
    torch.testing.assert_close(rng, torch.get_rng_state())
    c.past_mask_prob = .5
    c.learning_rate = 3e-5
    c.velocity_weight = .03
    c.foot_contact_mode = 'velocity'
    c.foot_weight = .01
    train(path, tmp_path/'fork', c, max_steps=2, fork_from=checkpoint,
          wandb_options=WandbOptions(mode='online'), preview_every=0)
    assert sdk[1].settings['id'] is None  # fork must not overwrite original W&B run
    saved = torch.load(tmp_path/'fork/latest.pt', weights_only=False)
    assert saved['epoch'] == 1 and saved['step'] == 2
    assert saved['config']['past_mask_prob'] == .5
    assert saved['config']['velocity_weight'] == .03
    assert saved['config']['foot_contact_mode'] == 'velocity'
    assert saved['config']['foot_weight'] == .01
    assert saved['optimizer']['param_groups'][0]['lr'] == 3e-5
    assert int(next(iter(saved['optimizer']['state'].values()))['step']) == 2


def test_velocity_contact_detects_stationary_raised_ankles(training_data):
    from walk_like_that.demo import motion_features
    from walk_like_that.data.motion_repr import MotionLayout
    from walk_like_that.models.losses import motion_loss
    _, data = training_data
    motion = data['motions'][0]
    motion['global_root_positions'][:, 0] = 0
    motion['offsets'][2, 2] = -.9  # ankle center is 10 cm above the floor
    target = motion_features(motion, data['parent_indices'])[None]
    layout = MotionLayout(3)
    prediction = target.clone()
    prediction[..., layout.positions.start+2*3] += torch.arange(60)*.01
    c = Config()
    c.foot_indices = [2]
    args = (prediction, target, layout, torch.from_numpy(motion['offsets'])[None], data['parent_indices'], c)
    height = motion_loss(*args)
    c.foot_contact_mode = 'velocity'
    velocity = motion_loss(*args)
    assert height['contact_fraction'] == 0
    assert velocity['contact_fraction'] == 1 and velocity['foot'] > 0


def test_inactive_foot_supervision_is_reported(sdk, training_data, tmp_path):
    from walk_like_that.train_diffusion import train
    path, data = training_data
    data['motions'][0]['offsets'][2, 2] = -.8  # No ankle centres below 1 cm.
    with path.open('wb') as f:
        pickle.dump(data, f)
    c = Config(latent_dim=16, ff_size=32, num_layers=1, dropout=0.,
               past_frames=3, future_frames=6, overlap=1, style_min=6,
               style_max=12, diffusion_steps=2, batch_size=2, epochs=1)
    with pytest.warns(RuntimeWarning, match='no reference contacts'):
        train(path, tmp_path/'inactive', c, max_steps=1, preview_every=0,
              wandb_options=WandbOptions(mode='online'))
    record = next(row for row in sdk[0].history if 'epoch/foot_loss_inactive' in row)
    assert record['epoch/foot_loss_inactive'] == 1
    assert record['epoch/contact_fraction'] == 0 and record['epoch/foot'] == 0
    c.foot_weight = 0.
    train(path, tmp_path/'disabled', c, max_steps=1, preview_every=0,
          wandb_options=WandbOptions(mode='online'))
    record = next(row for row in sdk[1].history if 'epoch/foot_loss_inactive' in row)
    assert record['epoch/foot_loss_inactive'] == 0


def test_adapted_training_checkpoint_guards(training_data, tmp_path):
    from walk_like_that.train_diffusion import train, load_checkpoint
    path,data=training_data
    data['motions'][0]['global_root_positions'][:,0]=0
    with path.open('wb') as f:pickle.dump(data,f)
    c=Config(latent_dim=16,ff_size=32,num_layers=1,dropout=0.,past_frames=3,future_frames=6,
             overlap=1,style_min=6,style_max=12,diffusion_steps=2,batch_size=2,epochs=1,
             loss_version='camdm_adapted_v1',foot_contact_mode='velocity',foot_joint_names=['RightAnkle'])
    checkpoint=train(path,tmp_path/'fresh',c,max_steps=1,preview_every=0)
    _,_,saved=load_checkpoint(checkpoint)
    assert saved['objective']['spec']['version']=='camdm_adapted_v1' and saved['dataset_sha256']
    c.epochs=2
    train(path,tmp_path/'fork',c,max_steps=2,preview_every=0,fork_from=checkpoint)
    bad=tmp_path/'bad.pt';saved['objective']['sha256']='bad';torch.save(saved,bad)
    with pytest.raises(ValueError,match='provenance'):load_checkpoint(bad)
    data['motions'][0]['global_root_positions'][0,0]=.1
    with path.open('wb') as f:pickle.dump(data,f)
    with pytest.raises(ValueError,match='checksum'):
        train(path,tmp_path/'changed_data',c,max_steps=2,preview_every=0,fork_from=checkpoint)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_fork_seed_pairs_noise_preserves_adam_and_resumes(sdk, training_data, tmp_path, monkeypatch, device):
    import copy
    import random
    from walk_like_that.train_diffusion import train
    from walk_like_that.models.gaussian_diffusion import GaussianDiffusion
    path, _ = training_data
    c = Config(latent_dim=16, ff_size=32, num_layers=1, dropout=.2,
               past_frames=3, future_frames=6, overlap=1, style_min=6,
               style_max=12, diffusion_steps=3, batch_size=2, epochs=3)
    source = train(path, tmp_path/'source', c, max_steps=1, preview_every=0, device=device)
    original = torch.load(source, map_location='cpu', weights_only=False)
    noises, initial_states = [], []
    q_sample, adam_step = GaussianDiffusion.q_sample, torch.optim.Adam.step

    def sample(self, clean, t, noise=None):
        result = q_sample(self, clean, t, noise)
        noises.append((result.detach().cpu().clone(), t.cpu().clone(),
                       random.getstate(), np.random.get_state()[1].copy()))
        return result

    def step(self, *args, **kwargs):
        initial_states.append(copy.deepcopy(self.state_dict()))
        return adam_step(self, *args, **kwargs)

    monkeypatch.setattr(GaussianDiffusion, 'q_sample', sample)
    monkeypatch.setattr(torch.optim.Adam, 'step', step)
    saved_runs = []
    for i, (seed, weight) in enumerate([(2027, .1), (2027, .03), (2027, .1), (2028, .1)]):
        config = Config(**{**c.to_dict(), 'velocity_weight':weight})
        checkpoint = train(path, tmp_path/f'fork{i}', config, device=device, fork_from=source,
                           fork_seed=seed, max_steps=2, preview_every=0,
                           wandb_options=WandbOptions(mode='online'))
        saved_runs.append(torch.load(checkpoint, map_location='cpu', weights_only=False))
        assert sdk[i].settings['config']['fork_seed'] == seed
        assert saved_runs[-1]['fork_seed'] == seed
        for key, state in original['optimizer']['state'].items():
            for name, value in state.items():
                torch.testing.assert_close(initial_states[i]['state'][key][name].cpu(), value, rtol=0, atol=0)
    for i in (1, 2):
        torch.testing.assert_close(noises[0][0], noises[i][0], rtol=0, atol=0)
        torch.testing.assert_close(noises[0][1], noises[i][1], rtol=0, atol=0)
        assert noises[0][2] == noises[i][2]
        np.testing.assert_array_equal(noises[0][3], noises[i][3])
    assert not torch.equal(noises[0][0], noises[3][0])
    for key in saved_runs[0]['model']:
        torch.testing.assert_close(saved_runs[0]['model'][key], saved_runs[2]['model'][key], rtol=0, atol=0)
    # Resume twice from the same fork: retain its live RNG, rather than reseeding.
    for i in range(2):
        checkpoint = train(path, tmp_path/f'resume{i}', c, device=device,
                           resume=tmp_path/'fork0/latest.pt', max_steps=3, preview_every=0)
        assert torch.load(checkpoint, weights_only=False)['fork_seed'] == 2027
    torch.testing.assert_close(noises[4][0], noises[5][0], rtol=0, atol=0)
    assert not torch.equal(noises[0][0], noises[4][0])


@pytest.mark.parametrize('kwargs', [dict(fork_seed=1), dict(fork_from='unused', fork_seed=-1),
                                  dict(fork_from='unused', fork_seed=2**32)])
def test_invalid_fork_seed_is_rejected_before_loading_data(tmp_path, kwargs):
    from walk_like_that.train_diffusion import train
    with pytest.raises(ValueError, match='fork_seed'):
        train('missing', tmp_path, **kwargs)


def test_complete_epoch_chunks_resume_identically(training_data, tmp_path):
    from walk_like_that.train_diffusion import train
    path, _ = training_data
    c = Config(latent_dim=16, ff_size=32, num_layers=1, past_frames=3,
               future_frames=6, overlap=1, style_min=6, style_max=12,
               diffusion_steps=2, batch_size=4, epochs=2, foot_weight=0.)
    uninterrupted = train(path, tmp_path/'whole', c, preview_every=0)
    partial = train(path, tmp_path/'chunks', c, preview_every=0, epochs_per_invocation=1)
    saved = torch.load(partial, weights_only=False)
    assert saved['epoch'] == 0 and saved['config']['epochs'] == 2
    resumed = train(path, tmp_path/'chunks', c, preview_every=0, resume=partial, epochs_per_invocation=1)
    a,b = [torch.load(p, weights_only=False) for p in (uninterrupted,resumed)]
    assert a['step'] == b['step'] and a['epoch'] == b['epoch'] == 1
    for key in a['model']:
        torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
    torch.testing.assert_close(a['torch_rng'],b['torch_rng'],rtol=0,atol=0)
