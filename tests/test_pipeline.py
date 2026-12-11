from pathlib import Path
import pickle
import shutil
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from walk_like_that.config.default import Config
from walk_like_that.data.bvh_parser import parse_bvh, bvh_to_joint_data
from walk_like_that.data.motion_repr import MotionLayout, encode_motion, transform_motion, yaw_matrix, heading, forward_kinematics
from walk_like_that.utils.rotation import quat_to_rotmat, rotmat_to_6d, rot6d_to_rotmat
from walk_like_that.data.preprocess_100style import preprocess_100style
from walk_like_that.data.dataset import MotionDataset, collate_motion
from walk_like_that.models.diffusion_model import MotionModel
from walk_like_that.models.gaussian_diffusion import GaussianDiffusion
from walk_like_that.models.attention import attention_bias
from walk_like_that.models.losses import motion_loss
from walk_like_that.inference.style_interpolation import slerp
from walk_like_that.inference.velocity_correction import VelocityCorrection
from walk_like_that.inference.rollout import rollout, blend
from walk_like_that.evaluation.fid import frechet_distance
from walk_like_that.rl.tracking_policy import generalized_advantage

EXAMPLE = Path(__file__).parents[1]/'external/CAMDM/Unity/Assets/Resources/example.bvh'


@pytest.fixture(scope='session', autouse=True)
def threads():
    torch.set_num_threads(2)


@pytest.fixture
def tiny_config():
    return Config(latent_dim=32, ff_size=64, num_layers=1, num_heads=4,
                  dropout=0., past_frames=3, future_frames=6, overlap=1,
                  style_min=6, style_max=12, diffusion_steps=3, batch_size=2, epochs=1)


@pytest.fixture
def processed(tmp_path):
    source = tmp_path/'bvh'
    source.mkdir()
    shutil.copy(EXAMPLE, source/'Normal_FW.bvh')
    shutil.copy(EXAMPLE, source/'Aeroplane_BW.bvh')
    output = tmp_path/'data.pkl'
    preprocess_100style(source, output, holdout_styles=['Aeroplane'])
    return output


def test_rotation_round_trip_and_fk_gradient():
    q = torch.tensor(Rotation.random(12, random_state=5).as_quat()[:, [3, 0, 1, 2]], dtype=torch.float64)
    matrix = quat_to_rotmat(q)
    torch.testing.assert_close(rot6d_to_rotmat(rotmat_to_6d(matrix)), matrix)
    local = matrix[:3].clone().requires_grad_()
    position, rotations = forward_kinematics(local, torch.zeros(3, dtype=torch.float64),
                                             torch.ones(3, 3, dtype=torch.float64), [-1, 0, 1])
    (position.square().sum()+rotations.square().sum()).backward()
    assert torch.isfinite(local.grad).all()


def test_bvh_channels_resample_and_coordinates():
    parsed = parse_bvh(EXAMPLE)
    data = bvh_to_joint_data(parsed, target_fps=30)
    assert len(data['parent_indices']) == len(parsed.joints)
    indices = [i for i, channel in enumerate(parsed.joints[0].channels) if 'rotation' in channel]
    order = ''.join(parsed.joints[0].channels[i][0] for i in indices)
    expected = Rotation.from_euler(order, parsed.channel_data[0, indices], degrees=True).as_matrix()
    basis = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    actual = quat_to_rotmat(torch.tensor(data['local_joint_rotations'][0, 0])).numpy()
    np.testing.assert_allclose(actual, basis @ expected @ basis.T, atol=1e-6)
    np.testing.assert_allclose(data['global_root_positions'][0], basis @ parsed.root_positions[0]*.01, atol=1e-6)


def test_heading_invariance_and_world_roundtrip():
    parsed = bvh_to_joint_data(parse_bvh(EXAMPLE))
    local = quat_to_rotmat(torch.from_numpy(parsed['local_joint_rotations'][:12]))
    root = torch.from_numpy(parsed['global_root_positions'][:12])
    offsets = torch.from_numpy(parsed['offsets'])
    parents = parsed['parent_indices']
    encoded = encode_motion(local, root, offsets, parents, 4)
    rotate = yaw_matrix(torch.tensor(.7))
    moved = local.clone()
    moved[:, 0] = rotate @ local[:, 0]
    shifted = (rotate @ root.unsqueeze(-1)).squeeze(-1)+torch.tensor([3., -2., 0.])
    torch.testing.assert_close(encode_motion(moved, shifted, offsets, parents, 4), encoded, atol=2e-5, rtol=2e-5)
    layout = MotionLayout(len(parents))
    world = transform_motion(encoded, layout, torch.tensor([4., 2., 0.]), torch.tensor(.8))
    torch.testing.assert_close(transform_motion(world, layout, torch.tensor([4., 2., 0.]), torch.tensor(.8), True), encoded, atol=2e-5, rtol=2e-5)


def test_dual_sampling_masks_and_unseen_split(processed, tiny_config):
    ds = MotionDataset(processed, tiny_config)
    assert {m['style_name'] for m in ds.motions} == {'Normal'}
    assert ds.data['test_motions'][0]['style_name'] == 'Aeroplane'
    batch = collate_motion([ds[0], ds[3]])
    model = MotionModel(len(ds.parents), tiny_config).eval()
    with torch.no_grad():
        latent = model.encode_style(batch['style'], batch['style_mask'])
        altered = batch['style'].clone()
        altered[batch['style_mask']] = 1000.
        torch.testing.assert_close(model.encode_style(altered, batch['style_mask']), latent)
        torch.testing.assert_close(latent.norm(dim=-1), torch.ones(2))


def test_joint_training_backward_and_sampling(processed, tiny_config):
    ds = MotionDataset(processed, tiny_config)
    batch = collate_motion([ds[0], ds[1]])
    model = MotionModel(len(ds.parents), tiny_config)
    diffusion = GaussianDiffusion(tiny_config.diffusion_steps)
    times = torch.tensor([0, 2])
    noise = torch.randn_like(batch['future'])
    noisy = diffusion.q_sample(batch['future'], times, noise)
    torch.testing.assert_close(noisy, diffusion.cumulative[times, None, None].sqrt()*batch['future'] + (1-diffusion.cumulative[times, None, None]).sqrt()*noise)
    pred = model(noisy, times, batch['past'], batch['trajectory'], batch['style'], batch['style_mask'])
    losses = motion_loss(pred, batch['future'], ds.layout, batch['offsets'], ds.parents, tiny_config)
    losses['loss'].backward()
    assert model.style_encoder.register.grad is not None
    assert torch.isfinite(model.style_encoder.register.grad).all()
    assert model.future.weight.grad.abs().sum() > 0
    model.eval()
    latent = model.encode_style(batch['style'], batch['style_mask'])
    sampled = diffusion.sample(model, batch['past'], batch['trajectory'], latent)
    assert sampled.shape == batch['future'].shape
    assert torch.isfinite(sampled).all()


def test_bias_columns_slerp_feedback_and_fid():
    bias = attention_bias(10, 1, 4, 8, 2., -1.)
    assert (bias[:, 1] == 2).all() and (bias[:, 4:8] == -1).all()
    assert (bias[:, 8:] == 0).all()
    a = torch.tensor([[1., 0., 0.]])
    b = -a
    torch.testing.assert_close(slerp(a, b, 1.), b)
    torch.testing.assert_close(slerp(a, b, .5).norm(dim=-1), torch.ones(1))
    controller = VelocityCorrection(torch.tensor([5., 0.]), torch.tensor(3.14))
    controller.observe(torch.zeros(2), torch.tensor(-3.14))
    assert controller.position.norm() <= .50001
    assert abs(controller.errors[-1]) < .01
    corrected = controller.correct(torch.zeros(3), torch.zeros(2), torch.zeros(()))
    assert corrected[0] > 0
    x = np.random.default_rng(42).normal(size=(100, 8))
    assert frechet_distance(x, x) < 1e-8
    assert frechet_distance(x, x+1.) > 7.99


def test_overlap_rollout_checkpoint_and_physics(processed, tiny_config, tmp_path):
    from walk_like_that.train_diffusion import train, load_checkpoint
    from walk_like_that.demo import motion_features, save_rollout
    from walk_like_that.rl.tracking_env import TrackingEnv
    from walk_like_that.rl.train_tracker import train as train_tracker
    ckpt = train(processed, tmp_path/'diffusion', tiny_config, max_steps=1)
    model, diffusion, saved = load_checkpoint(ckpt)
    with open(processed, 'rb') as handle:
        data = pickle.load(handle)
    motion = data['train_motions'][0]
    seed = motion_features(motion, saved['parents'], length=3, anchor=2)
    reference = motion_features(motion, saved['parents'], length=12)
    commands = torch.tensor([[.5, 0., .1]]).repeat(13, 1)
    generated = rollout(model, diffusion, seed, reference, commands)
    assert generated['features'].shape == (13, model.layout.dim)
    assert torch.isfinite(generated['features']).all()
    # Physics checks use real kinematics: an untrained generator is not a valid reference.
    real = motion_features(motion, saved['parents'], length=50)
    result = dict(features=real, commands=torch.zeros(50, 3), desired=torch.zeros(50, 3))
    save_rollout(tmp_path/'refs/a.npz', result, saved, motion['style_name'], motion['offsets'])
    env = TrackingEnv(tmp_path/'refs')
    qpos = env._qpos(real[10].numpy())
    env.sim.qpos[:] = qpos
    import mujoco
    mujoco.mj_forward(env.model, env.sim)
    expected = model.layout.split(real[10])[3].numpy()
    np.testing.assert_allclose(env.sim.xpos[env.body_ids], expected, atol=2e-5)
    observation, reward, done, terms = env.step(np.zeros(env.action_dim))
    assert np.isfinite(observation).all() and np.isfinite(reward)
    policy = train_tracker(tmp_path/'refs', str(tmp_path/'tracker.pt'), iterations=1, num_envs=2, steps=4)
    assert (tmp_path/'tracker.pt').exists()


def test_gae_stops_at_terminal():
    rewards = torch.tensor([[1.], [2.], [3.]])
    values = torch.zeros_like(rewards)
    dones = torch.tensor([[0.], [1.], [0.]])
    advantages, returns = generalized_advantage(rewards, values, dones, torch.tensor([10.]), gamma=1., lam=1.)
    torch.testing.assert_close(advantages, torch.tensor([[3.], [2.], [13.]]))


def test_classifier_and_per_style_evaluation(processed, tmp_path):
    from walk_like_that.evaluation.style_accuracy import StyleClassifier, training_windows
    from walk_like_that.evaluation.evaluate import evaluate
    from walk_like_that.demo import motion_features, save_rollout
    with open(processed, 'rb') as handle:
        data = pickle.load(handle)
    for motion in data['motions']:
        motion['global_root_positions'] = motion['global_root_positions'][:80]
        motion['local_joint_rotations'] = motion['local_joint_rotations'][:80]
    shortened = tmp_path/'short.pkl'
    with open(shortened, 'wb') as handle:
        pickle.dump(data, handle)
    x, y = training_windows(data)
    model = StyleClassifier(x.shape[-1], len(data['styles']))
    optimizer = torch.optim.Adam(model.parameters())
    logits, _ = model(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    optimizer.step()
    checkpoint = tmp_path/'classifier.pt'
    torch.save(dict(model=model.state_dict(), styles=data['styles'], feature_dim=x.shape[-1], fps=data['fps'],
                    parents=data['parent_indices'], joint_names=data['joint_names']), checkpoint)
    metadata = dict(parents=data['parent_indices'], joint_names=data['joint_names'],
                    offsets=data['motions'][0]['offsets'], config={'fps': data['fps']})
    for index, motion in enumerate(data['motions']):
        features = motion_features(motion, data['parent_indices'])
        desired = torch.cat((features[:, :2], heading(MotionLayout(len(data['parent_indices'])).split(features)[1])[:, None]), -1)
        save_rollout(tmp_path/f'generated/{index}.npz', dict(features=features, desired=desired, commands=torch.zeros(len(features), 3)),
                     metadata, motion['style_name'])
    report = evaluate(shortened, tmp_path/'generated', checkpoint)
    assert set(report['per_style']) == set(data['styles'])
    assert np.isfinite(report['mean']['fid'])
    assert report['mean']['position_error_cm'] == 0
    assert report['mean']['yaw_error_deg'] < 1e-5
