import torch

from walk_like_that.config import Config
from walk_like_that.models.diffusion_model import MotionModel
from walk_like_that.models.gaussian_diffusion import GaussianDiffusion
from walk_like_that.data.motion_repr import pack
from walk_like_that.inference.rollout import rollout
from walk_like_that.evaluation.style_history_replay import RecordingDiffusion, replay, verify_trace


def test_paired_replay_changes_only_history_and_preserves_rng():
    class Sampler:
        def sample(self, model, past, trajectory, latent, *args):
            return torch.randn(1, 4, 3)+past.mean()+trajectory.mean()+latent.mean()
    torch.manual_seed(42)
    sampler = Sampler(); recorder = RecordingDiffusion(sampler)
    past = torch.zeros(1, 2, 3); trajectory = torch.ones(1, 4, 4); latent = torch.ones(1, 5)
    actual = recorder.sample(None, past, trajectory, latent)
    state = torch.get_rng_state().clone()
    assert torch.equal(replay(None, sampler, recorder.calls[0], past, latent), actual)
    changed = replay(None, sampler, recorder.calls[0], past+2, latent)
    torch.testing.assert_close(changed, actual+2)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(past, recorder.calls[0]['history'])


def test_trace_is_transparent_and_reconstructs_moving_frame_overlap():
    torch.set_num_threads(2)
    torch.manual_seed(11)
    c = Config(latent_dim=16, ff_size=32, num_layers=1, num_heads=2, dropout=0.,
               past_frames=3, future_frames=6, overlap=2, diffusion_steps=3)
    model = MotionModel(3, c).eval(); diffusion = GaussianDiffusion(c.diffusion_steps)
    roots = torch.tensor([[1., 2., 1.], [1.1, 2., 1.], [1.2, 2., 1.]])
    r = torch.eye(3).repeat(3, 1, 1)
    seed = pack(roots, r, r[:, None].repeat(1, 2, 1, 1),
                roots[:, None].repeat(1, 3, 1), r[:, None].repeat(1, 3, 1, 1))
    latent = torch.nn.functional.normalize(torch.ones(1, 16), dim=-1)
    commands = torch.tensor([.8, .1, .2]).repeat(11, 1)
    recorder = RecordingDiffusion(diffusion)
    torch.manual_seed(9)
    traced = rollout(model, recorder, seed, seed, commands, latent_schedule=lambda _:latent)
    torch.manual_seed(9)
    original = rollout(model, diffusion, seed, seed, commands, latent_schedule=lambda _:latent)
    assert all(torch.equal(traced[k], original[k]) for k in traced)
    checks, _ = verify_trace(model, traced, recorder.calls)
    assert len(checks) == 3 and max(r['committed_error'] for r in checks) == 0
    for record in recorder.calls:
        assert torch.equal(replay(model, diffusion, record, record['history'], record['latent']), record['prediction'])
