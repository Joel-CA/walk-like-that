"""Cosine-schedule DDPM with x0 prediction; eight trained steps (Appendix A.1)."""
import torch
from torch import nn


class GaussianDiffusion(nn.Module):
    def __init__(self, steps=8):
        super().__init__()
        if steps < 2:
            raise ValueError('At least two diffusion steps required')
        t = torch.linspace(0, 1, steps+1, dtype=torch.float64)
        alpha_bar = torch.cos((t+0.008)/1.008 * torch.pi/2).square()
        beta = (1-alpha_bar[1:]/alpha_bar[:-1]).clamp(max=0.999)
        alpha = 1-beta
        cumulative = torch.cumprod(alpha, 0)
        previous = torch.cat((torch.ones(1, dtype=torch.float64), cumulative[:-1]))
        self.steps = steps
        for name, value in dict(cumulative=cumulative,
                posterior_variance=beta*(1-previous)/(1-cumulative),
                coef_x0=beta*previous.sqrt()/(1-cumulative),
                coef_xt=(1-previous)*alpha.sqrt()/(1-cumulative)).items():
            self.register_buffer(name, value.float())

    def _at(self, array, t, x):
        return array[t].reshape(-1, *([1]*(x.ndim-1)))

    def q_sample(self, clean, timesteps, noise=None):
        noise = torch.randn_like(clean) if noise is None else noise
        a = self._at(self.cumulative, timesteps, clean)
        return a.sqrt()*clean + (1-a).sqrt()*noise

    @torch.no_grad()
    def sample(self, model, past, trajectory, latent, style_weight=2., past_weight=-1., noise=None):
        if model.training:
            raise ValueError('Call model.eval() before sampling')
        x = torch.randn(past.shape[0], trajectory.shape[1], past.shape[-1], device=past.device) if noise is None else noise.clone()
        for step in reversed(range(self.steps)):
            t = torch.full((x.shape[0],), step, dtype=torch.long, device=x.device)
            clean = model(x, t, past, trajectory, latent=latent,
                          style_weight=style_weight, past_weight=past_weight)
            x = self.coef_x0[step]*clean + self.coef_xt[step]*x
            if step:
                x = x + self.posterior_variance[step].sqrt()*torch.randn_like(x)
        return x * model.scale
