"""Gaussian actor/critic and clipped PPO with GAE (Appendix A.2)."""
import torch
from torch import nn
from torch.distributions import Normal


class TrackingPolicy(nn.Module):
    def __init__(self, observation_dim, action_dim):
        super().__init__()
        def mlp(out):
            return nn.Sequential(nn.Linear(observation_dim, 512), nn.ELU(), nn.Linear(512, 256),
                                 nn.ELU(), nn.Linear(256, out))
        self.actor, self.critic = mlp(action_dim), mlp(1)
        self.log_std = nn.Parameter(torch.full((action_dim,), -.5))

    def distribution(self, observations):
        return Normal(self.actor(observations), self.log_std.clamp(-5, 2).exp())

    def value(self, observations):
        return self.critic(observations).squeeze(-1)

    def act(self, observations):
        distribution = self.distribution(observations)
        actions = distribution.sample()
        return actions, distribution.log_prob(actions).sum(-1), self.value(observations)


def generalized_advantage(rewards, values, dones, last_value, gamma=.99, lam=.99):
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        following = last_value if t == len(rewards)-1 else values[t+1]
        live = 1-dones[t]
        delta = rewards[t] + gamma*following*live - values[t]
        carry = delta + gamma*lam*live*carry
        advantages[t] = carry
    return advantages, advantages+values


def ppo_update(policy, optimizer, observations, actions, log_probs, values, rewards, dones, last_value,
               epochs=5, mini_batches=4):
    advantages, returns = generalized_advantage(rewards, values, dones, last_value)
    flat = lambda x: x.reshape(-1, *x.shape[2:])
    obs, actions = flat(observations), flat(actions)
    old_log = log_probs.flatten()
    advantages, returns = advantages.flatten(), returns.flatten()
    advantages = (advantages-advantages.mean())/advantages.std(unbiased=False).clamp(min=1e-8)
    stats = []
    for _ in range(epochs):
        for indices in torch.randperm(len(obs), device=obs.device).chunk(min(mini_batches, len(obs))):
            dist = policy.distribution(obs[indices])
            new_log = dist.log_prob(actions[indices]).sum(-1)
            ratio = (new_log-old_log[indices]).exp()
            surrogate = torch.minimum(ratio*advantages[indices], ratio.clamp(.8, 1.2)*advantages[indices])
            value_loss = (policy.value(obs[indices])-returns[indices]).square().mean()
            loss = -surrogate.mean()+value_loss-.005*dist.entropy().sum(-1).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite PPO objective')
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.)
            optimizer.step()
            kl = ((ratio-1)-(new_log-old_log[indices])).mean().detach()
            stats.append((float(loss.detach()), float(kl)))
    kl = sum(s[1] for s in stats)/len(stats)
    for group in optimizer.param_groups:
        if kl > .02:
            group['lr'] = max(1e-5, group['lr']/1.5)
        elif kl < .005:
            group['lr'] = min(1e-3, group['lr']*1.5)
    return dict(loss=sum(s[0] for s in stats)/len(stats), kl=kl)
