import argparse
import time
from pathlib import Path
import numpy as np
import torch
from .tracking_env import TrackingEnv
from .tracking_policy import TrackingPolicy, ppo_update
from ..utils.experiment import ExperimentLogger, add_wandb_arguments, pop_wandb_options


def train(motions, output='runs/tracker.pt', iterations=1000, num_envs=8, steps=32, seed=42, wandb_options=None):
    torch.manual_seed(seed)
    envs = [TrackingEnv(motions, seed+i) for i in range(num_envs)]
    policy = TrackingPolicy(envs[0].observation_dim, envs[0].action_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    observation = torch.from_numpy(np.stack([e.reset() for e in envs]))
    episode_returns, episode_lengths = np.zeros(num_envs), np.zeros(num_envs, dtype=int)
    config = dict(motions=str(motions), iterations=iterations, num_envs=num_envs, steps=steps, seed=seed,
                  observation_dim=envs[0].observation_dim, action_dim=envs[0].action_dim,
                  learning_rate=1e-4, gamma=.99, gae_lambda=.99, clip_ratio=.2,
                  entropy_coefficient=.005, update_epochs=5, mini_batches=4)
    with ExperimentLogger(wandb_options, Path(output).parent, 'tracker', config) as experiment:
        for iteration in range(iterations):
            observations, actions, logs, values, rewards, dones = [], [], [], [], [], []
            reward_terms, completed_returns, completed_lengths = {}, [], []
            iteration_start = time.perf_counter()
            for _ in range(steps):
                with torch.no_grad():
                    action, log, value = policy.act(observation)
                outcomes = [e.step(a) for e, a in zip(envs, action.numpy())]
                for i, (_, reward, done, terms) in enumerate(outcomes):
                    episode_returns[i] += reward
                    episode_lengths[i] += 1
                    for name, term_value in terms.items():
                        reward_terms[name] = reward_terms.get(name, 0.)+term_value
                    if done:
                        completed_returns.append(episode_returns[i])
                        completed_lengths.append(episode_lengths[i])
                        episode_returns[i], episode_lengths[i] = 0., 0
                observations.append(observation)
                actions.append(action)
                logs.append(log)
                values.append(value)
                rewards.append(torch.tensor([o[1] for o in outcomes], dtype=torch.float32))
                dones.append(torch.tensor([o[2] for o in outcomes], dtype=torch.float32))
                observation = torch.from_numpy(np.stack([e.reset() if o[2] else o[0] for e, o in zip(envs, outcomes)]))
            with torch.no_grad():
                last_value = policy.value(observation)
            stats = ppo_update(policy, optimizer, *[torch.stack(x) for x in (observations, actions, logs, values, rewards, dones)], last_value)
            env_steps = (iteration+1)*steps*num_envs
            if experiment.should_log(iteration+1) or iteration == iterations-1:
                metrics = {'ppo/iteration': iteration+1, 'ppo/loss': stats['loss'], 'ppo/kl': stats['kl'],
                           'ppo/learning_rate': optimizer.param_groups[0]['lr'],
                           'rollout/mean_reward': float(torch.stack(rewards).mean()),
                           'rollout/termination_rate': float(torch.stack(dones).mean()),
                           'rollout/steps_per_second': steps*num_envs/max(time.perf_counter()-iteration_start, 1e-9),
                           **{f'reward/{name}': value/(steps*num_envs) for name, value in reward_terms.items()}}
                if completed_returns:
                    metrics.update({'episode/return': float(np.mean(completed_returns)),
                                    'episode/length': float(np.mean(completed_lengths))})
                experiment.log(metrics, env_steps)
            print(f'Iteration {iteration+1}: reward={torch.stack(rewards).mean():.3f} loss={stats["loss"]:.3f} KL={stats["kl"]:.4f}')
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(policy=policy.state_dict(), optimizer=optimizer.state_dict(), iteration=iteration,
                            observation_dim=envs[0].observation_dim, action_dim=envs[0].action_dim,
                            wandb=experiment.metadata, env_steps=env_steps,
                            parents=envs[0].parents, joint_names=envs[0].names, offsets=envs[0].offsets), output)
            experiment.checkpoint(output, env_steps)
    return policy


def main():
    parser = argparse.ArgumentParser(description='Train the MuJoCo baseline tracker with PPO')
    parser.add_argument('--motions', required=True)
    parser.add_argument('--output', default='runs/tracker.pt')
    parser.add_argument('--iterations', type=int, default=1000)
    parser.add_argument('--num-envs', type=int, default=8)
    parser.add_argument('--steps', type=int, default=32)
    add_wandb_arguments(parser)
    args = vars(parser.parse_args())
    args['wandb_options'] = pop_wandb_options(args)
    train(**args)


if __name__ == '__main__':
    main()
