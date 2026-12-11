"""Preview a trained tracker in the MuJoCo viewer against offline references."""
import argparse
import time
import torch
from .tracking_env import TrackingEnv
from .tracking_policy import TrackingPolicy


def main():
    import mujoco.viewer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motions', required=True)
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    env = TrackingEnv(args.motions)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if saved['joint_names'] != env.names or saved['parents'] != env.parents:
        raise ValueError('Policy and reference skeleton differ')
    policy = TrackingPolicy(saved['observation_dim'], saved['action_dim'])
    policy.load_state_dict(saved['policy'])
    policy.eval()
    observation = env.reset()
    with mujoco.viewer.launch_passive(env.model, env.sim) as viewer:
        while viewer.is_running():
            start = time.monotonic()
            with torch.no_grad():
                action = policy.actor(torch.from_numpy(observation)[None])[0].numpy()
            observation, _, done, _ = env.step(action)
            if done:
                observation = env.reset()
            viewer.sync()
            remaining = 1/env.fps-(time.monotonic()-start)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == '__main__':
    main()
