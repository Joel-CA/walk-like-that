"""0.25 s classifier for style accuracy and per-style FID feature extraction."""
import argparse
import pickle
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from ..demo import motion_features
from ..data.motion_repr import MotionLayout, transform_motion, heading
from ..utils.experiment import ExperimentLogger, add_wandb_arguments, pop_wandb_options


class StyleClassifier(nn.Module):
    def __init__(self, feature_dim, styles):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(feature_dim, 128, 3, padding=1), nn.GELU(),
                                      nn.Conv1d(128, 128, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool1d(1))
        self.head = nn.Linear(128, styles)

    def forward(self, motion):
        features = self.features(motion.transpose(1, 2)).squeeze(-1)
        return self.head(features), features


def training_windows(data):
    windows, labels = [], []
    size = round(.25*data['fps'])
    for m in data['motions']:
        for start in range(0, len(m['global_root_positions'])-size+1, size):
            windows.append(motion_features(m, data['parent_indices'], start, size))
            labels.append(m['style'])
    return torch.stack(windows), torch.tensor(labels)


def generated_windows(features, layout, size):
    windows = []
    for start in range(0, len(features)-size+1, size):
        window = torch.as_tensor(features[start:start+size])
        origin = window[0, :3].clone()
        origin[2] = 0
        windows.append(transform_motion(window, layout, origin, heading(layout.split(window[0])[1]), inverse=True))
    if not windows:
        raise ValueError('Generated motion shorter than classifier window')
    return torch.stack(windows)


def train(data, output='runs/classifier.pt', epochs=20, device='cpu', wandb_options=None, manifest=None, cache_windows=False):
    if manifest:
        from .classifier_validation import train_validated
        return train_validated(data, manifest, output, epochs, device, wandb_options, cache_windows)
    if cache_windows:
        raise ValueError('cache_windows requires a validation manifest')
    torch.manual_seed(42)
    with open(data, 'rb') as handle:
        dataset = pickle.load(handle)
    x, y = training_windows(dataset)
    model = StyleClassifier(x.shape[-1], len(dataset['styles'])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loader = DataLoader(TensorDataset(x, y), batch_size=128, shuffle=True)
    config = dict(data=str(data), epochs=epochs, device=device, seed=42, learning_rate=1e-4,
                  batch_size=128, windows=len(x), feature_dim=x.shape[-1], styles=dataset['styles'],
                  fps=dataset['fps'], window_frames=x.shape[1])
    step = 0
    with ExperimentLogger(wandb_options, Path(output).parent, 'classifier', config) as experiment:
        for epoch in range(epochs):
            correct, total, loss_total = 0, 0, 0.
            epoch_start = time.perf_counter()
            for motion, label in loader:
                motion, label = motion.to(device), label.to(device)
                logits, _ = model(motion)
                loss = nn.functional.cross_entropy(logits, label)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1
                correct += int((logits.argmax(-1) == label).sum())
                total += len(label)
                loss_total += float(loss.detach())*len(label)
                if experiment.should_log(step):
                    experiment.log({'train/loss': float(loss.detach()),
                                    'train/learning_rate': optimizer.param_groups[0]['lr']}, step)
            experiment.log({'epoch/index': epoch+1, 'epoch/loss': loss_total/total,
                            'epoch/training_accuracy': correct/total,
                            'epoch/seconds': time.perf_counter()-epoch_start}, step)
            print(f'Epoch {epoch+1}: training accuracy {correct/total:.3f}')
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=model.state_dict(), styles=dataset['styles'], feature_dim=x.shape[-1],
                        fps=dataset['fps'], parents=dataset['parent_indices'], joint_names=dataset['joint_names'],
                        wandb=experiment.metadata), output)
        experiment.checkpoint(output, step)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', default='runs/classifier.pt')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--manifest', help='Use a fixed clip-disjoint train/validation/test classifier manifest')
    parser.add_argument('--cache-windows', action='store_true', help='Cache validated classifier windows in host RAM')
    add_wandb_arguments(parser)
    args = vars(parser.parse_args())
    args['wandb_options'] = pop_wandb_options(args)
    train(**args)


if __name__ == '__main__':
    main()
