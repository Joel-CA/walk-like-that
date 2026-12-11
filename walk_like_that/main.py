"""CLI dispatch for preprocessing, training, generation, tracking and evaluation."""
import argparse
import importlib
import sys


def main():
    commands = {'import-reference': 'data.external_reference', 'preprocess': 'data.preprocess_100style', 'train': 'train_diffusion',
                'generate': 'demo', 'interactive': 'inference.interactive', 'generate-dataset': 'inference.generate_dataset',
                'train-tracker': 'rl.train_tracker', 'train-classifier': 'evaluation.style_accuracy',
                'evaluate': 'evaluation.evaluate'}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=commands)
    args = parser.parse_args(sys.argv[1:2])
    remaining = sys.argv[2:]
    sys.argv = [f'{sys.argv[0]} {args.command}', *remaining]
    importlib.import_module(f'walk_like_that.{commands[args.command]}').main()


if __name__ == '__main__':
    main()
