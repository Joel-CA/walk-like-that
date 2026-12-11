"""Optional W&B experiment logging shared by all trainers."""
from dataclasses import dataclass
import os
from pathlib import Path


@dataclass
class WandbOptions:
    mode: str = 'disabled'
    project: str | None = None
    entity: str | None = None
    name: str | None = None
    group: str | None = None
    run_id: str | None = None
    log_every: int = 10
    log_checkpoints: bool = False

    def __post_init__(self):
        if self.mode not in {'online', 'offline', 'disabled'}:
            raise ValueError('W&B mode must be online, offline, or disabled')
        if self.log_every < 1:
            raise ValueError('W&B log frequency must be positive')


def add_wandb_arguments(parser):
    group = parser.add_argument_group('Weights & Biases')
    mode = group.add_mutually_exclusive_group()
    mode.add_argument('--wandb', dest='wandb_mode', action='store_const', const='online',
                      help='Enable online W&B logging (run wandb login first)')
    mode.add_argument('--wandb-mode', choices=('online', 'offline', 'disabled'),
                      help='W&B mode; defaults to WANDB_MODE or disabled')
    group.add_argument('--wandb-project', help='W&B project; defaults to WANDB_PROJECT or walk-like-that')
    group.add_argument('--wandb-entity', help='W&B team/user; defaults to WANDB_ENTITY')
    group.add_argument('--wandb-name', help='Display name for this run')
    group.add_argument('--wandb-group', help='W&B group name for organizing runs')
    group.add_argument('--wandb-run-id', help='Online run ID to create or resume')
    group.add_argument('--wandb-log-every', type=int, default=10, help='Log every N training updates (default: 10)')
    group.add_argument('--wandb-log-checkpoints', action='store_true',
                       help='Upload the final checkpoint as a versioned W&B model artifact')


def pop_wandb_options(arguments):
    """Remove logging CLI options before forwarding trainer arguments."""
    values = {name: arguments.pop(f'wandb_{name}') for name in
              ('mode', 'project', 'entity', 'name', 'group', 'run_id', 'log_every', 'log_checkpoints')}
    values['mode'] = values['mode'] or os.environ.get('WANDB_MODE', 'disabled')
    return WandbOptions(**values)


class ExperimentLogger:
    def __init__(self, options, directory, job_type, config, previous=None):
        self.options = options or WandbOptions()
        self.directory = Path(directory)
        self.job_type, self.config = job_type, config
        self.previous = previous or {}
        self.run = None
        self._sdk = None
        self._checkpoint = None

    def __enter__(self):
        if self.options.mode == 'disabled':
            return self
        try:
            import wandb
        except ImportError as error:
            raise RuntimeError('W&B logging requires wandb; install the dependencies in environment.yaml') from error
        self._sdk = wandb
        self.directory.mkdir(parents=True, exist_ok=True)
        online_previous = self.previous if self.previous.get('mode') == 'online' else {}
        run_id = self.options.run_id or (online_previous.get('id') if self.options.mode == 'online' else None)
        self.run = wandb.init(
            project=self.options.project or os.environ.get('WANDB_PROJECT') or self.previous.get('project') or 'walk-like-that',
            entity=self.options.entity or os.environ.get('WANDB_ENTITY') or self.previous.get('entity'),
            name=self.options.name, group=self.options.group, id=run_id, mode=self.options.mode,
            resume='allow' if run_id and self.options.mode == 'online' else None,
            job_type=self.job_type, dir=str(self.directory), config=self.config, allow_val_change=True,
        )
        try:
            # Custom axes keep the optimizer/environment step correct after resume,
            # independently of W&B's own monotonically increasing history index.
            self.run.define_metric('global_step')
            self.run.define_metric('*', step_metric='global_step')
        except BaseException:
            self.run.finish(exit_code=1)
            raise
        return self

    @property
    def metadata(self):
        if self.run is None:
            return self.previous or None
        return dict(id=self.run.id, project=self.run.project, entity=self.run.entity,
                    mode=self.options.mode)

    def should_log(self, step):
        return self.run is not None and (step == 1 or step % self.options.log_every == 0)

    def log(self, metrics, step):
        if self.run is not None:
            self.run.log({**metrics, 'global_step': step})

    def checkpoint(self, path, step):
        self._checkpoint = Path(path)
        if self.run is not None:
            self.run.summary.update({'checkpoint/path': str(path), 'checkpoint/step': step})

    def video(self, key, path, step):
        if self.run is not None:
            self.log({key: self._sdk.Video(str(path), format='gif')}, step)

    def __exit__(self, exc_type, exc_value, traceback):
        if self.run is None:
            return False
        exit_code = 1 if exc_type else 0
        try:
            if exc_type is None and self.options.log_checkpoints and self._checkpoint is not None:
                artifact = self._sdk.Artifact(f'{self.job_type}-{self.run.id}', type='model',
                                              metadata={'global_step': self.run.summary['checkpoint/step']})
                artifact.add_file(str(self._checkpoint))
                self.run.log_artifact(artifact, aliases=['latest'])
        except BaseException:
            exit_code = 1
            raise
        finally:
            self.run.finish(exit_code=exit_code)
        return False
