"""Clip-disjoint classifier manifests and validation; independent of diffusion splits."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset

from .benchmark import digest
from .source_roundtrip import canonical_name
from ..demo import motion_features
from ..utils.experiment import ExperimentLogger


def manifest_hash(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate_acceptance(saved, checkpoint, data_path, data, acceptance):
    """Allow portable dataset filenames only through an explicit, verified receipt."""
    from ..data.reproduction_protocol import content_identity
    protocol = saved.get('classifier_protocol')
    if not protocol or acceptance['status'] != 'frozen_with_limitations':
        raise ValueError('A reviewed classifier acceptance record is required')
    if (digest(checkpoint) != acceptance['checkpoint_sha256'] or
        protocol['manifest_sha256'] != acceptance['classifier_manifest_sha256'] or
        manifest_hash(protocol['manifest']) != protocol['manifest_sha256']):
        raise ValueError('Frozen classifier identity mismatch')
    if (digest(data_path) not in acceptance['dataset_sha256_allowlist'] or
        content_identity(data) != acceptance['dataset_identity']):
        raise ValueError('Frozen classifier dataset identity mismatch')
    if (saved.get('epoch') != acceptance['selected_epoch'] or
        saved.get('test', {}).get('macro_accuracy') != acceptance['test_macro_accuracy']):
        raise ValueError('Frozen classifier selection mismatch')
    validate_manifest(data, protocol['manifest'])


def make_manifest(data, data_sha256, seed=20261023):
    """One validation and one test clip/style; remaining clips train the classifier.

    Every style, including diffusion-unseen styles, must be recognizable by the
    evaluator. No diffusion holdout identity is used to select classifier clips.
    """
    size = round(.25*data['fps'])
    motions = sorted(data['motions'], key=lambda m: canonical_name(m['filename']))
    splits = dict(train=[], validation=[], test=[])
    rng = np.random.default_rng(seed)
    for label, style in enumerate(data['styles']):
        clips = [m for m in motions if m['style_name'] == style and len(m['global_root_positions']) >= size]
        if len(clips) < 3:
            raise ValueError(f'Need at least three usable independent clips for style {style}')
        order = rng.permutation(len(clips))
        for i, index in enumerate(order):
            m = clips[index]
            split = 'validation' if i == 0 else 'test' if i == 1 else 'train'
            splits[split].append(dict(filename=canonical_name(m['filename']), style=style, label=label,
                                      start=0, stop=len(m['global_root_positions'])))
    manifest = dict(version=1, seed=seed, data_sha256=data_sha256, fps=data['fps'],
                    window_frames=size, styles=data['styles'], splits=splits,
                    protocol='whole_clip_disjoint_one_validation_one_test_clip_per_style')
    validate_manifest(data, manifest)
    return manifest


def validate_manifest(data, manifest):
    if manifest['version'] != 1 or manifest['fps'] != data['fps'] or manifest['styles'] != data['styles']:
        raise ValueError('Classifier manifest metadata mismatch')
    size = manifest['window_frames']
    if size != round(.25*data['fps']):
        raise ValueError('Classifier windows must represent 0.25 seconds rounded to frames')
    motions = {canonical_name(m['filename']): m for m in data['motions']}
    if len(motions) != len(data['motions']):
        raise ValueError('Ambiguous canonical filenames')
    used = set()
    if set(manifest['splits']) != {'train', 'validation', 'test'}:
        raise ValueError('Classifier requires train/validation/test partitions')
    for split, rows in manifest['splits'].items():
        labels = set()
        for row in rows:
            name = row['filename']
            if name in used:
                raise ValueError('Classifier clip leakage or duplicate clip')
            used.add(name)
            m = motions[name]
            label = row['label']
            if not 0 <= label < len(data['styles']) or row['style'] != data['styles'][label] or m['style_name'] != row['style'] or m['style'] != label:
                raise ValueError('Classifier label mismatch')
            if row['start'] != 0 or row['stop'] != len(m['global_root_positions']) or row['stop'] < size:
                raise ValueError('Manifest must partition complete usable clips')
            labels.add(label)
        if labels != set(range(len(data['styles']))):
            raise ValueError(f'Every style must occur in classifier {split}')
    eligible = {n for n,m in motions.items() if len(m['global_root_positions']) >= size}
    if used != eligible:
        raise ValueError('Classifier manifest must partition all usable clips')
    return motions


class ClassifierWindows(Dataset):
    def __init__(self, data, manifest, split):
        self.motions = validate_manifest(data, manifest)
        self.parents = data['parent_indices']; self.size = manifest['window_frames']
        self.indices = [(r['filename'], start, r['label']) for r in manifest['splits'][split]
                        for start in range(r['start'], r['stop']-self.size+1, self.size)]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        name, start, label = self.indices[index]
        return motion_features(self.motions[name], self.parents, start, self.size), label


@torch.no_grad()
def score(model, loader, styles, device):
    was_training = model.training; model.eval()
    counts = torch.zeros(len(styles), len(styles), dtype=torch.long)
    loss, total = 0., 0
    try:
        for x,y in loader:
            logits,_ = model(x.to(device)); labels = y.to(device)
            loss += float(torch.nn.functional.cross_entropy(logits, labels, reduction='sum'))
            total += len(y)
            indices = y*len(styles)+logits.argmax(-1).cpu()
            counts += torch.bincount(indices, minlength=len(styles)**2).reshape(len(styles),len(styles))
    finally:
        model.train(was_training)
    if not total or (counts.sum(1) == 0).any():
        raise ValueError('Classifier scoring requires every style')
    accuracy = counts.diag()/counts.sum(1)
    return dict(loss=loss/total, accuracy=float(counts.diag().sum()/total),
                macro_accuracy=float(accuracy.mean()), windows=total,
                per_style={s:float(accuracy[i]) for i,s in enumerate(styles)}, confusion=counts.tolist())


def train_validated(data_path, manifest_path, output, epochs, device, wandb_options, cache_windows=False):
    from .style_accuracy import StyleClassifier
    if epochs < 1:
        raise ValueError('Classifier epochs must be positive')
    manifest = json.loads(Path(manifest_path).read_text())
    if digest(data_path) != manifest['data_sha256']:
        raise ValueError('Classifier dataset checksum mismatch')
    with open(data_path,'rb') as f: data = pickle.load(f)
    validate_manifest(data,manifest)
    output = Path(output)
    if output.exists():
        raise ValueError('Refusing to overwrite a validated classifier checkpoint')
    torch.manual_seed(42)
    datasets = {s:ClassifierWindows(data,manifest,s) for s in manifest['splits']}
    if cache_windows:
        # Materialize identical preprocessing once. Full 100STYLE windows occupy
        # about 2.8 GB float32; preallocation avoids a second full-sized stack.
        for split,ds in list(datasets.items()):
            first,_=ds[0]
            x=torch.empty((len(ds),*first.shape),dtype=first.dtype)
            y=torch.empty(len(ds),dtype=torch.long)
            for i in range(len(ds)):
                value,label=ds[i];x[i]=value;y[i]=label
            datasets[split]=TensorDataset(x,y)
            print(f'Cached classifier {split}: {len(ds)} windows',flush=True)
    loaders = {s:DataLoader(ds,batch_size=128,shuffle=s=='train') for s,ds in datasets.items()}
    from ..data.motion_repr import MotionLayout
    dim = MotionLayout(len(data['parent_indices'])).dim
    model = StyleClassifier(dim,len(data['styles'])).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
    best, step, history = -1., 0, []
    provenance = dict(manifest=manifest,manifest_sha256=manifest_hash(manifest),
                      selection='maximum validation macro accuracy; earliest epoch on ties',
                      seed=42,epochs=epochs,architecture='two_conv1d_128_gelu_meanpool',
                      learning_rate=1e-4,batch_size=128,cache_windows=cache_windows)
    output.parent.mkdir(parents=True,exist_ok=True)
    with ExperimentLogger(wandb_options,output.parent,'classifier-validation',provenance) as logger:
        for epoch in range(epochs):
            model.train()
            for x,y in loaders['train']:
                logits,_ = model(x.to(device))
                loss = torch.nn.functional.cross_entropy(logits,y.to(device))
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite classifier loss')
                optimizer.zero_grad();loss.backward();optimizer.step();step += 1
            validation = score(model,loaders['validation'],data['styles'],device)
            history.append(dict(epoch=epoch+1,validation=validation))
            logger.log({f'validation/{k}':validation[k] for k in ('loss','accuracy','macro_accuracy')},step)
            if validation['macro_accuracy'] > best:
                best = validation['macro_accuracy']
                torch.save(dict(model=model.state_dict(),styles=data['styles'],feature_dim=dim,
                    fps=data['fps'],parents=data['parent_indices'],joint_names=data['joint_names'],
                    classifier_protocol=provenance,epoch=epoch+1,validation=validation,wandb=logger.metadata),output)
            print(f'Classifier epoch {epoch+1}: validation macro accuracy {validation["macro_accuracy"]:.4f}',flush=True)
        saved = torch.load(output,map_location=device,weights_only=False)
        model.load_state_dict(saved['model'])
        # Test labels are scored once, after model selection is complete.
        test = score(model,loaders['test'],data['styles'],device)
        saved['test'] = test;torch.save(saved,output)
        result = dict(selected_epoch=saved['epoch'],validation=saved['validation'],test=test,
                      history=history,manifest_sha256=manifest_hash(manifest),
                      checkpoint_sha256=digest(output),status='measured_not_automatically_accepted_for_model_selection')
        output.with_suffix('.validation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        logger.log({f'test/{k}':test[k] for k in ('loss','accuracy','macro_accuracy')},step)
        logger.checkpoint(output,step)
    return model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--seed',type=int,default=20261023)
    args=p.parse_args()
    with open(args.data,'rb') as f:data=pickle.load(f)
    manifest=make_manifest(data,digest(args.data),args.seed)
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:f.write(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(manifest_sha256=manifest_hash(manifest),clips={s:len(r) for s,r in manifest['splits'].items()})))


if __name__=='__main__':main()
