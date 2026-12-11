import argparse
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from .fid import frechet_distance
from .foot_sliding import foot_sliding_stats, summarize_foot_sliding
from .trajectory_error import trajectory_error
from .style_accuracy import StyleClassifier, training_windows, generated_windows
from ..data.motion_repr import MotionLayout, heading


@torch.no_grad()
def evaluate(data, generated, classifier, require_validated_classifier=False, classifier_acceptance=None):
    saved = torch.load(classifier, map_location='cpu', weights_only=False)
    model = StyleClassifier(saved['feature_dim'], len(saved['styles']))
    model.load_state_dict(saved['model'])
    model.eval()
    with open(data, 'rb') as handle:
        dataset = pickle.load(handle)
    if (dataset['styles'] != saved['styles'] or dataset['joint_names'] != saved['joint_names'] or
        dataset['parent_indices'] != saved['parents'] or dataset['fps'] != saved['fps']):
        raise ValueError('Classifier metadata differs from evaluation data')
    classifier_protocol = saved.get('classifier_protocol')
    acceptance = None
    if classifier_acceptance:
        from .classifier_validation import validate_acceptance
        acceptance = json.loads(Path(classifier_acceptance).read_text())
        validate_acceptance(saved, classifier, data, dataset, acceptance)
    if require_validated_classifier and not classifier_protocol:
        raise ValueError('A classifier with a disjoint validation protocol is required')
    if classifier_protocol:
        from .classifier_validation import ClassifierWindows, manifest_hash
        from .benchmark import digest
        manifest = classifier_protocol['manifest']
        if (manifest_hash(manifest) != classifier_protocol['manifest_sha256'] or
            (digest(data) != manifest['data_sha256'] and acceptance is None)):
            raise ValueError('Classifier validation provenance mismatch')
        from torch.utils.data import DataLoader
        loader = DataLoader(ClassifierWindows(dataset, manifest, 'test'), batch_size=256)
        features, labels = [], []
        for x,y in loader:
            features.append(model(x)[1]); labels.append(y)
        real_features = torch.cat(features).numpy(); real_y = torch.cat(labels)
    else:
        real_x, real_y = training_windows(dataset)
        # Legacy compatibility; not a validated reproduction evaluation.
        real_features = torch.cat([model(batch)[1] for batch in real_x.split(256)]).numpy()
    per_style = {}
    for path in sorted(Path(generated).glob('*.npz')):
        with np.load(path) as motion:
            name = str(motion['style_name'])
            if name not in saved['styles']:
                continue
            if motion['joint_names'].tolist() != saved['joint_names'] or float(motion['fps']) != saved['fps']:
                raise ValueError(f'Generated skeleton or FPS differs: {path}')
            layout = MotionLayout(len(motion['parents']))
            features = motion['features']
            yaw = heading(layout.split(torch.from_numpy(features))[1]).numpy()
            positions = features[:, layout.positions].reshape(len(features), -1, 3)
            feet = [i for i, name_ in enumerate(motion['joint_names']) if any(k in name_.lower() for k in ('ankle', 'foot'))]
            logits, latent = model(generated_windows(features, layout, round(.25*saved['fps'])))
            label = saved['styles'].index(name)
            item = per_style.setdefault(name, dict(features=[], correct=0, windows=0, metrics=[], contacts=[]))
            item['features'].append(latent.numpy())
            item['correct'] += int((logits.argmax(-1) == label).sum())
            item['windows'] += len(logits)
            item['contacts'].append(foot_sliding_stats(positions, feet))
            metrics = trajectory_error(features[:, :3], yaw, motion['desired'])
            for key in ('conditioned', 'command_trajectory'):
                if key in motion:
                    metrics.update({key+'/'+k:v for k,v in trajectory_error(features[:, :3], yaw, motion[key]).items()})
            item['metrics'].append(metrics)
    if not per_style:
        raise ValueError('No generated single-style clips to evaluate')
    report = {}
    for name, item in per_style.items():
        label = saved['styles'].index(name)
        contact = summarize_foot_sliding(item['contacts'])
        keys = set.intersection(*(set(m) for m in item['metrics']))
        report[name] = dict(fid=frechet_distance(real_features[real_y.numpy() == label], np.concatenate(item['features'])),
                            style_accuracy=item['correct']/item['windows'],
                            foot_sliding_cm=contact['foot_sliding_cm'], foot_contact=contact,
                            trajectory_clips={'total':len(item['metrics']), **{
                                key:sum(key+'/position_error_cm' in m for m in item['metrics'])
                                for key in ('conditioned','command_trajectory')}},
                            **{key: float(np.mean([m[key] for m in item['metrics']])) for key in sorted(keys)})
    scalar_keys = {'fid', 'style_accuracy', 'position_error_cm', 'yaw_error_deg'}
    for key in ('conditioned','command_trajectory'):
        for metric in ('position_error_cm','yaw_error_deg'):
            if all(key+'/'+metric in r for r in report.values()): scalar_keys.add(key+'/'+metric)
    means = {key: float(np.mean([r[key] for r in report.values()])) for key in sorted(scalar_keys)}
    defined = sum(r['foot_sliding_cm'] is not None for r in report.values())
    # A partial set of styles is not a full macro score. Keep per-style scores
    # and coverage available instead of silently dropping undefined styles.
    means['foot_sliding_cm'] = (float(np.mean([r['foot_sliding_cm'] for r in report.values()]))
                                if defined == len(report) else None)
    return dict(per_style=report, mean=means, protocol=dict(
        version=3, foot_sliding_units='cm/contact-frame',
        foot_points='ankle/foot joint centres; heel geometry has not been supplied',
        contact_rule='z < 0.01 m at the second frame of each transition',
        sliding_aggregation='pooled contact transitions per style, then equal-weight macro over all evaluated styles',
        sliding_styles_defined=defined, sliding_styles_total=len(report),
        trajectory_target='unprefixed: desired feedback state; conditioned/: latest-call unblended condition; command_trajectory/: original unbounded joystick path',
        classifier_validation=('clip-disjoint validation selection, separate test clips for real FID features; inspect classifier scores before acceptance'
                               if classifier_protocol else 'not established; legacy classifier has no held-out validation manifest'),
        classifier_manifest_sha256=classifier_protocol['manifest_sha256'] if classifier_protocol else None,
        classifier_acceptance=acceptance))


def main():
    parser = argparse.ArgumentParser(description='Per-style FID, accuracy, sliding and trajectory errors')
    parser.add_argument('--data', required=True)
    parser.add_argument('--generated', required=True)
    parser.add_argument('--classifier', required=True)
    parser.add_argument('--require-validated-classifier', action='store_true')
    parser.add_argument('--classifier-acceptance', help='Frozen evaluator identity, limitations and verified dataset aliases')
    args = parser.parse_args()
    print(json.dumps(evaluate(**vars(args)), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
