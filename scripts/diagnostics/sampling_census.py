"""Count frozen training windows without loading motion arrays or training a model."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def census(style, manifest, partition):
    entries = {e['path']: e for e in manifest['entries']}
    if len(entries) != len(manifest['entries']):
        raise ValueError('Duplicate AMASS manifest entries')
    train = partition['splits']['train']
    if len(set(train)) != len(train):
        raise ValueError('Duplicate AMASS training membership')
    for split, members in partition['splits'].items():
        if split != 'train' and set(train).intersection(members):
            raise ValueError('AMASS split leakage')
    config = style['config']
    frames = config['past_frames'] + config['future_frames']
    minimum = max(frames, config['style_min'])
    if manifest['fps'] != config['fps']:
        raise ValueError('Dataset FPS mismatch')
    result = {}
    for name, rows in [('100style', style['splits']['train']),
                       ('amass', [entries[name] for name in train])]:
        usable = [r for r in rows if r['frames'] >= minimum]
        result[name] = dict(clips=len(usable),
            frames=sum(r['frames'] for r in usable),
            hours=sum(r['frames'] for r in usable) / config['fps'] / 3600,
            windows={str(stride): sum((r['frames'] - frames) // stride + 1
                                     for r in usable) for stride in (5, 10)})
    if result['100style']['windows']['5'] != style['sampling']['training_windows']:
        raise ValueError('100STYLE frozen window count differs')
    n, m = (result[k]['windows']['5'] for k in ('100style', 'amass'))
    result['equal_stride5_amass_probability'] = m / (m + n)
    result['scope'] = 'Frozen training splits only; manifest census, not a new geometry audit'
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--style-protocol', required=True)
    p.add_argument('--amass-manifest', required=True)
    p.add_argument('--amass-protocol', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    paths = {k: getattr(a, k) for k in ('style_protocol', 'amass_manifest', 'amass_protocol')}
    data = {k: json.loads(Path(v).read_text()) for k, v in paths.items()}
    if sha(a.amass_manifest) != data['amass_protocol']['cache_manifest_sha256']:
        raise ValueError('AMASS manifest differs from frozen partition')
    result = census(data['style_protocol'], data['amass_manifest'], data['amass_protocol'])
    result['input_sha256'] = {k: sha(v) for k, v in paths.items()}
    Path(a.output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
