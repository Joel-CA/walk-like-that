"""Validate the paired reference diagnostics and preserve stratified summaries."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


ARMS = ('control', 'velocity_003')
FIELDS = ('style', 'condition', 'reference_length', 'history', 'command', 'stage')
CHECKPOINTS = (
    '4a090db25759bd4b0680eab44a0fec64da60a951213a4705456a16e3358ce782',
    '52f0eac4938322c5c603390a79ffa84a1a17864e0f60f55b3e7203694dc79188',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    args = parser.parse_args()
    summary = {'arms': {}, 'report_sha256': {}, 'limitations': [
        'Diagnostics use the original epoch-29 pair, not the two replication seeds.',
        'Pose statistics compare to a fixed target-style FW anchor, not phase-aligned ground truth.',
        'High-noise denoising has target information and different guidance from full sampling.',
        'Each style/condition stratum has two target windows and three noise seeds.',
        'Embedding retrieval is not generated-motion classification accuracy.',
    ]}
    expected_cases = expected_manifest = expected_identities = None
    for arm, checkpoint in zip(ARMS, CHECKPOINTS):
        directory = args.review/'results/diagnostics'/arm
        path = directory/'report.json'
        report = json.loads(path.read_text())
        cases = json.loads((directory/'cases.json').read_text())
        progress = json.loads((directory/'progress.json').read_text())
        assert progress == {'completed_cases': 88, 'total_cases': 88}
        assert report['cases'] == 88 and report['rollout_count'] == 1584
        assert len(report['records']) == 4752
        assert report['provenance']['checkpoint_sha256'] == checkpoint
        assert report['provenance']['dataset_sha256'] == report['manifest']['data_sha256']
        assert report['stage_biases'] == {'high_noise': [0., 0.], 'single_block': [2., -1.], 'rollout': [2., -1.]}
        identities = {(r['id'], r['seed'], r['history'], r['command'], r['stage'])
                      for r in report['records']}
        assert len(identities) == 4752
        if expected_cases is None:
            expected_cases, expected_manifest, expected_identities = cases, report['manifest'], identities
        else:
            assert cases == expected_cases and report['manifest'] == expected_manifest
            assert identities == expected_identities
        assert all(np.isfinite(v) for v in report['metrics'].values())
        groups = defaultdict(list)
        for row in report['records']:
            assert all(np.isfinite(row[k]) for k in row['measurements'])
            groups[tuple(row[k] for k in FIELDS)].append(row)
        strata = []
        for key, rows in sorted(groups.items()):
            assert len(rows) == 6
            strata.append({**dict(zip(FIELDS, key)), 'count': len(rows),
                           'metrics': {k: float(np.mean([r[k] for r in rows]))
                                       for k in rows[0]['measurements']}})
        embedding = json.loads((directory/'embeddings.json').read_text())
        assert len(embedding['rows']) == 1200
        summary['arms'][arm] = {'strata': strata, 'embedding': embedding['metrics'],
                                'provenance': report['provenance'], 'wandb': report['wandb']}
        summary['report_sha256'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(directory/'references.gif') as gif:
            assert gif.n_frames == 150
            sheet = Image.new('RGB', (gif.width*3, gif.height+30), 'white')
            draw = ImageDraw.Draw(sheet)
            for col, seconds in enumerate((1, 5, 9)):
                gif.seek(seconds*15)
                draw.text((col*gif.width+10, 8), f'{arm}: simulated time ~{seconds}s', fill='black')
                sheet.paste(gif.convert('RGB'), (col*gif.width, 30))
            sheet.save(args.review/f'references_{arm}_frames.png')
    (args.review/'reference_comparison.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')

    styles = ('Neutral', 'Zombie', 'Aeroplane', 'Dinosaur')
    conditions = ('same_clip', 'cross_clip', 'cross_clip_BW', 'cross_clip_SW', 'wrong_style')
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharey='row')
    for col, style in enumerate(styles):
        for row, metric in enumerate(('pose_mean_error_m', 'pose_arms_mean_error_m')):
            ax = axes[row, col]
            for offset, arm in zip((-.18, .18), ARMS):
                selected = {r['condition']: r['metrics'][metric]*100
                            for r in summary['arms'][arm]['strata']
                            if r['style'] == style and r['reference_length'] == 150
                            and r['history'] == 'common' and r['command'] == 'straight'
                            and r['stage'] == 'rollout'}
                ax.bar(np.arange(5)+offset, [selected[c] for c in conditions], .36, label=arm)
            ax.set_xticks(np.arange(5), ['FW', 'cross', 'BW', 'SW', 'wrong'], rotation=30)
            ax.set_title(style)
            ax.set_ylabel(('Whole-pose' if row == 0 else 'Arm')+' mean error (cm)')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Original epoch-29 pair | common history | straight command | 150-frame reference\n'
                 'Error against fixed FW target-style anchor; cross-action pose differences are not necessarily failures')
    fig.tight_layout()
    fig.savefig(args.review/'reference_comparison.png', dpi=150)
    plt.close(fig)
    print('Validated both diagnostics: 88 cases, 1,584 rollouts, 4,752 finite records each.')


if __name__ == '__main__':
    main()
