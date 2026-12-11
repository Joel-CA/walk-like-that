"""Compare paired masking continuations at the frozen inference defaults."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

ROOT = Path('runs/history_mask_pilot_v1_20261110')
OUT = ROOT / 'comparison'
OUT.mkdir(exist_ok=True)
NAMES = ['baseline_epoch0100'] + [f'seed{s}_mask{m}' for s in (4021, 4022) for m in ('015', '030')]
CASES = ['Aeroplane_Dinosaur', 'Aeroplane_Zombie', 'Dinosaur_Zombie']
KEYS = ['command_position_error_cm', 'command_yaw_error_deg', 'root_relative_accel_rms_m_s2', 'seam_step_p95_cm', 'seam_accel_p95_m_s2']

def read(path):
    return json.loads(path.read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

results = {}
ends = {}
paired_eval_rng = {}
reference_manifest = None
for name in NAMES:
    root = ROOT / 'evaluations' / name
    manifest = read(root / 'manifest.json')
    assert manifest['status'] == 'complete'
    protocol_keys = ('source_sha256', 'data_sha256', 'seeds', 'pose_biases', 'difference_bias', 'style_bias', 'weights', 'neutral', 'cases', 'steering_command_segments')
    protocol = {k: manifest[k] for k in protocol_keys}
    if reference_manifest is None:
        reference_manifest = protocol
    else:
        assert protocol == reference_manifest
    assert digest(Path('walk_like_that/evaluation/pose_attention_ablation.py')) == manifest['source_sha256']
    raw = list(csv.DictReader((root / 'metrics.csv').open()))
    assert len(raw) == 297
    checks = list(csv.DictReader((root / 'checks.csv').open()))
    assert len(checks) == 297
    assert all(c['attention_calls'] == c['expected_calls'] and c['rng_paired'] == c['finite'] == 'True' for c in checks)
    controls = list(csv.DictReader((root / 'controls.csv').open()))
    assert len(controls) == 9 and all(float(c['max_error']) == 0 and c['rng_equal'] == 'True' for c in controls)
    rows = [r for r in raw if float(r['pose_bias']) == -1]
    assert len(rows) == 99
    result = {'checkpoint_sha256': manifest['checkpoint_sha256'], 'quality': {}, 'pairs': {}}
    for kind in ('grid', 'steering'):
        selected = [r for r in rows if r['kind'] == kind]
        q = {k: float(np.mean([float(r[k]) for r in selected])) for k in KEYS}
        contacts = sum(int(r['toe_contact_count']) for r in selected)
        q.update(n=len(selected), toe_slide_cm_frame=sum(float(r['toe_displacement_sum_cm']) for r in selected)/contacts,
                 toe_contact_fraction=contacts/sum(int(r['toe_candidate_count']) for r in selected))
        result['quality'][kind] = q
    for r in rows:
        rel = f"{r['case']}/{r['kind']}_seed{r['seed']}_pose-1_B{float(r['weight']):.2f}_{r['history']}.npz"
        assert digest(root / rel) == manifest['archive_hashes'][rel]
        with np.load(root / rel) as d:
            assert all(np.isfinite(d[k]).all() for k in d.files)
            if rel in paired_eval_rng:
                assert np.array_equal(d['rng_after'], paired_eval_rng[rel])
            else:
                paired_eval_rng[rel] = d['rng_after'].copy()
            if r['kind'] == 'grid' and float(r['weight']) in (0, 1):
                ends[name, r['case'], int(r['seed']), float(r['weight'])] = d['late_pose'].copy()
    for case in CASES:
        curves, slopes, spans = [], [], []
        for seed in (2026, 2027, 2028):
            rr = sorted([r for r in rows if r['case'] == case and int(r['seed']) == seed and r['kind'] == 'grid'], key=lambda r: float(r['weight']))
            x = np.array([float(r['weight']) for r in rr])
            y = np.array([float(r['endpoint_projection']) for r in rr])
            y = (y-y[0])/(y[-1]-y[0])
            curves.append(y.tolist()); slopes.append(float(np.max(np.abs(np.diff(y)/np.diff(x)))))
            spans.append(float(np.linalg.norm(ends[name,case,seed,1]-ends[name,case,seed,0], axis=-1).mean()*100))
        result['pairs'][case] = dict(weights=x.tolist(), curves=curves, max_slopes=slopes, mean_max_slope=float(np.mean(slopes)), endpoint_spans_cm=spans)
    if name != NAMES[0]:
        receipt = read(ROOT/'outputs'/name/'completed.json')
        assert receipt['status'] == 'complete' and receipt['updates'] == 2000 and receipt['final_step'] == 1877400
        assert receipt['checkpoint_sha256'] == manifest['checkpoint_sha256']
        assert digest(ROOT/'outputs'/name/'pairing.jsonl') == receipt['pairing_sha256']
        result['development'] = receipt['development']
        result['training_mean_loss'] = receipt['mean_losses']['loss']
    results[name] = result

comparisons = {}
for seed in (4021, 4022):
    a, b = [f'seed{seed}_mask{m}' for m in ('015','030')]
    logs = [[json.loads(line) for line in (ROOT/'outputs'/n/'pairing.jsonl').read_text().splitlines()] for n in (a,b)]
    assert len(logs[0]) == len(logs[1]) == 2000
    receipts = [read(ROOT/'outputs'/n/'completed.json') for n in (a,b)]
    for key in ('restored', 'parent_sha256', 'plan_sha256', 'source_hashes_sha256', 'joint_protocol'):
        assert receipts[0][key] == receipts[1][key]
    for i,(c,t) in enumerate(zip(*logs),1):
        assert c['update'] == t['update'] == i
        assert all(c[k] == t[k] for k in ('batch_sha256','reference_sha256','noise_sha256','rng_before','rng_after'))
        assert all(not x or y for x,y in zip(c['masked_bits'],t['masked_bits']))
    comp = {'paired_updates_verified':2000,'pairs':{},'quality_changes':{},'development_percent_change':{}}
    for case in CASES:
        c,t = [results[n]['pairs'][case] for n in (a,b)]
        ratios = np.array(t['endpoint_spans_cm'])/c['endpoint_spans_cm']
        comp['pairs'][case] = dict(slope_percent_change=100*(t['mean_max_slope']/c['mean_max_slope']-1),
            endpoint_span_ratios=ratios.tolist(), endpoint_span_gate=bool(np.all((ratios>=.9)&(ratios<=1.1))),
            endpoint_drift_cm=float(np.mean([np.linalg.norm(ends[b,case,s,w]-ends[a,case,s,w],axis=-1).mean()*100 for s in (2026,2027,2028) for w in (0,1)])))
    for kind in ('grid','steering'):
        c,t = [results[n]['quality'][kind] for n in (a,b)]
        comp['quality_changes'][kind] = {k:100*(t[k]/c[k]-1) for k in KEYS+['toe_slide_cm_frame']}
        comp['quality_changes'][kind]['contact_percentage_points'] = 100*(t['toe_contact_fraction']-c['toe_contact_fraction'])
        comp['quality_changes'][kind]['position_absolute_cm'] = t[KEYS[0]]-c[KEYS[0]]
    for k in results[a]['development']:
        comp['development_percent_change'][k] = 100*(results[b]['development'][k]/results[a]['development'][k]-1)
    comparisons[str(seed)] = comp
summary = dict(protocol='Default inference attention only: style +2, pose -1, differences -1; 81 grid and 18 steering rollouts per checkpoint. Slopes averaged AFTER taking each evaluation seed maximum. Spans use mean per-joint endpoint distance, individually checked for all evaluation seeds.', results=results, comparisons=comparisons)
(OUT/'analysis.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
fig=Figure(figsize=(15,8));FigureCanvasAgg(fig)
for i,seed in enumerate((4021,4022)):
    for j,case in enumerate(CASES):
        ax=fig.add_subplot(2,3,i*3+j+1)
        for name,label in [(NAMES[0],'Parent'),(f'seed{seed}_mask015','15% control'),(f'seed{seed}_mask030','30% treatment')]:
            p=results[name]['pairs'][case]; ys=np.array(p['curves'])
            ax.plot(p['weights'],ys.mean(0),'.-',label=label)
            ax.fill_between(p['weights'],ys.min(0),ys.max(0),alpha=.12)
        ax.plot([0,1],[0,1],'k:',alpha=.4)
        ax.set(title=f'{case} / continuation seed {seed}',xlabel='Style B latent weight',ylabel='Own-endpoint pose projection');ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'blend_curves.png',dpi=150)
print(json.dumps(comparisons,indent=2))
