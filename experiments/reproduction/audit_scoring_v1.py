"""Local resource probe of frozen scoring; run from repository root after pilot retrieval.

Writes diagnostic evidence under ignored runs/; does not authorize final scoring.
"""
import hashlib,json,sys,time,resource
from pathlib import Path
root=Path.cwd(); base=root/'runs/carc/reproduction_budget_pilot_v1'; snapshot=base/'snapshot'
(base/'scoring_audit').mkdir(exist_ok=True)
plan=json.loads((base/'pilot_plan.json').read_text())
for name, expected in plan['source_files'].items():
    assert hashlib.sha256((snapshot/name).read_bytes()).hexdigest()==expected,name
sys.path.insert(0,str(snapshot))
import torch
from walk_like_that.evaluation.evaluate import evaluate
from walk_like_that.evaluation.reproduction_generate import summarize_transitions
from walk_like_that.evaluation.reproduction_schedule import cases
assert Path(sys.modules[evaluate.__module__].__file__).is_relative_to(snapshot)
torch.set_num_threads(4)
t=time.perf_counter()
report=evaluate(root/'data/100style.pkl',base/'payload_validation/outputs/single',root/'runs/carc/classifier_validation/classifier.pt',True,snapshot/'experiments/reproduction/classifier_frozen_v1.json')
elapsed=time.perf_counter()-t
(base/'scoring_audit/pilot_scores.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
schedule_path=snapshot/'experiments/reproduction/evaluation_schedule_v1.json'
schedule=json.loads(schedule_path.read_text());manifest=json.loads((snapshot/'experiments/reproduction/classifier_manifest_carc.json').read_text())
t=time.perf_counter(); transitions=summarize_transitions(base/'payload_validation/outputs/transition',schedule_path);transition_seconds=time.perf_counter()-t
# Memory of exact full expected-case dictionary, using unique-object recursive sizing.
expected={c['id']:c for c in cases(schedule,'transition')}
def deep_size(obj,seen=None):
    if seen is None:seen=set()
    if id(obj) in seen:return 0
    seen.add(id(obj)); total=sys.getsizeof(obj)
    if isinstance(obj,dict):total+=sum(deep_size(k,seen)+deep_size(v,seen) for k,v in obj.items())
    elif isinstance(obj,(list,tuple,set)):total+=sum(deep_size(v,seen) for v in obj)
    return total
result=dict(source_hashes_verified=len(plan['source_files']),snapshot=str(snapshot),threads=torch.get_num_threads(),single_seconds=elapsed,transition_seconds=transition_seconds,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,styles_scored=list(report['per_style']),single_windows=36000//8,real_windows=sum((r['stop']-r['start'])//8 for r in manifest['splits']['test']),full_generated_latent_bytes=100*(36000//8)*128*4,one_generated_window_tensor_bytes=36000*348*4,full_expected_transition_dictionary_bytes=deep_size(expected),transition_observed=transitions['cases_observed'],transition_required=transitions['cases_required'],transition_complete=transitions['complete'],transition_success_rate=transitions['success_rate'],limits=['Local four-thread pilot timing/RSS, not cluster full scoring peak or throughput.','No model tuning or final-score inference.','Full single coverage/provenance requires external guard.'])
(base/'scoring_audit/result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
