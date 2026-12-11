import copy
import json
import numpy as np
import pytest
import torch
from test_mask_pilot import parent, ToyDataset
from walk_like_that.train_mask_pilot import restore, state_digest, validate_parent
from walk_like_that.train_sampling_pilot import SamplingDataset, arms, validate_plan, train, checkpoint, RATIO


class Source(ToyDataset):
    def __init__(self, config, source, size=12):
        super().__init__(config)
        self.config=config;self.source=source;self.indices=[(0,i*5) for i in range(size)]
        self.motions=[dict(filename='train.bvh',global_root_positions=np.zeros((100,3)))]
        self.trials=[dict(path='train.npz',num_frames=100)]
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        item=super().__getitem__(i);item['dataset_id']=torch.tensor(self.source);return item


def test_quotas_cycles_replay_and_source_pairing(parent):
    c,*_=parent
    style,amass=Source(c,0),Source(c,1,24)
    a=SamplingDataset(style,amass,100,.5,5021)
    b=SamplingDataset(style,amass,100,RATIO,5021)
    replay=SamplingDataset(style,amass,100,.5,5021)
    assert a.quotas==[50,50] and b.quotas==[32,68]
    assert np.array_equal(a.indices,replay.indices)
    assert np.all(b.source_ids[a.source_ids==1]==1)
    for k in (0,1):
        ai=a.indices[a.source_ids==k];bi=b.indices[b.source_ids==k]
        assert np.array_equal(ai[:min(len(ai),len(bi))],bi[:min(len(ai),len(bi))])
        assert len(set(ai[:len(a.sources[k])]))==len(a.sources[k])
    np.random.seed(713); torch.manual_seed(714)
    before=state_digest((np.random.get_state()[1].tolist(),torch.get_rng_state()))
    first=a[0];second=a[0]
    assert state_digest(first)==state_digest(second)
    assert state_digest((np.random.get_state()[1].tolist(),torch.get_rng_state()))==before


def test_sampling_training_exact_replay_and_checkpoint(parent,tmp_path):
    c,s,p,a,e=parent;c.foot_indices=[1,2]
    data=SamplingDataset(Source(c,0),Source(c,1),8,.5,5021)
    states=[]
    for name in ('one','two'):
        m,o,d=restore(s,c,'cpu');out=tmp_path/name;out.mkdir();calls=[]
        result=train(m,o,d,data,s['parents'],4,5021,'cpu',out,s['step'],callback=calls.append)
        assert result['counts']==[4,4] and result['updates']==4 and calls==[4]
        assert not m.past._forward_pre_hooks
        states.append(state_digest(m.state_dict()))
        s.update(offsets=np.zeros((3,3)),styles=['one'])
        cp=checkpoint(s,m,o,{},4,c)
        assert cp['step']==5 and cp['diagnostic_only'] and 'joint_protocol' not in cp
        with pytest.raises(ValueError,match='Diagnostic'):
            validate_parent(cp,p,a,'cache','data','parent',e)
    assert states[0]==states[1]
    assert (tmp_path/'one/samples.jsonl').read_bytes()==(tmp_path/'two/samples.jsonl').read_bytes()
    assert len((tmp_path/'one/samples.jsonl').read_text().splitlines())==4
    with pytest.raises(ValueError,match='budget'):
        train(m,o,d,data,s['parents'],5,5021,'cpu',out,s['step'])


def test_plan_rejects_undeclared_changes():
    from pathlib import Path
    p=json.loads(Path('experiments/reproduction/history_mask_pilot_v1_launch.json').read_text())['plan']
    p.update(version='sampling_ablation_v1',updates=10000,arms=arms())
    validate_plan(p)
    for key,value in [('updates',10001),('version','bad'),('unknown',True)]:
        bad=copy.deepcopy(p);bad[key]=value
        with pytest.raises(ValueError):validate_plan(bad)
    for key,value in [('amass_stride',2),('amass_probability',.9),('seed',42),('learning_rate',.01)]:
        bad=copy.deepcopy(p);bad['arms'][0][key]=value
        with pytest.raises(ValueError):validate_plan(bad)


def test_stride_changes_only_amass_candidates(parent):
    c,*_=parent
    a=SamplingDataset(Source(c,0),Source(c,1,12),100,.5,5021)
    b=SamplingDataset(Source(c,0),Source(c,1,24),100,.5,5021)
    assert np.array_equal(a.source_ids,b.source_ids)
    for i in np.flatnonzero(a.source_ids==0):assert state_digest(a[int(i)])==state_digest(b[int(i)])
    assert np.max(b.indices[b.source_ids==1])>=12

def test_wandb_options_group_propagation(tmp_path):
    from unittest.mock import patch, MagicMock
    from walk_like_that.utils.experiment import WandbOptions, ExperimentLogger

    opts = WandbOptions(mode='online', project='test-proj', group='test-group', name='test-run')
    assert opts.group == 'test-group'

    with patch('wandb.init') as mock_init:
        mock_init.return_value = MagicMock()
        with ExperimentLogger(opts, tmp_path, 'test-job', {}):
            pass
        mock_init.assert_called_once()
        _, kwargs = mock_init.call_args
        assert kwargs.get('group') == 'test-group'
