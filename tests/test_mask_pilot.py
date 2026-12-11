import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from walk_like_that.config import Config
from walk_like_that.models.diffusion_model import MotionModel
from walk_like_that.models.losses import objective_provenance
from walk_like_that.data.motion_repr import encode_motion, heading
from walk_like_that.data.reproduction_protocol import json_hash
from walk_like_that.data.preprocess_amass import identity
from walk_like_that.train_mask_pilot import validate_parent, runtime_config, restore, train_steps, state_digest


class ToyDataset(Dataset):
    def __init__(self,c):
        self.c=c;self.parents=[-1,0,0];self.offsets=torch.tensor([[0.,0.,0.],[.1,0.,-.5],[-.1,0.,-.5]])
    def __len__(self):return 12
    def __getitem__(self,i):
        # Random reference length makes the pairing check exercise the sampler RNG.
        size=int(np.random.randint(6,10));n=self.c.past_frames+self.c.future_frames
        root=torch.zeros(n,3);root[:,0]=torch.arange(n)*.01;root[:,2]=1.+i*.001
        rot=torch.eye(3).expand(n,3,3,3)
        f=encode_motion(rot,root,self.offsets,self.parents,self.c.past_frames-1)
        ref=f[:1].expand(size,-1).clone();ref[:,0]+=float(np.random.random()*.01)
        future=f[self.c.past_frames:];yaw=torch.zeros(len(future))
        return dict(past=f[:self.c.past_frames],future=future,style=ref,
            trajectory=torch.cat((future[:,:2],yaw.sin()[:,None],yaw.cos()[:,None]),-1),offsets=self.offsets,
            dataset_id=torch.tensor(i%2),label=torch.tensor(i))


@pytest.fixture
def parent():
    torch.manual_seed(91)
    c=Config(latent_dim=16,ff_size=32,num_layers=1,num_heads=2,dropout=.2,past_frames=3,future_frames=6,
             overlap=1,style_min=6,style_max=9,diffusion_steps=3,batch_size=2,epochs=1,
             loss_version='camdm_adapted_v1',foot_contact_mode='velocity',foot_joint_names=['RightAnkle','LeftAnkle'])
    m=MotionModel(3,c);o=torch.optim.Adam(m.parameters(),lr=c.learning_rate)
    # Nonempty, nonzero Adam state on every parameter; then restore and compare it.
    sum(p.square().sum() for p in m.parameters()).backward();o.step();o.zero_grad()
    partition=dict(cache_manifest_sha256='cache',splits={'train':['train.npz'],'development':['dev.npz']})
    joint=dict(partition_sha256=identity(partition),amass_manifest_sha256='cache')
    protocol=dict(config=c.to_dict(),data_sha256='data',holdout_styles=[])
    saved=dict(config=c.to_dict(),epoch=0,step=1,diagnostic_only=False,objective=objective_provenance(c),
        model=copy.deepcopy(m.state_dict()),optimizer=copy.deepcopy(o.state_dict()),parents=[-1,0,0],
        joint_names=['Root','RightAnkle','LeftAnkle'],holdout_styles=[],data_protocol_sha256=json_hash(protocol),dataset_sha256='data',joint_protocol=joint)
    expected=dict(sha256='parent',epoch=0,step=1,joint_protocol=joint)
    return c,saved,protocol,partition,expected


def test_parent_and_optimizer_restored_exactly(parent):
    c,s,p,a,e=parent
    checked=validate_parent(s,p,a,'cache','data','parent',e)
    assert checked.to_dict()==c.to_dict()
    m,o,_=restore(s,c,'cpu')
    assert state_digest(m.state_dict())==state_digest(s['model'])
    assert state_digest(o.state_dict())==state_digest(s['optimizer'])


@pytest.mark.parametrize('change', ['data','partition','objective','config','diagnostic','optimizer_step','parent_hash'])
def test_reject_changed_provenance(parent,change):
    c,s,p,a,e=copy.deepcopy(parent);data_hash='data';parent_hash='parent'
    if change=='data':data_hash='other'
    if change=='partition':a['splits']['train']=['dev.npz']
    if change=='objective':s['objective']['sha256']='bad'
    if change=='config':s['config']['dropout']=.1
    if change=='diagnostic':s['diagnostic_only']=True
    if change=='optimizer_step':next(iter(s['optimizer']['state'].values()))['step']+=1
    if change=='parent_hash':parent_hash='other'
    with pytest.raises(ValueError):validate_parent(s,p,a,'cache',data_hash,parent_hash,e)


def test_runtime_delta_does_not_mutate_original(parent):
    c,*_=parent;before=c.to_dict()
    assert runtime_config(c,{'past_mask_prob':.30}).past_mask_prob==.30
    assert c.to_dict()==before
    for delta in ({'past_mask_prob':.3,'learning_rate':.01},{'past_mask_prob':.5},{}):
        with pytest.raises(ValueError):runtime_config(c,delta)


def test_tiny_paired_updates_exact_budget_and_replay(parent,tmp_path):
    c,s,*_=parent;dataset=ToyDataset(c);before=state_digest(s)
    states=[];receipts=[]
    for name,prob,control in [('control',.15,None),('treatment',.30,tmp_path/'control/pairing.jsonl'),('repeat',.15,None)]:
        runtime=runtime_config(c,{'past_mask_prob':prob});runtime.foot_indices=[1,2]
        m,o,d=restore(s,runtime,'cpu');out=tmp_path/name;out.mkdir()
        receipt=train_steps(m,o,d,dataset,dataset.parents,3,4021,'cpu',out,1,control=control)
        assert receipt['updates']==3 and receipt['final_step']==4 and receipt['counts']['samples']==6
        assert not m.past._forward_pre_hooks
        states.append(state_digest(m.state_dict()));receipts.append(receipt)
    assert state_digest(s)==before and states[0]==states[2]
    assert (tmp_path/'control/pairing.jsonl').read_bytes()==(tmp_path/'repeat/pairing.jsonl').read_bytes()
    # Corrupt the first paired fingerprint: fail before any treatment optimizer update.
    rows=[json.loads(x) for x in (tmp_path/'control/pairing.jsonl').read_text().splitlines()];rows[0]['noise_sha256']='corrupt'
    bad=tmp_path/'bad.jsonl';bad.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    runtime=runtime_config(c,{'past_mask_prob':.30});runtime.foot_indices=[1,2];m,o,d=restore(s,runtime,'cpu')
    out=tmp_path/'fail';out.mkdir();initial=state_digest(m.state_dict())
    with pytest.raises(ValueError,match='Pairing diverged'):
        train_steps(m,o,d,dataset,dataset.parents,3,4021,'cpu',out,1,control=bad)
    assert state_digest(m.state_dict())==initial and not m.past._forward_pre_hooks


def test_pilot_checkpoint_cannot_be_used_as_parent(parent):
    from walk_like_that.train_mask_pilot import diagnostic_checkpoint
    c,s,p,a,e=parent;s.update(offsets=np.zeros((3,3)),styles=['one'])
    m,o,_=restore(s,c,'cpu')
    result=dict(final_step=3,updates=2)
    cp=diagnostic_checkpoint(s,m,o,c,{'parent_sha256':'parent'},result,None)
    assert cp['diagnostic_only'] and cp['epoch']==s['epoch'] and cp['step']==3
    with pytest.raises(ValueError,match='Diagnostic'):
        validate_parent(cp,p,a,'cache','data','parent',e)
    with pytest.raises(ValueError,match='update attestation'):
        diagnostic_checkpoint(s,m,o,c,{},dict(final_step=8,updates=2),None)


def test_production_plan_rejects_unexpected_settings():
    from walk_like_that.train_mask_pilot import validate_plan
    p=dict(version='history_mask_pilot_v1',checkpoint='parent.pt',parent=dict(epoch=99,step=1875400,
        sha256='3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47'),style_data='style.pkl',
        style_protocol='style.json',amass_data='cache',amass_protocol='amass.json',output_root='out',updates=2000,wandb={},
        arms=[dict(name=f'seed{s}_mask{int(prob*100):03d}',seed=s,delta={'past_mask_prob':prob},
                   control=f'seed{s}_mask015' if prob==.30 else None) for s in (4021,4022) for prob in (.15,.30)])
    validate_plan(p)
    for field,value in [('updates',2001),('version','unapproved'),('extra',True)]:
        bad=copy.deepcopy(p);bad[field]=value
        with pytest.raises(ValueError):validate_plan(bad)
    p['arms'][1]['delta']['learning_rate']=.01
    with pytest.raises(ValueError):validate_plan(p)
