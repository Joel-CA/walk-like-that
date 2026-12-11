import copy
import json
import numpy as np
import pytest
import torch
from walk_like_that.data.amass_protocol import build_protocol,validate_protocol
from walk_like_that.data.preprocess_amass import file_hash
from test_cross_dataset import _create_synthetic_amass_npz,tiny_config


def manifest():
    return dict(status='complete',errors=[],entries=[dict(path=f'{i}.npz',frames=90,sources=[dict(path=f'collection/{i}/motion.npz')]) for i in range(10)])


def test_partition_stability_disjoint_and_probe_leakage():
    m=manifest();p=build_protocol(m,'abc');assert p==build_protocol(m,'abc')
    assert len(p['splits']['development'])==1
    validate_protocol(p,m,'abc')
    q=copy.deepcopy(p);q['development_probes']['collection']=[p['splits']['train'][0]]
    with pytest.raises(ValueError,match='probe leakage'):validate_protocol(q,m,'abc')
    with pytest.raises(ValueError,match='identity'):validate_protocol(p,m,'different')


def test_unknown_errors_rejected():
    m=manifest();m['errors']=[dict(path='bad',error='Nonfinite')]
    with pytest.raises(ValueError,match='Unreviewed'):build_protocol(m,'abc')


def test_development_deterministic_preserves_rng(tmp_path,tiny_config):
    from walk_like_that.models.diffusion_model import MotionModel
    from walk_like_that.models.gaussian_diffusion import GaussianDiffusion
    from walk_like_that.evaluation.amass_development import evaluate_amass_development
    for i in range(10):_create_synthetic_amass_npz(tmp_path/f'{i}.npz',90)
    fp=tmp_path/'manifest.json';m=json.loads(fp.read_text())
    for i,e in enumerate(m['entries']):e['sources']=[dict(path=f'collection/{i}/motion.npz')]
    fp.write_text(json.dumps(m));p=build_protocol(m,file_hash(fp))
    model=MotionModel(23,tiny_config);diff=GaussianDiffusion(tiny_config.diffusion_steps)
    before=torch.get_rng_state();one=evaluate_amass_development(model,diff,tmp_path,p)
    torch.testing.assert_close(before,torch.get_rng_state());assert model.training
    assert one==evaluate_amass_development(model,diff,tmp_path,p)
    assert np.isfinite(one['macro_mse'])


def test_training_records_partition_and_development(tmp_path,tiny_config):
    import pickle
    from walk_like_that.data.preprocess_amass import CANONICAL_NAMES,CANONICAL_PARENTS,CANONICAL_OFFSETS,identity
    from walk_like_that.train_diffusion import train
    cache=tmp_path/'cache';cache.mkdir()
    for i in range(10):_create_synthetic_amass_npz(cache/f'{i}.npz',90)
    fp=cache/'manifest.json';m=json.loads(fp.read_text())
    for i,e in enumerate(m['entries']):e['sources']=[dict(path=f'collection/{i}/motion.npz')]
    fp.write_text(json.dumps(m));protocol=build_protocol(m,file_hash(fp));pp=tmp_path/'protocol.json';pp.write_text(json.dumps(protocol))
    with np.load(cache/'0.npz') as d:
        motion=dict(local_joint_rotations=d['local_quaternions'],global_root_positions=d['global_root_positions'],offsets=CANONICAL_OFFSETS.astype(np.float32),style=0,style_name='Neutral',filename='Neutral_FW.bvh')
    data=dict(version=2,fps=30,parent_indices=CANONICAL_PARENTS,joint_names=CANONICAL_NAMES,motions=[motion],train_motions=[motion],styles=['Neutral'],holdout_styles=[],test_motions=[])
    path=tmp_path/'style.pkl'
    with path.open('wb') as f:pickle.dump(data,f)
    ckpt=train(path,tmp_path/'run',tiny_config,max_steps=2,preview_every=0,amass_data_path=cache,amass_protocol=pp)
    saved=torch.load(ckpt,weights_only=False)
    assert saved['joint_protocol']['partition_sha256']==identity(protocol)
    assert (tmp_path/'run/amass_development/epoch_0001.json').exists()
    assert (tmp_path/'run/amass_protocol.json').exists()

    # A complete joint epoch can resume with its optimizer/protocol intact and
    # stops at the invocation bound, while preserving both epoch checkpoints.
    tiny_config.epochs = 2
    first = train(path, tmp_path/'continuation', tiny_config, preview_every=0,
                  epochs_per_invocation=1, keep_epoch_checkpoints=True,
                  amass_data_path=cache, amass_protocol=pp)
    before = torch.load(first, weights_only=False)
    assert before['epoch'] == 0 and not before['diagnostic_only']
    train(path, tmp_path/'continuation', tiny_config, preview_every=0,
          resume=first, epochs_per_invocation=1, keep_epoch_checkpoints=True,
          amass_data_path=cache, amass_protocol=pp)
    after = torch.load(first, weights_only=False)
    assert after['epoch'] == 1 and after['step'] == 2*before['step']
    assert after['joint_protocol'] == before['joint_protocol']
    assert all(int(s['step']) == after['step'] for s in after['optimizer']['state'].values())
    assert (tmp_path/'continuation/epoch_0001.pt').exists()
    assert (tmp_path/'continuation/epoch_0002.pt').exists()
    assert (tmp_path/'continuation/amass_development/epoch_0002.json').exists()
