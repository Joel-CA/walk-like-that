"""Regression tests use explicitly synthetic SMPL-H assets; real assets remain private."""
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from test_external_reference import rig
from walk_like_that.data.preprocess_amass import (
    preprocess_amass_trial, batch_preprocess_directory, SMPL_PARENTS,
    CANONICAL_NAMES, CANONICAL_PARENTS, CANONICAL_OFFSETS,
)
from walk_like_that.data.motion_repr import MotionLayout, forward_kinematics
from walk_like_that.utils.rotation import quat_to_rotmat

@pytest.fixture
def body(tmp_path, rig):
    rest,_=rig
    vertices=np.zeros((52,3));vertices[:22]=rest
    tree=np.zeros((2,52),dtype=np.int64);tree[0,:22]=SMPL_PARENTS;tree[1]=np.arange(52)
    shape=np.zeros((52,3,16));shape[:22,:,0]=vertices[:22]*.1
    path=tmp_path/'body'/'male';path.mkdir(parents=True)
    np.savez(path/'model.npz',kintree_table=tree,v_template=vertices,J_regressor=np.eye(52),shapedirs=shape)
    return path.parent

@pytest.fixture
def trial():
    poses=np.zeros((60,156));poses[:,:3]=Rotation.from_euler('x',90,degrees=True).as_rotvec()
    trans=np.zeros((60,3));trans[:,0]=np.linspace(0,2,60);trans[:,2]=.02*np.sin(np.linspace(0,6,60))
    return dict(poses=poses,trans=trans,betas=np.zeros(16),gender='male',mocap_framerate=30.)

def test_geometry_axis_and_fk(body,trial):
    r=preprocess_amass_trial(trial,body_model_dir=body)
    pos,rot=forward_kinematics(quat_to_rotmat(torch.from_numpy(r['local_quaternions'])),
        torch.from_numpy(r['global_root_positions']),torch.from_numpy(r['offsets']),r['parent_indices'])
    root,rr,joints,encoded_pos,encoded_rot=MotionLayout(23).split(r['features'])
    torch.testing.assert_close(pos,encoded_pos,atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(rot,encoded_rot,atol=1e-5,rtol=1e-5)
    assert float((pos[:,6,2]-pos[:,0,2]).median())>.5
    assert float(root[:,2].max()-root[:,2].min())<.06
    assert abs(float(pos[:,[18,22],2].min()))<1e-5

def test_world_yaw_invariance(body,trial,rig):
    first=preprocess_amass_trial(trial,body_model_dir=body)
    yaw=Rotation.from_euler('z',60,degrees=True)
    rotated=dict(trial);rotated['poses']=trial['poses'].copy()
    rotated['poses'][:,:3]=(yaw*Rotation.from_rotvec(trial['poses'][:,:3])).as_rotvec()
    pelvis=rig[0][0];rotated['trans']=(trial['trans']+pelvis)@yaw.as_matrix().T-pelvis
    second=preprocess_amass_trial(rotated,body_model_dir=body)
    torch.testing.assert_close(first['features'],second['features'],atol=2e-5,rtol=2e-5)

def test_betas_used_and_missing_model_rejected(body,trial):
    first=preprocess_amass_trial(trial,body_model_dir=body)
    trial['betas'][0]=1
    second=preprocess_amass_trial(trial,body_model_dir=body)
    assert second['report']['scale']==pytest.approx(first['report']['scale']/1.1)
    trial['gender']='female'
    with pytest.raises(FileNotFoundError):preprocess_amass_trial(trial,body_model_dir=body)

def test_cache_dedup_and_failed_build(body,trial,tmp_path):
    src=tmp_path/'raw';src.mkdir()
    np.savez(src/'a.npz',**trial);np.savez(src/'b.npz',**trial)
    result=batch_preprocess_directory(src,tmp_path/'cache',body_model_dir=body)
    assert result['status']=='complete' and len(result['entries'])==1
    assert len(result['entries'][0]['sources'])==2
    with pytest.raises(FileExistsError):batch_preprocess_directory(src,tmp_path/'cache',body_model_dir=body)
    np.savez(src/'bad.npz',poses=np.zeros((3,3)))
    with pytest.raises(ValueError,match='Cache build failed'):
        batch_preprocess_directory(src,tmp_path/'failed',body_model_dir=body)
    allowed=batch_preprocess_directory(src,tmp_path/'allowed',body_model_dir=body,strict=False)
    assert allowed['status']=='complete' and len(allowed['entries'])==1 and len(allowed['errors'])==1
