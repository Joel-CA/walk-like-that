import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from walk_like_that.data.external_reference import AXES, MAPPING, align_vectors, retarget, load_reference
from walk_like_that.data.motion_repr import MotionLayout, forward_kinematics


@pytest.fixture
def rig():
    # Synthetic SMPL T pose, meters, y-up, positive x on the left side.
    rest=np.array([[0,1,0],[.1,1,0],[-.1,1,0],[0,1.15,0],
        [.1,.55,0],[-.1,.55,0],[0,1.3,0],[.1,.1,0],[-.1,.1,0],
        [0,1.45,0],[.1,.02,.2],[-.1,.02,.2],[0,1.6,0],[.08,1.5,0],
        [-.08,1.5,0],[0,1.75,0],[.2,1.5,0],[-.2,1.5,0],
        [.5,1.5,0],[-.5,1.5,0],[.75,1.5,0],[-.75,1.5,0]])
    names=['Hips','Chest','Chest2','Chest3','Chest4','Neck','Head','RightCollar',
           'RightShoulder','RightElbow','RightWrist','LeftCollar','LeftShoulder',
           'LeftElbow','LeftWrist','RightHip','RightKnee','RightAnkle','RightToe',
           'LeftHip','LeftKnee','LeftAnkle','LeftToe']
    parents=[-1,0,1,2,3,4,5,4,7,8,9,4,11,12,13,0,15,16,17,0,19,20,21]
    points=np.stack([rest[list(MAPPING[n])].mean(0) @ AXES.T for n in names])
    offsets=np.zeros((23,3),np.float32)
    for j,p in enumerate(parents[1:],1):offsets[j]=points[j]-points[p]
    saved=dict(joint_names=names,parents=parents,offsets=offsets,config=dict(fps=30,style_min=30,style_max=150))
    return rest,saved


def convert(rig,frames=120):
    rest,s=rig
    rotations=np.broadcast_to(np.eye(3),(frames,22,3,3)).copy()
    root=np.tile(rest[0],(frames,1));root[:,2]=np.arange(frames)/60
    features,report=retarget(rotations,rest,root,60,s['joint_names'],s['parents'],s['offsets'])
    return features,report


def test_retarget_units_axes_timing_floor_fk(rig):
    assert np.linalg.det(AXES)==pytest.approx(1)
    features,report=convert(rig);rest,s=rig
    assert features.shape==(60,348)
    assert report['scale']==pytest.approx(1)
    assert torch.isfinite(features).all()
    # One meter/sec source +z becomes checkpoint +x, unchanged at 30fps.
    torch.testing.assert_close(features[1:,:3]-features[:-1,:3],torch.tensor([1/30,0,0]).expand(59,3),atol=2e-6,rtol=0)
    _,rootrot,local,pos,globalrot=MotionLayout(23).split(features)
    torch.testing.assert_close(rootrot,torch.eye(3).expand(60,3,3))
    fkpos,fkrot=forward_kinematics(torch.cat([rootrot[:,None],local],1),features[:,:3],torch.tensor(s['offsets']),s['parents'])
    torch.testing.assert_close(pos,fkpos);torch.testing.assert_close(globalrot,fkrot)
    assert float(pos[:,[18,22],2].min())==pytest.approx(0,abs=1e-6)
    assert torch.all(pos[:,19,1] > pos[:,15,1])  # anatomical left stays +y
    for j,p in enumerate(s['parents'][1:],1):
        torch.testing.assert_close((pos[:,j]-pos[:,p]).norm(dim=-1),torch.full((60,),float(np.linalg.norm(s['offsets'][j]))))


def test_alignment_proper_rotations_and_antiparallel():
    for source in [np.array([[0.,1,0]]),np.array([[-1.,0,0]])]:
        r=align_vectors(source,np.array([[1.,0,0]]))
        np.testing.assert_allclose(r @ np.array([1.,0,0]),source[0],atol=1e-7)
        assert np.linalg.det(r)==pytest.approx(1)
    r=Rotation.from_euler('xyz',[.3,.5,.9]).as_matrix()
    np.testing.assert_allclose(align_vectors(np.eye(3) @ r.T,np.eye(3)),r,atol=1e-7)


def test_reference_schema_rejects_wrong_skeleton_and_geometry(rig,tmp_path):
    features,_=convert(rig);_,s=rig
    p=tmp_path/'custom.npz'
    def write(f):np.savez(p,format='wlt_reference_v1',features=f,fps=30,joint_names=s['joint_names'],parents=s['parents'],offsets=s['offsets'])
    write(features.numpy());torch.testing.assert_close(load_reference(p,s),features)
    wrong=dict(s,offsets=s['offsets']*2)
    with pytest.raises(ValueError,match='offsets'):load_reference(p,wrong)
    bad=features.clone();bad[0,MotionLayout(23).positions.start+4]+=.1;write(bad.numpy())
    with pytest.raises(ValueError,match='FK consistent'):load_reference(p,s)
    bad=features.clone();bad[0,3:9]=0;write(bad.numpy())
    with pytest.raises(ValueError,match='rotations'):load_reference(p,s)


def test_retarget_rejects_bad_source(rig):
    rest,s=rig;r=np.tile(np.eye(3),(30,22,1,1));root=np.tile(rest[0],(30,1))
    args=(s['joint_names'],s['parents'],s['offsets'])
    with pytest.raises(ValueError,match='positive FPS'):retarget(r,rest,root,0,*args)
    r[0,0,0,0]=-1
    with pytest.raises(ValueError,match='proper'):retarget(r,rest,root,30,*args)
