import numpy as np
import torch
from walk_like_that.evaluation.style_blend_sweep import posture


def test_posture_is_heading_invariant_and_knee_angle_has_physical_units():
    names=['Hips','Neck','LeftHip','LeftKnee','LeftAnkle','RightHip','RightKnee','RightAnkle','LeftWrist','RightWrist']
    pose=torch.tensor([[[0.,0.,1.],[0.,0.,2.],[0.,.1,1.],[0.,.1,.5],[0.,.1,0.],
                        [0.,-.1,1.],[0.,-.1,.5],[0.,-.1,0.],[.4,.3,1.5],[.4,-.3,1.5]]])
    class Layout:
        def __init__(self,p,r):self.p=p;self.r=r
        def split(self,_):return None,self.r,None,self.p,None
    identity=torch.eye(3)[None]
    _,local,values=posture(None,Layout(pose,identity),names)
    np.testing.assert_allclose(values['knee_flexion_deg'],0,atol=1e-5)
    np.testing.assert_allclose(values['wrist_separation_m'],.6,atol=1e-5)
    rotation=torch.tensor([[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]])
    moved=pose@rotation[0].T+torch.tensor([3.,2.,0.])
    _,rotated,other=posture(None,Layout(moved,rotation),names)
    np.testing.assert_allclose(rotated,local,atol=1e-6)
    for key in values:np.testing.assert_allclose(values[key],other[key],atol=1e-4)


def test_persistence_windows_exclude_initial_transient_and_use_correct_times():
    from walk_like_that.evaluation.style_blend_persistence import window_metrics
    fps=30
    values=np.arange(20*fps,dtype=float)/fps
    result=window_metrics({'time':values},fps)
    for name,(start,end) in {'early':(1,4),'middle':(7,10),'late':(17,20)}.items():
        assert np.isclose(result[name]['time'],values[start*fps:end*fps].mean())


def test_continuity_separates_root_travel_and_joint_discontinuity():
    from walk_like_that.evaluation.style_history_ablation import continuity
    features=np.zeros((12,3));features[:,0]=np.arange(12)*.01
    positions=np.repeat(features[:,None,:],2,axis=1)
    positions[:,1,2]=1.
    clean=continuity(features,positions,np.array([0,5]),30)
    assert clean['root_relative_accel_rms_m_s2']==0
    assert clean['seam_step_p95_cm']==0
    assert np.isclose(clean['root_step_p95_cm'],1.)
    positions[5:,1,0]+=.1
    broken=continuity(features,positions,np.array([0,5]),30)
    assert broken['seam_step_p95_cm']>7
    assert broken['root_relative_accel_rms_m_s2']>0
    assert broken['seam_accel_p95_m_s2']>0
    shifted=continuity(features,positions,np.array([240,245]),30)
    assert shifted==broken


def test_decoder_probe_input_digest_detects_changes_and_grids_align():
    from walk_like_that.evaluation.style_decoder_probe import input_digest,WEIGHTS,ROLLOUT_WEIGHTS
    noisy=torch.arange(12,dtype=torch.float32).reshape(1,3,4)
    history=torch.zeros(1,2,4);trajectory=torch.zeros(1,3,4);time=torch.tensor([7])
    digest=input_digest(noisy,history,trajectory,time)
    assert digest==input_digest(noisy.clone(),history.clone(),trajectory.clone(),time.clone())
    changed=history.clone();changed[0,0,0]=1
    assert digest!=input_digest(noisy,changed,trajectory,time)
    assert digest!=input_digest(noisy,history,trajectory,torch.tensor([0]))
    assert all(w in WEIGHTS for w in ROLLOUT_WEIGHTS)
