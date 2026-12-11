"""Localize the CMU diagnostic sensitivity without updating the model."""
import json
from pathlib import Path
import numpy as np
import torch
from walk_like_that.train_diffusion import load_checkpoint
from walk_like_that.data.motion_repr import heading, forward_kinematics
from walk_like_that.models.losses import motion_loss, resolve_foot_indices
from walk_like_that.evaluation.training_gradient_audit import controlled_mode, OUTLIER
from walk_like_that.evaluation.conditioning_audit import gradient_rows
from walk_like_that.evaluation.training_preview import render_comparison


def main():
    torch.set_num_threads(2);root=Path('runs/training_gradient_audit_20261109')
    model,diffusion,saved=load_checkpoint('runs/joint_final_20261109/checkpoints/epoch_0100.pt','cpu')
    model.config.foot_indices=resolve_foot_indices(model.config,saved['joint_names'])
    with np.load(root/'outlier_eval_t7_masked.npz') as d:
        target=torch.from_numpy(d['target']);past=torch.from_numpy(d['past']);ref=torch.from_numpy(d['reference']);predicted=torch.from_numpy(d['prediction'])
    with np.load(Path('runs/style_only_vs_joint_20261103/cache')/OUTLIER) as d:
        off=torch.from_numpy(d['offsets']).float()[None];quaternion_error=float(np.max(np.abs(np.linalg.norm(d['local_quaternions'],axis=-1)-1)))
    yaw=heading(model.layout.split(target)[1]);trajectory=torch.cat((target[...,:2],yaw.sin()[...,None],yaw.cos()[...,None]),-1)
    torch.manual_seed(101);t=torch.tensor([7]);noisy=diffusion.q_sample(target/model.scale,t)
    records=[];finite=[]
    for style_train in (False,True):
        for decoder_train in (False,True):
            for seed in (701,702,703):
                captured={}
                def hook(module,args,output):captured['encoded']=output
                with controlled_mode(model,'train' if decoder_train else 'eval',True),torch.random.fork_rng(devices=[]):
                    model.style_encoder.train(style_train)
                    h=model.style_encoder.encoder.register_forward_hook(hook)
                    try:
                        torch.manual_seed(seed);latent=model.encode_style(ref)
                    finally:h.remove()
                    # Separate decoder RNG so encoder-dropout consumption cannot change decoder masks.
                    torch.manual_seed(seed+1000)
                    pred=model(noisy,t,past,trajectory,latent=latent,mask_past=True)*model.scale
                    losses=motion_loss(pred,target,model.layout,off,saved['parents'],model.config)
                    g_latent,g_encoded=torch.autograd.grad(losses['loss'],(latent,captured['encoded']),retain_graph=True)
                    gs=gradient_rows(model,losses,{})
                    total=next(r for r in gs if r['term']=='loss')
                    records.append(dict(style_train=style_train,decoder_train=decoder_train,seed=seed,
                        loss=float(losses['loss']),latent_gradient_norm=float(g_latent.norm()),
                        register_norm=float(captured['encoded'][:,0].norm()),register_gradient_norm=float(g_encoded[:,0].norm()),
                        style_parameter_gradient_norm=total['style_gradient_norm'],decoder_parameter_gradient_norm=total['decoder_gradient_norm']))
                    if not style_train and not decoder_train and seed==701:
                        assert torch.allclose(pred,predicted,atol=1e-6,rtol=1e-6)
                        z=latent.detach();direction=g_latent.detach()-(g_latent.detach()*z).sum(-1,keepdim=True)*z
                        direction=direction/direction.norm();analytic=float((g_latent*direction).sum())
                        for eps in (1e-2,1e-3,1e-4):
                            vals=[]
                            for sign in (-1,1):
                                zz=torch.nn.functional.normalize(z+sign*eps*direction,dim=-1)
                                with torch.no_grad():
                                    torch.manual_seed(seed+1000);p=model(noisy,t,past,trajectory,latent=zz,mask_past=True)*model.scale
                                    vals.append(float(motion_loss(p,target,model.layout,off,saved['parents'],model.config)['loss']))
                            numerical=(vals[1]-vals[0])/(2*eps)
                            finite.append(dict(epsilon=eps,analytic=analytic,numerical=numerical,relative_error=abs(numerical-analytic)/abs(analytic)))
    result=dict(records=records,finite_difference=finite,source_quaternion_max_norm_error=quaternion_error,
        note='Same held-out CMU window/noise, history masked, training attention biases zero. Encoder and decoder dropout seeded separately; this is not the historical stochastic update.')
    (root/'mechanism.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    target_pos=model.layout.split(target[0])[3].numpy();explicit=model.layout.split(predicted[0])[3].numpy()
    r,rot,joints,_,_=model.layout.split(predicted)
    fk,_=forward_kinematics(torch.cat((rot.unsqueeze(-3),joints),-3),r,off[:,None],saved['parents'])
    render_comparison([[target_pos,explicit,fk[0].detach().numpy()]],
                      [['Held-out target','Explicit prediction','FK prediction']],saved['parents'],root/'outlier_denoising.gif',30,
                      'CMU outlier: one masked-history denoising prediction')
    render_comparison([[model.layout.split(ref[0])[3].numpy()]],[['Reference clip (first five seconds)']],saved['parents'],root/'outlier_reference.gif',30,'CMU/43/43_03: style reference')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
