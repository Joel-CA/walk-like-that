"""Upstream GVHMR inference with small image batches, without mesh rendering.

Does not edit the pinned submodule. Splits only independent image-model calls;
keeps temporal GVHMR inference and flip-test augmentation intact.
"""
import gc
import os
from pathlib import Path
import runpy
import torch


def main():
    from hmr4d.utils.preproc.vitfeat_extractor import Extractor, get_batch
    from hmr4d.utils.preproc.vitpose import VitPoseExtractor
    batch=int(os.environ.get('WLT_POSE_BATCH_SIZE','1'))
    if batch<1:raise ValueError('WLT_POSE_BATCH_SIZE must be positive')
    def bounded(original):
        def extract(self,video_path,bbx_xys,img_ds=.5):
            if isinstance(video_path,str):imgs,boxes=get_batch(video_path,bbx_xys,img_ds=img_ds)
            else:imgs,boxes=video_path,bbx_xys
            parts=[]
            for start in range(0,len(imgs),batch):
                with torch.inference_mode():
                    part=original(self,imgs[start:start+batch],boxes[start:start+batch],img_ds=img_ds)
                parts.append(part.cpu())
            result=torch.cat(parts)
            # Upstream deletes each extractor immediately after this call.
            if hasattr(self,'pose'):self.pose.cpu()
            if hasattr(self,'extractor'):self.extractor.cpu()
            gc.collect();torch.cuda.empty_cache()
            return result
        return extract
    VitPoseExtractor.extract=bounded(VitPoseExtractor.extract)
    Extractor.extract_video_features=bounded(Extractor.extract_video_features)
    api=runpy.run_path('tools/demo/demo.py',run_name='wlt_gvhmr_upstream')
    cfg=api['parse_args_to_cfg']()
    api['run_preprocess'](cfg)
    data=api['load_data_dict'](cfg)
    model=api['hydra'].utils.instantiate(cfg.model,_recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    model.eval().cuda()
    with torch.inference_mode():pred=model.predict(data,static_cam=cfg.static_cam)
    torch.save(api['detach_to_cpu'](pred),cfg.paths.hmr4d_results)
    print('Saved world motion:',cfg.paths.hmr4d_results,flush=True)

if __name__=='__main__':main()
