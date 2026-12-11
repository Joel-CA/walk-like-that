"""Normalize video, run pinned GVHMR, export motion, and import into WLT."""
import argparse
from pathlib import Path
import subprocess
import shutil
import sys
import hashlib
import json
import os

ROOT=Path(__file__).resolve().parents[2]
GVHMR=ROOT/'external/GVHMR'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',required=True)
    p.add_argument('--pose-python',required=True,help='Python executable in the separate GVHMR environment')
    p.add_argument('--checkpoint',default=str(ROOT/'checkpoints/epoch_0100.pt'))
    p.add_argument('--output-dir',required=True,help='New output directory; final reference is custom.npz')
    p.add_argument('--static-camera',action='store_true',help='Only if the input camera truly stays fixed')
    p.add_argument('--start',type=float,default=0.)
    p.add_argument('--seconds',type=float,default=4.)
    a=p.parse_args()
    video=Path(a.video).resolve();out=Path(a.output_dir).resolve();checkpoint=Path(a.checkpoint).resolve()
    a.pose_python=str(Path(a.pose_python).expanduser().resolve())
    if not Path(a.pose_python).is_file():p.error('Pose interpreter not found')
    if not video.is_file():p.error(f'Video not found: {video}')
    if not checkpoint.is_file():p.error(f'Checkpoint not found: {checkpoint}')
    if out.exists():p.error('Use a new output directory (prevents stale upstream caches)')
    # Fail before expensive preprocessing if user-provided upstream assets are absent.
    needed=['body_models/smplx/SMPLX_NEUTRAL.npz',
            'gvhmr/gvhmr_siga24_release.ckpt','hmr2/epoch=10-step=25000.ckpt',
            'vitpose/vitpose-h-multi-coco.pth','yolo/yolov8x.pt']
    missing=[n for n in needed if not (GVHMR/'inputs/checkpoints'/n).is_file()]
    if missing:p.error('Missing GVHMR assets: '+', '.join(missing)+'. See scripts/video_reference/README.md.')
    out.mkdir(parents=True)
    manifest=dict(status='started', source_video=str(video), source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                  gvhmr_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=GVHMR,text=True).strip(),
                  pose_batch_size=int(os.environ.get('WLT_POSE_BATCH_SIZE','1')), static_camera=a.static_camera,
                  start_seconds=a.start, seconds=a.seconds, normalized_fps=30)
    (out/'video_manifest.json').write_text(json.dumps(manifest,indent=2))
    normalized=out/'input_30fps.mp4'
    ffmpeg=shutil.which('ffmpeg') or str(Path(a.pose_python).resolve().parent/'ffmpeg')
    subprocess.run([ffmpeg,'-nostdin','-v','error','-i',str(video),'-vf','fps=30','-an',str(normalized)],check=True)
    args=[a.pose_python,str(ROOT/'scripts/video_reference/run_gvhmr.py'),'--video',str(normalized),'--output_root',str(out/'gvhmr'),'--verbose']
    if a.static_camera:args.append('--static_cam')
    subprocess.run(args,cwd=GVHMR,check=True)
    results=list((out/'gvhmr').rglob('hmr4d_results.pt'))
    if len(results)!=1:raise RuntimeError(f'Expected one prediction, found {len(results)}')
    subprocess.run([a.pose_python,str(ROOT/'scripts/video_reference/export_gvhmr.py'),
                    '--prediction',str(results[0]),'--fps','30','--output',str(out/'smpl_world.npz')],cwd=GVHMR,check=True)
    subprocess.run([sys.executable,'-m','walk_like_that.data.external_reference','--input',str(out/'smpl_world.npz'),
                    '--checkpoint',str(checkpoint),'--output',str(out/'custom.npz'),
                    '--start',str(a.start),'--seconds',str(a.seconds)],cwd=ROOT,check=True)
    manifest.update(status='complete', normalized_sha256=hashlib.sha256(normalized.read_bytes()).hexdigest())
    (out/'video_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'Review {out}/custom.gif, then use --external-reference {out}/custom.npz --style custom')

if __name__=='__main__':main()
