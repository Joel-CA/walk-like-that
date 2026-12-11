"""Render frame-synchronized video and exported world-body reconstruction."""
import argparse
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

PARENTS = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
AXES = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, help='Same normalized video used by the extractor')
    parser.add_argument('--motion', required=True, help='smpl_world_v1 export')
    parser.add_argument('--output', required=True, help='New MP4 path')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    with np.load(args.motion, allow_pickle=False) as data:
        if str(data['format']) != 'smpl_world_v1' or str(data['coordinates']) != 'x-left_y-up_z-forward_meters':
            raise ValueError('Unsupported world-motion format')
        rest, rotations, root = data['rest_joints'], data['global_rotations'], data['root_positions']
        fps = float(data['fps'])
    positions = [root]
    for joint, parent in enumerate(PARENTS[1:], 1):
        positions.append(positions[parent] + (rotations[:, parent] @ (rest[joint]-rest[parent])[:, None]).squeeze(-1))
    positions = np.stack(positions, axis=1) @ AXES.T
    root_rotation = AXES @ rotations[0, 0] @ AXES.T
    yaw = np.arctan2(root_rotation[1, 0], root_rotation[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    positions = positions @ np.array([[c,-s,0],[s,c,0],[0,0,1]])
    positions[:, :, :2] -= positions[:, :1, :2]
    positions[:, :, 2] -= positions[:, [10,11], 2].min()
    if not np.isfinite(positions).all():
        raise ValueError('Nonfinite reconstructed positions')
    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS)-fps) > .001:
        raise ValueError('Use the normalized extraction video with matching FPS')
    if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(positions):
        raise ValueError('Video and extracted motion frame counts differ')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(5.4,5.4), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, projection='3d')
    extent = max(1., float(np.abs(positions[:, :, :2]).max())*1.1)
    ax.set(xlim=(-extent,extent), ylim=(-extent,extent), zlim=(0,max(2.1,float(positions[:,:,2].max())+.1)))
    ax.set_box_aspect((2*extent,2*extent,2.1));ax.view_init(elev=15,azim=-65)
    ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([])
    left={1,4,7,10,13,16,18,20};right={2,5,8,11,14,17,19,21}
    lines=[]
    for j in range(1,22):
        color='#c64949' if j in left else '#3186bd' if j in right else '#555555'
        lines.append(ax.plot([],[],[],color=color,lw=3,marker='o',markersize=3)[0])
    fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
    ffmpeg = str(Path(sys.executable).parent/'ffmpeg')
    # One composed stream guarantees synchronized playback and seeking.
    process = subprocess.Popen([ffmpeg,'-nostdin','-v','error','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1500x620','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','20',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(output)], stdin=subprocess.PIPE)
    try:
        for frame, pose in enumerate(positions):
            ok, image = capture.read()
            if not ok: raise ValueError(f'Video ended at frame {frame}')
            image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
            h,w=image.shape[:2];scale=min(960/w,540/h)
            image=cv2.resize(image,(round(w*scale),round(h*scale)))
            composed=np.full((620,1500,3),255,np.uint8)
            y=60+(540-image.shape[0])//2;x=(960-image.shape[1])//2
            composed[y:y+image.shape[0],x:x+image.shape[1]]=image
            for j,line in enumerate(lines,1):line.set_data_3d(*pose[[PARENTS[j],j]].T)
            canvas.draw();composed[60:600,960:1500]=np.asarray(canvas.buffer_rgba())[:,:,:3]
            for text,point,size in [
                ('Original video (normalized to 30 fps)',(20,32),.8),
                ('GVHMR: extracted 3D body',(980,32),.75),
                (f'Frame {frame:03d} | {frame/fps:.2f} s',(20,610),.55),
                ('Root-centered view | red: left | blue: right',(980,610),.5)]:
                cv2.putText(composed,text,point,cv2.FONT_HERSHEY_SIMPLEX,size,(35,35,35),1,cv2.LINE_AA)
            process.stdin.write(composed.tobytes())
        process.stdin.close()
        if process.wait():raise RuntimeError('Video encoding failed')
    finally:
        capture.release()
        if process.poll() is None:
            process.stdin.close();process.terminate();process.wait()
    print(f'{output}: {len(positions)} synchronized frames at {fps:g} fps')

if __name__ == '__main__':
    main()
