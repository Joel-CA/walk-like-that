"""Keyboard-controlled kinematic generation with selectable motion references."""
import argparse
import pickle
from pathlib import Path
import time
import torch
from ..train_diffusion import load_checkpoint
from ..demo import motion_features
from .streaming import StreamingRollout
from .style_interpolation import slerp


def resolve_style(labels, text):
    """Accept a full name or an unambiguous prefix, ignoring case."""
    name = text.strip().casefold()
    exact = [i for i, label in enumerate(labels) if label.casefold() == name]
    matches = exact or [i for i, label in enumerate(labels) if name and label.casefold().startswith(name)]
    if len(matches) != 1:
        raise ValueError('Enter a full style name or unique prefix (use --list-styles to list names).')
    return matches[0]


def update_command(command, key):
    mapping = {'w': (0, .2), 's': (0, -.2), 'a': (1, .1), 'd': (1, -.1),
               'q': (2, .2), 'e': (2, -.2)}
    if key == ' ':
        command.zero_()
    elif key in mapping:
        i, delta = mapping[key]
        limits = ((0., 1.2), (-.3, .3), (-.6, .6))
        command[i] = (command[i]+delta).clamp(*limits[i])


def interactive(checkpoint, data, device='auto', style='Neutral', reference_file=None,
                style_b=None, blend=0., external_reference=None):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import TextBox, Button, Slider
    if not 0 <= blend <= 1:
        raise ValueError('Blend must be in [0, 1]')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, diffusion, saved = load_checkpoint(checkpoint, device)
    model.eval()
    with open(data, 'rb') as handle:
        dataset = pickle.load(handle)
    if dataset['joint_names'] != saved['joint_names'] or dataset['parent_indices'] != saved['parents']:
        raise ValueError('Dataset and checkpoint skeletons differ')
    c = model.config
    labels = list(dataset['styles'])
    external = {}
    for filename in external_reference or []:
        from ..data.external_reference import load_reference
        label = Path(filename).stem
        if any(label.casefold() == known.casefold() for known in labels):
            raise ValueError(f'External reference name collides with another style: {label}')
        external[label] = (load_reference(filename, saved).to(device), filename)
        labels.append(label)
    selection = [resolve_style(labels, style), resolve_style(labels, style_b or style)]
    if reference_file and labels[selection[0]] in external:
        raise ValueError('--reference-file selects dataset clips; omit it for an external starting style')
    blend_weight = [float(blend)]
    references, latents, sources = [], [], []
    # Prefer forward-walking examples; display the exact conditioning clip.
    with torch.inference_mode():
        for label in labels:
            if label in external:
                reference, filename = external[label]
                references.append(reference)
                latents.append(model.encode_style(reference[None]))
                sources.append(filename)
                continue
            choices = [m for m in dataset['motions'] if m['style_name'] == label
                       and len(m['global_root_positions']) >= max(c.style_min, c.past_frames)]
            if not choices:
                raise ValueError(f'No sufficiently long reference for {label}')
            motion = next((m for m in choices if Path(m.get('filename', '')).stem.endswith('_FW')), choices[0])
            if reference_file and label == labels[selection[0]]:
                matches = [m for m in choices if m.get('filename') == reference_file]
                if len(matches) != 1:
                    raise ValueError('--reference-file must exactly match a dataset filename for the starting style')
                motion = matches[0]
            reference = motion_features(motion, saved['parents'], length=c.style_max).to(device)
            references.append(reference)
            latents.append(model.encode_style(reference[None]))
            sources.append(motion.get('filename', label))
    seed_style = 'Neutral' if labels[selection[0]] in external else labels[selection[0]]
    seed_motion = next(m for m in dataset['motions'] if m['style_name'] == seed_style
                       and len(m['global_root_positions']) >= c.past_frames)
    seed = motion_features(seed_motion, saved['parents'], length=c.past_frames, anchor=c.past_frames-1).to(device)
    command = torch.tensor([.8, 0., 0.], device=device)
    stream = StreamingRollout(model, diffusion, seed)
    state = stream.state
    paused = [False]
    active = [selection[0], selection[1], blend_weight[0]]
    last_pose = [model.layout.split(seed)[3][-1].cpu().numpy()]
    generation_fps = [0.]
    figure = plt.figure(figsize=(11, 8))
    handler = getattr(figure.canvas.manager, 'key_press_handler_id', None)
    if handler is not None:
        figure.canvas.mpl_disconnect(handler)
    axes = figure.add_axes([.03, .34, .94, .50], projection='3d')
    axes.view_init(elev=18, azim=-65)
    axes.set_box_aspect((2.4, 2.4, 2.5))
    lines = [axes.plot([], [], [], lw=2)[0] for _ in saved['parents'][1:]]
    status = figure.text(.05, .29, '', fontsize=9)
    figure.text(.05, .02, 'Click the plot to steer: W/S speed • A/D strafe • Q/E turn • Space stop\n'
                '←/→ style A • [/] blend • P pause • R reset • Esc close | Speeds persist until changed. Kinematic, no physics.', fontsize=10)
    textbox = TextBox(figure.add_axes([.12, .22, .42, .04]), 'Style A: ', initial=labels[selection[0]])
    textbox_b = TextBox(figure.add_axes([.12, .16, .42, .04]), 'Style B: ', initial=labels[selection[1]])
    previous = Button(figure.add_axes([.57, .22, .11, .04]), 'Previous A')
    following = Button(figure.add_axes([.69, .22, .11, .04]), 'Next A')
    previous_b = Button(figure.add_axes([.57, .16, .11, .04]), 'Previous B')
    following_b = Button(figure.add_axes([.69, .16, .11, .04]), 'Next B')
    pause_button = Button(figure.add_axes([.81, .22, .12, .04]), 'Pause/play')
    slider = Slider(figure.add_axes([.15, .09, .65, .025]), 'A → B', 0., 1., valinit=blend, valfmt='%.2f')

    def select(text, slot=0):
        try:
            selection[slot] = resolve_style(labels, text)
            status.set_text(f'Selected {labels[selection[slot]]}; applies after the buffered frames. Click plot to steer.')
        except ValueError as error:
            status.set_text(str(error))
        figure.canvas.draw_idle()

    def cycle(delta, slot=0):
        (textbox, textbox_b)[slot].set_val(labels[(selection[slot]+delta) % len(labels)])

    def set_blend(value):
        blend_weight[0] = float(value)
        status.set_text(f'Requested blend: A {1-value:.0%} / B {value:.0%}; applies after buffered frames.')
        figure.canvas.draw_idle()

    def toggle(_=None):
        paused[0] = not paused[0]

    def key(event):
        # Text entry must never steer or close the viewer.
        if textbox.capturekeystrokes or textbox_b.capturekeystrokes:
            return
        name = (event.key or '').lower()
        if name in ('left', 'right'):
            cycle(1 if name == 'right' else -1)
        elif name in ('[', ']'):
            slider.set_val(max(0., min(1., blend_weight[0]+(.05 if name == ']' else -.05))))
        elif name == 'p':
            toggle()
        elif name == 'r':
            stream.reset(); last_pose[0] = model.layout.split(seed)[3][-1].cpu().numpy()
        elif name == 'escape':
            plt.close(figure)
        else:
            update_command(command, name)

    textbox.on_submit(select)
    textbox_b.on_submit(lambda text: select(text, 1))
    slider.on_changed(set_blend)
    previous_b.on_clicked(lambda _: cycle(-1, 1))
    following_b.on_clicked(lambda _: cycle(1, 1))
    previous.on_clicked(lambda _: cycle(-1))
    following.on_clicked(lambda _: cycle(1))
    pause_button.on_clicked(toggle)
    figure.canvas.mpl_connect('key_press_event', key)

    @torch.inference_mode()
    def draw(_):
        if not paused[0]:
            index, index_b = selection
            weight = blend_weight[0]
            latent = slerp(latents[index], latents[index_b], weight)
            started = time.perf_counter()
            frame = stream.step(command, latent, (index, index_b, weight))
            if stream.generated_this_step:
                generation_fps[0] = (c.future_frames-c.overlap)/max(1e-6, time.perf_counter()-started)
            active[:] = stream.active_tag
            last_pose[0] = model.layout.split(frame)[3].cpu().numpy()
        pose = last_pose[0]
        for j, line in enumerate(lines, 1):
            line.set_data_3d(*pose[[saved['parents'][j], j]].T)
        center = pose[0]
        axes.set(xlim=(center[0]-1.2, center[0]+1.2), ylim=(center[1]-1.2, center[1]+1.2), zlim=(0, 2.5))
        vx, vy, yaw = command.tolist()
        axes.set_title(f'{labels[active[0]]} {1-active[2]:.0%} + {labels[active[1]]} {active[2]:.0%} | {"PAUSED" if paused[0] else "PLAYING"}\n'
                       f'Forward {vx:.1f} m/s • lateral {vy:.1f} m/s • turn {yaw:.1f} rad/s | {device}')
        # Keep user-facing source information tied to the motion actually displayed.
        figure.suptitle(f'A: {sources[active[0]]}\nB: {sources[active[1]]}\nGeneration throughput: {generation_fps[0]:.1f} frames/s', fontsize=9)
        return lines

    animation = FuncAnimation(figure, draw, interval=1000/c.fps, cache_frame_data=False)
    # Matplotlib widgets need strong references for their callbacks to survive.
    animation.demo_widgets = (textbox, previous, following, pause_button, textbox_b, slider, previous_b, following_b)
    animation.demo_controls = dict(key=key, select=select, command=command, selection=selection,
                                   state=state, stream=stream, paused=paused, blend=blend_weight, active=active)
    plt.show()
    return animation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint')
    parser.add_argument('--data', required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--style', default='Neutral', help='Endpoint A style')
    parser.add_argument('--style-b', help='Endpoint B style (defaults to A)')
    parser.add_argument('--blend', type=float, default=0., help='SLERP weight: 0=A, 1=B')
    parser.add_argument('--reference-file', help='Exact dataset filename for the starting style reference')
    parser.add_argument('--external-reference', action='append', help='Imported reference NPZ; repeat for multiple styles. Select by filename stem.')
    parser.add_argument('--list-styles', action='store_true')
    args = vars(parser.parse_args())
    if args.pop('list_styles'):
        with open(args['data'], 'rb') as handle:
            print('\n'.join(pickle.load(handle)['styles']))
        return
    if not args['checkpoint']:
        parser.error('--checkpoint is required unless --list-styles is used')
    interactive(**args)


if __name__ == '__main__':
    main()
