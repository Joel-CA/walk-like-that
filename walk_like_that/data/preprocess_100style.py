"""Preprocess recursively discovered BVHs without assuming a fixed joint count."""
import argparse
import csv
import pickle
from pathlib import Path
from tqdm import tqdm
from .bvh_parser import parse_bvh, bvh_to_joint_data
from .style_list import style_name_from_filename, get_movement_type


def _is_metadata(path):
    return '__MACOSX' in path.parts or any(part.startswith('._') for part in path.parts)


def discover_bvhs(input_dir):
    root = Path(input_dir)
    if not root.is_dir():
        message = f'Input directory does not exist: {root}'
        if root.parent.is_dir():
            matches = [p for p in root.parent.iterdir()
                       if p.is_dir() and p.name.casefold() == root.name.casefold()]
            if matches:
                message += f'. Paths are case-sensitive; did you mean {matches[0]}?'
        raise ValueError(message)
    files = sorted(p for p in root.rglob('*')
                   if p.suffix.lower() == '.bvh' and p.is_file() and not _is_metadata(p))
    if not files:
        raise ValueError(f'No BVH files found under {root}. Extract the 100STYLE ZIP first.')
    return files


def load_frame_cuts(path):
    """Read native STYLE_NAME/*_START/*_STOP or filename,start,stop CSVs.

    Cuts are applied as source-frame [start:stop] slices before resampling,
    consistent with CAMDM's slicing convention. Paired N/A cells mean no clip.
    """
    cuts = {}

    def add(filename, start, stop, line):
        missing = {'', 'N/A'}
        if start.upper() in missing and stop.upper() in missing:
            return
        try:
            start, stop = int(start), int(stop)
        except ValueError as error:
            raise ValueError(f'{path}:{line}: invalid frame range for {filename}') from error
        if not 0 <= start < stop:
            raise ValueError(f'{path}:{line}: invalid frame range [{start}:{stop}] for {filename}')
        if filename in cuts:
            raise ValueError(f'{path}:{line}: duplicate frame cuts for {filename}')
        cuts[filename] = (start, stop)

    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        headers = {name.strip() for name in reader.fieldnames or []}
        native = 'STYLE_NAME' in headers
        movements = sorted(name[:-6] for name in headers if name.endswith('_START'))
        if native:
            if not movements or any(f'{movement}_STOP' not in headers for movement in movements):
                raise ValueError(f'{path}: expected paired <movement>_START/<movement>_STOP columns')
        elif not {'filename', 'start', 'stop'} <= headers:
            raise ValueError(f'{path}: expected STYLE_NAME and movement cut columns, or filename,start,stop')
        for line, values in enumerate(reader, 2):
            if None in values or any(value is None for value in values.values()):
                raise ValueError(f'{path}:{line}: CSV row has the wrong number of fields')
            row = {key.strip(): value.strip() for key, value in values.items()}
            if native:
                if not row['STYLE_NAME']:
                    raise ValueError(f'{path}:{line}: missing STYLE_NAME')
                for movement in movements:
                    add(f'{row["STYLE_NAME"]}_{movement}.bvh',
                        row[f'{movement}_START'], row[f'{movement}_STOP'], line)
            else:
                if not row['filename']:
                    raise ValueError(f'{path}:{line}: missing filename')
                add(row['filename'], row['start'], row['stop'], line)
    if not cuts:
        raise ValueError(f'{path}: no usable frame cuts')
    return cuts


def preprocess_100style(input_dir, output_path, fps=30, movement_types=None,
                        holdout_styles=(), frame_cuts=None, position_scale=0.01,
                        no_frame_cuts=False):
    root = Path(input_dir)
    files = discover_bvhs(root)
    if movement_types:
        movement_types = {movement.upper() for movement in movement_types}
        files = [p for p in files if get_movement_type(p.name) in movement_types]
    if not files:
        raise ValueError('No BVH files match the requested movement types')
    if frame_cuts and no_frame_cuts:
        raise ValueError('Use either frame_cuts or no_frame_cuts, not both')
    if frame_cuts is None and not no_frame_cuts:
        candidates = sorted(p for p in root.rglob('*')
                            if p.name.casefold() == 'frame_cuts.csv' and p.is_file() and not _is_metadata(p))
        if len(candidates) > 1:
            raise ValueError('Multiple Frame_Cuts.csv files found; select one with --frame-cuts')
        if candidates:
            frame_cuts = candidates[0]
    if frame_cuts is not None and not Path(frame_cuts).is_file():
        raise ValueError(f'Frame cuts file does not exist: {frame_cuts}. '
                         'Use the supplied Frame_Cuts.csv or omit --frame-cuts to discover it automatically.')
    cuts = load_frame_cuts(frame_cuts) if frame_cuts is not None else {}
    # Match extension case without changing style identities.
    cuts = {Path(name).stem: interval for name, interval in cuts.items()}
    missing = [p.name for p in files if cuts and p.stem not in cuts]
    if missing:
        raise ValueError(f'Missing frame cuts for {len(missing)} selected BVHs: {", ".join(missing[:5])}')
    print(f'Found {len(files)} BVH files under {root}')
    print(f'Frame cuts: {frame_cuts}' if cuts else 'Frame cuts: disabled or not found; preserving all source frames')
    motions, topology = [], None
    for path in tqdm(files, desc='BVH'):
        bvh = parse_bvh(path)
        source_frames, source_fps = bvh.num_frames, 1 / bvh.frame_time
        start, stop = cuts.get(path.stem, (0, source_frames))
        if cuts:
            if not 0 <= start < stop <= bvh.num_frames:
                raise ValueError(f'Invalid frame cut [{start}:{stop}] for {path.name}: {source_frames} source frames')
            bvh.channel_data = bvh.channel_data[start:stop]
            bvh.root_positions = bvh.root_positions[start:stop]
            bvh.local_rotations_euler = bvh.local_rotations_euler[start:stop]
            bvh.num_frames = stop - start
        if bvh.num_frames < 2:
            continue
        motion = bvh_to_joint_data(bvh, fps, position_scale)
        if len(motion['global_root_positions']) < 31:
            continue
        signature = (motion['joint_names'], motion['parent_indices'])
        if topology is not None and signature != topology:
            raise ValueError(f'Inconsistent skeleton in {path}; retarget before preprocessing')
        topology = signature
        motion.update(style_name=style_name_from_filename(path), filename=str(path.relative_to(root)),
                      source_frames=source_frames, source_fps=source_fps,
                      source_start=start, source_stop=stop)
        motions.append(motion)
    if not motions:
        raise ValueError('No usable motions after filtering')
    styles = sorted({m['style_name'] for m in motions})
    unknown = set(holdout_styles) - set(styles)
    if unknown:
        raise ValueError(f'Unknown holdout styles: {sorted(unknown)}')
    for m in motions:
        m['style'] = styles.index(m['style_name'])
    data = dict(version=2, motions=motions, fps=fps, joint_names=topology[0],
                parent_indices=topology[1], styles=styles, holdout_styles=list(holdout_styles),
                frame_cuts=str(frame_cuts) if frame_cuts is not None else None,
                train_motions=[m for m in motions if m['style_name'] not in holdout_styles],
                test_motions=[m for m in motions if m['style_name'] in holdout_styles])
    if not data['train_motions']:
        raise ValueError('Holdout leaves no training motions')
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'wb') as handle:
        pickle.dump(data, handle, protocol=4)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', '--input_dir', required=True)
    parser.add_argument('--output-path', '--output_path', default='data/100style.pkl')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--movement-types', nargs='+')
    parser.add_argument('--holdout-styles', nargs='*', default=[])
    cuts_group = parser.add_mutually_exclusive_group()
    cuts_group.add_argument('--frame-cuts', help='Native Frame_Cuts.csv or filename,start,stop CSV; discovered automatically if omitted')
    cuts_group.add_argument('--no-frame-cuts', action='store_true', help='Explicitly keep untrimmed source clips')
    parser.add_argument('--position-scale', type=float, default=0.01)
    args = vars(parser.parse_args())
    try:
        data = preprocess_100style(**args)
    except ValueError as error:
        parser.error(str(error))
    print(f"Saved {len(data['motions'])} motions, {len(data['styles'])} styles "
          f"({len(data['train_motions'])} train, {len(data['test_motions'])} held out) to {args['output_path']}")


if __name__ == '__main__':
    main()
