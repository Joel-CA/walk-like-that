"""Regression coverage for the native 100STYLE ZIP layout and metadata."""
from pathlib import Path
import numpy as np
import pytest

from walk_like_that.data.preprocess_100style import (
    discover_bvhs, load_frame_cuts, preprocess_100style,
)


@pytest.fixture
def extracted(tmp_path):
    outer = tmp_path / '100STYLE'
    root = outer / '100STYLE'
    hierarchy = '''HIERARCHY
ROOT Hips
{
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Yrotation Xrotation Zrotation
 JOINT Chest
 {
  OFFSET 0 10 0
  CHANNELS 3 Yrotation Xrotation Zrotation
  End Site
  {
   OFFSET 0 10 0
  }
 }
}
MOTION
Frames: 120
Frame Time: 0.016666666666666666
'''
    frames = '\n'.join(f'{frame} 100 0 0 0 0 0 0 0' for frame in range(120))
    for style in ('Normal', 'Aeroplane'):
        directory = root / style
        directory.mkdir(parents=True)
        (directory / f'{style}_FW.bvh').write_text(hierarchy + frames + '\n')
    (root / 'Frame_Cuts.csv').write_text(
        'STYLE_NAME,FW_START,FW_STOP,TR2_START,TR2_STOP\n'
        'Normal,12,108,N/A,N/A\nAeroplane,12,108,N/A,N/A\n'
    )
    metadata = outer / '__MACOSX' / '100STYLE' / 'Normal'
    metadata.mkdir(parents=True)
    (metadata / '._Normal_FW.bvh').write_bytes(b'not a BVH')
    (root / 'Normal' / '._Normal_FW.bvh').write_bytes(b'not a BVH')
    (metadata.parent / 'Frame_Cuts.csv').write_bytes(b'not a CSV')
    return outer


def test_native_layout_cuts_and_holdout(extracted, tmp_path):
    data = preprocess_100style(extracted, tmp_path / 'processed.pkl', holdout_styles=['Aeroplane'])
    assert len(data['motions']) == 2
    assert len(data['train_motions']) == len(data['test_motions']) == 1
    assert data['frame_cuts'] == str(extracted / '100STYLE' / 'Frame_Cuts.csv')
    for motion in data['motions']:
        assert motion['source_start'] == 12 and motion['source_stop'] == 108
        assert motion['source_frames'] == 120 and motion['source_fps'] == 60
        assert motion['global_root_positions'].shape == (48, 3)
        # Trimming is in 60 Hz source frames, before resampling to 30 Hz.
        np.testing.assert_allclose(motion['global_root_positions'][:, 1], np.arange(12, 108, 2) * .01)
    assert data['test_motions'][0]['style_name'] == 'Aeroplane'


def test_canonical_csv_and_explicit_untrimmed(extracted, tmp_path):
    cuts = tmp_path / 'cuts.csv'
    cuts.write_text('filename,start,stop\nNormal_FW.bvh,20,100\nAeroplane_FW.bvh,20,100\n')
    trimmed = preprocess_100style(extracted, tmp_path / 'trimmed.pkl', frame_cuts=cuts)
    assert all(len(m['global_root_positions']) == 40 for m in trimmed['motions'])
    untrimmed = preprocess_100style(extracted, tmp_path / 'all.pkl', no_frame_cuts=True)
    assert untrimmed['frame_cuts'] is None
    assert all(len(m['global_root_positions']) == 60 for m in untrimmed['motions'])


def test_path_case_hint_and_missing_csv(extracted, tmp_path):
    with pytest.raises(ValueError, match='case-sensitive.*100STYLE'):
        discover_bvhs(extracted.with_name('100style'))
    with pytest.raises(ValueError, match='Frame cuts file does not exist'):
        preprocess_100style(extracted, tmp_path / 'out.pkl', frame_cuts=tmp_path / 'missing.csv')


def test_missing_cuts_do_not_silently_keep_tposes(extracted, tmp_path):
    cuts = tmp_path / 'partial.csv'
    cuts.write_text('filename,start,stop\nNormal_FW.bvh,20,100\n')
    with pytest.raises(ValueError, match='Missing frame cuts.*Aeroplane_FW'):
        preprocess_100style(extracted, tmp_path / 'out.pkl', frame_cuts=cuts)


@pytest.mark.parametrize('contents,message', [
    ('STYLE_NAME,FW_START,FW_STOP\nNormal,N/A,90\n', 'invalid frame range'),
    ('STYLE_NAME,FW_START\nNormal,10\n', 'paired'),
    ('filename,start,stop\nNormal_FW.bvh,90,10\n', 'invalid frame range'),
    ('filename,start,stop\nNormal_FW.bvh,10,90\nNormal_FW.bvh,10,90\n', 'duplicate'),
])
def test_invalid_cut_metadata(tmp_path, contents, message):
    cuts = tmp_path / 'cuts.csv'
    cuts.write_text(contents)
    with pytest.raises(ValueError, match=message):
        load_frame_cuts(cuts)


def test_uppercase_extension_and_ambiguous_cuts(extracted, tmp_path):
    source = extracted / '100STYLE' / 'Normal' / 'Normal_FW.bvh'
    source.rename(source.with_suffix('.BVH'))
    assert len(discover_bvhs(extracted)) == 2
    other = extracted / 'another'
    other.mkdir()
    (other / 'Frame_Cuts.csv').write_text('filename,start,stop\nNormal_FW.bvh,10,90\n')
    with pytest.raises(ValueError, match='Multiple Frame_Cuts.csv'):
        preprocess_100style(extracted, tmp_path / 'out.pkl')


def test_cut_outside_source_frames(extracted, tmp_path):
    cuts = extracted / '100STYLE' / 'Frame_Cuts.csv'
    cuts.write_text('STYLE_NAME,FW_START,FW_STOP\nNormal,10,130\nAeroplane,10,130\n')
    with pytest.raises(ValueError, match='120 source frames'):
        preprocess_100style(extracted, tmp_path / 'out.pkl')
