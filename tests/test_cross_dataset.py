"""Unit tests for AMASS dataset and cross-dataset integration."""
from pathlib import Path
import shutil
import json
import numpy as np
import pytest
import torch

from walk_like_that.config.default import Config
from walk_like_that.data.dataset import (
    AMASSDataset,
    CrossMotionDataset,
    MotionDataset,
    collate_motion,
    create_cross_loader,
)
from walk_like_that.data.preprocess_100style import preprocess_100style
from walk_like_that.data.preprocess_amass import CANONICAL_OFFSETS, CANONICAL_PARENTS, CANONICAL_NAMES, FORMAT, ADAPTER, file_hash
from walk_like_that.models.diffusion_model import MotionModel
from walk_like_that.models.losses import motion_loss

EXAMPLE = Path(__file__).parents[1] / 'external/CAMDM/Unity/Assets/Resources/example.bvh'


@pytest.fixture
def tiny_config():
    return Config(
        latent_dim=32,
        ff_size=64,
        num_layers=1,
        num_heads=4,
        dropout=0.0,
        past_frames=3,
        future_frames=6,
        overlap=1,
        style_min=6,
        style_max=12,
        diffusion_steps=3,
        batch_size=2,
        epochs=1,
    )


@pytest.fixture
def processed(tmp_path):
    source = tmp_path / 'bvh'
    source.mkdir()
    shutil.copy(EXAMPLE, source / 'Normal_FW.bvh')
    shutil.copy(EXAMPLE, source / 'Aeroplane_BW.bvh')
    output = tmp_path / 'data.pkl'
    preprocess_100style(source, output, holdout_styles=['Aeroplane'])
    return output


def _create_synthetic_amass_npz(path: Path, num_frames: int = 60) -> Path:
    # 23 joints, identity quaternions (w=1, x=0, y=0, z=0)
    quats = np.zeros((num_frames, 23, 4), dtype=np.float32)
    quats[:, :, 0] = 1.0  # w=1
    root = np.zeros((num_frames, 3), dtype=np.float32)
    root[:, 0] = np.linspace(0, 1.0, num_frames)  # x translation
    dummy_feat = np.zeros((num_frames, 348), dtype=np.float32)

    np.savez_compressed(
        path,
        local_quaternions=quats,
        global_root_positions=root,
        features=dummy_feat,
        fps=30, format=FORMAT, adapter=ADAPTER,
        joint_names=CANONICAL_NAMES, parents=CANONICAL_PARENTS, offsets=CANONICAL_OFFSETS,
        target_frames=num_frames,
    )
    files=sorted(path.parent.glob('*.npz'))
    entries=[]
    for f in files:
        with np.load(f) as d: n=len(d['global_root_positions'])
        entries.append(dict(path=f.name,sha256=file_hash(f),frames=n))
    (path.parent/'manifest.json').write_text(json.dumps(dict(format=FORMAT,status='complete',fps=30,entries=entries)))
    return path


def test_amass_dataset_in_memory(tiny_config):
    num_frames = 50
    quats = np.zeros((num_frames, 23, 4), dtype=np.float32)
    quats[:, :, 0] = 1.0
    root = np.zeros((num_frames, 3), dtype=np.float32)
    root[:, 0] = np.linspace(0, 1.0, num_frames)

    motions = [{
        'local_joint_rotations': quats,
        'global_root_positions': root,
        'offsets': CANONICAL_OFFSETS,
    }]

    ds = AMASSDataset(config=tiny_config, motions=motions, stride=5)
    assert len(ds) > 0
    sample = ds[0]

    assert sample['past'].shape == (3, 348)
    assert sample['future'].shape == (6, 348)
    assert 6 <= sample['style'].shape[0] <= 12
    assert sample['style'].shape[1] == 348
    assert sample['trajectory'].shape == (6, 4)
    assert sample['offsets'].shape == (23, 3)

    # Style conditioning flags
    assert sample['label'].item() == -1
    assert sample['dataset_id'].item() == 1
    assert sample['is_styled'].item() is False
    assert sample['has_style_label'].item() is False
    assert sample['style_conditioned'].item() is True


def test_amass_dataset_from_files(tiny_config, tmp_path):
    _create_synthetic_amass_npz(tmp_path / "trial_01.npz", num_frames=50)
    _create_synthetic_amass_npz(tmp_path / "trial_02.npz", num_frames=60)

    # Lazy file reading mode
    ds_lazy = AMASSDataset(path=tmp_path, config=tiny_config, stride=10, cache_in_memory=False)
    assert len(ds_lazy) > 0
    sample = ds_lazy[0]
    assert sample['past'].shape == (3, 348)
    assert sample['dataset_id'].item() == 1

    # In-memory cached mode
    ds_mem = AMASSDataset(path=tmp_path, config=tiny_config, stride=10, cache_in_memory=True)
    assert len(ds_mem) == len(ds_lazy)
    sample_mem = ds_mem[0]
    assert sample_mem['past'].shape == (3, 348)
    assert sample_mem['is_styled'].item() is False


def test_cross_dataset_concat_and_balanced(processed, tiny_config, tmp_path):
    ds_style = MotionDataset(processed, tiny_config)
    _create_synthetic_amass_npz(tmp_path / "amass_01.npz", num_frames=50)
    ds_amass = AMASSDataset(path=tmp_path, config=tiny_config, stride=5)

    # 1. Concat mode
    ds_concat = CrossMotionDataset(ds_style, ds_amass, sampling_mode='concat')
    assert len(ds_concat) == len(ds_style) + len(ds_amass)
    s_first = ds_concat[0]
    assert s_first['dataset_id'].item() == 0  # 100STYLE
    assert s_first['is_styled'].item() is True
    assert s_first['has_style_label'].item() is True

    s_amass = ds_concat[len(ds_style)]
    assert s_amass['dataset_id'].item() == 1  # AMASS
    assert s_amass['is_styled'].item() is False
    assert s_amass['label'].item() == -1

    # 2. Balanced mode (1:1 interleaved)
    ds_balanced = CrossMotionDataset(ds_style, ds_amass, sampling_mode='balanced')
    assert len(ds_balanced) == 2 * len(ds_style)
    # Even index -> 100STYLE
    assert ds_balanced[0]['dataset_id'].item() == 0
    # Odd index -> AMASS
    assert ds_balanced[1]['dataset_id'].item() == 1

    # 3. Ratio mode
    ds_ratio = CrossMotionDataset(ds_style, ds_amass, sampling_mode='ratio', amass_ratio=0.5)
    assert len(ds_ratio) > 0


def test_cross_dataset_loader_and_model_forward_backward(processed, tiny_config, tmp_path):
    ds_style = MotionDataset(processed, tiny_config)
    _create_synthetic_amass_npz(tmp_path / "amass_01.npz", num_frames=60)
    ds_amass = AMASSDataset(path=tmp_path, config=tiny_config, stride=5)

    cross_ds = CrossMotionDataset(ds_style, ds_amass, sampling_mode='balanced')
    loader = create_cross_loader(cross_ds, batch_size=4, shuffle=False, drop_last=False)

    batch = next(iter(loader))
    assert 'dataset_id' in batch
    assert 'is_styled' in batch
    assert 'has_style_label' in batch
    assert 'style_conditioned' in batch
    assert batch['dataset_id'].shape == (4,)
    # Balanced mode interleaves style (0) and amass (1)
    assert (batch['dataset_id'] == 0).sum().item() == 2
    assert (batch['dataset_id'] == 1).sum().item() == 2

    # Forward + backward with MotionModel
    model = MotionModel(len(cross_ds.parents), tiny_config)
    times = torch.randint(tiny_config.diffusion_steps, (4,))
    pred = model(batch['future'], times, batch['past'], batch['trajectory'], batch['style'], batch['style_mask'])
    losses = motion_loss(pred, batch['future'], cross_ds.layout, batch['offsets'], cross_ds.parents, tiny_config)

    assert torch.isfinite(losses['loss'])
    losses['loss'].backward()
    assert model.future.weight.grad is not None
    assert model.future.weight.grad.abs().sum() > 0


def test_train_diffusion_parser_amass_args():
    from walk_like_that.train_diffusion import build_parser

    parser = build_parser()
    args = parser.parse_args([
        '--data', 'data.pkl',
        '--amass-data-path', '/scratch1/amass',
        '--dataset-sampling-mode', 'ratio',
        '--amass-ratio', '0.4',
        '--amass-stride', '8',
        '--amass-cache-in-memory',
    ])
    assert args.amass_data_path == '/scratch1/amass'
    assert args.dataset_sampling_mode == 'ratio'
    assert args.amass_ratio == 0.4
    assert args.amass_stride == 8
    assert args.amass_cache_in_memory is True


def test_train_diffusion_with_amass(processed, tiny_config, tmp_path):
    from walk_like_that.train_diffusion import train, load_checkpoint

    amass_dir = tmp_path / 'amass'
    amass_dir.mkdir()
    _create_synthetic_amass_npz(amass_dir / "amass_01.npz", num_frames=50)
    _create_synthetic_amass_npz(amass_dir / "amass_02.npz", num_frames=50)

    out_dir = tmp_path / 'diffusion_out'
    ckpt_path = train(
        data=processed,
        output=out_dir,
        config=tiny_config,
        device='cpu',
        max_steps=2,
        amass_data_path=amass_dir,
        dataset_sampling_mode='balanced',
        amass_stride=5,
    )

    assert Path(ckpt_path).exists()
    model, diffusion, saved = load_checkpoint(ckpt_path)
    assert model is not None
    assert diffusion is not None
    assert saved['step'] == 2
    assert saved['joint_protocol']['sampler']=='epoch_random_cycles_v2'
    assert saved['diagnostic_only']
    with pytest.raises(ValueError,match='joint-data provenance'):
        train(data=processed,output=out_dir,config=tiny_config,device='cpu',resume=ckpt_path,
              amass_data_path=amass_dir,amass_stride=6,preview_every=0)
    with pytest.raises(ValueError,match='joint-data provenance'):
        train(data=processed,output=out_dir,config=tiny_config,device='cpu',resume=ckpt_path,preview_every=0)


def test_old_cache_rejected(tmp_path,tiny_config):
    np.savez(tmp_path/'old.npz',global_root_positions=np.zeros((60,3)))
    with pytest.raises(ValueError,match='manifest'):AMASSDataset(path=tmp_path,config=tiny_config)


def test_cache_mutation_rejected(tmp_path,tiny_config):
    f=_create_synthetic_amass_npz(tmp_path/'trial.npz')
    with f.open('ab') as h:h.write(b'changed')
    with pytest.raises(ValueError,match='checksum'):AMASSDataset(path=tmp_path,config=tiny_config)


def test_sampler_epoch_coverage(processed,tiny_config,tmp_path):
    style=MotionDataset(processed,tiny_config)
    _create_synthetic_amass_npz(tmp_path/'amass.npz',num_frames=60)
    amass=AMASSDataset(path=tmp_path,config=tiny_config)
    for mode in ('balanced','ratio'):
        ds=CrossMotionDataset(style,amass,sampling_mode=mode,amass_ratio=.5)
        first=ds.schedule.copy();n=len(style)
        assert sorted(first[first<n])==list(range(n))
        assert set(first[first>=n]-n)==set(range(len(amass)))
        ds.set_epoch(1);assert not np.array_equal(first,ds.schedule)
        ds.set_epoch(0);np.testing.assert_array_equal(first,ds.schedule)


def test_sampler_reaches_beyond_style_length(processed,tiny_config,tmp_path):
    style=MotionDataset(processed,tiny_config)
    _create_synthetic_amass_npz(tmp_path/'long.npz',num_frames=12000)
    amass=AMASSDataset(path=tmp_path,config=tiny_config)
    ds=CrossMotionDataset(style,amass,sampling_mode='balanced')
    n=len(style)
    assert len(amass)>n
    assert (ds.schedule[1::2]-n).max()>=n
    assert len(set(ds.schedule[1::2]))==n


@pytest.mark.parametrize('field,value,match',[
    ('fps',20,'FPS'),('offsets',np.zeros((23,3)),'offsets'),
    ('local_quaternions',np.zeros((60,23,4)),'quaternions'),
])
def test_cache_metadata_rejected(tmp_path,tiny_config,field,value,match):
    f=_create_synthetic_amass_npz(tmp_path/'trial.npz')
    with np.load(f) as d:values={k:d[k] for k in d.files}
    values[field]=value;np.savez(f,**values)
    m=json.loads((tmp_path/'manifest.json').read_text());m['entries'][0]['sha256']=file_hash(f)
    (tmp_path/'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match=match):AMASSDataset(path=tmp_path,config=tiny_config)
