"""Instantiate the same split and processors on CPU before asking for a GPU."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from astra_entry import recovery_processors, split_datasets
from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig


@parser.wrap()
def validate(cfg: TrainPipelineConfig):
    cfg.validate()
    assert str(cfg.policy.pretrained_path) == os.environ['ASTRA_POLICY']
    stats = json.loads(Path(cfg.policy.norm_stats_path).read_text())['metadata_by_tag']['autotune']
    expected = json.loads(Path(__file__).with_name('expected_norm.json').read_text())['metadata_by_tag']['autotune']
    for key in expected:
        for stat in expected[key]:
            np.testing.assert_allclose(stats[key][stat], expected[key][stat], rtol=1e-4, atol=1e-4)
    assert not cfg.resume and cfg.steps == 1000 and cfg.eval_steps == cfg.save_freq == 250
    assert not cfg.policy.push_to_hub and cfg.policy.train_mode_vlm == "freeze"
    assert Path(cfg.policy.pretrained_path).name == "9adadbdf2ef15c9993161d61569c8ab0cf84417f"
    import pyarrow.parquet as pq
    limits = np.array([0.0674763833, 65.914168], dtype=np.float32)
    for key, bound in [('q01', limits[0]), ('q99', limits[1])]:
        assert np.float32(stats['action_stats'][key][-1]) == bound
    counts = [0, 0]
    for f in sorted(Path(cfg.dataset.root).glob('data/**/*.parquet')):
        table = pq.read_table(f,columns=['action','observation.state'])
        for i,k in enumerate(('action','observation.state')):
            jaw = np.stack(table[k].to_pylist())[:,5]
            assert np.all((jaw>=limits[0]) & (jaw<=limits[1])), (f,k,jaw.min(),jaw.max())
            counts[i]+=len(jaw)
    assert counts == [18307,18307], counts
    print("Verified gripper commands and observations in all 18,307 frames", limits)
    pre, post = recovery_processors(cfg.policy)
    train, held = split_datasets(cfg)
    split = json.loads(Path(os.environ['AUTOTUNE_SPLIT']).read_text())
    for name, data in [('train',train),('holdout',held)]:
        assert len(data) == split[name+'_frames'], (name,len(data))
        batch = next(iter(DataLoader(data,batch_size=cfg.batch_size)))
        actions = pre(batch)['action']
        assert actions.shape == (cfg.batch_size,30,32) and torch.isfinite(actions).all()
        print(name, len(data), 'frames, processed batch', actions.shape, batch['task'][0])
    print('Training inputs verified.')


if __name__ == '__main__':
    validate()
